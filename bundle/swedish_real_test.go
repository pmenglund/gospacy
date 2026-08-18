package bundle

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/require"

	"github.com/bioshock/gospacy/v3/doc"
)

type pipelineGolden struct {
	Language string   `json:"language"`
	Pipeline []string `json:"pipeline"`
	Disabled []string `json:"disabled"`
	Cases    []struct {
		ID         string                `json:"id"`
		Text       string                `json:"text"`
		NounChunks []pipelineGoldenChunk `json:"noun_chunks"`
		Tokens     []pipelineGoldenToken `json:"tokens"`
	} `json:"cases"`
}

type pipelineGoldenChunk struct {
	Start int    `json:"start"`
	End   int    `json:"end"`
	Text  string `json:"text"`
}

type pipelineGoldenToken struct {
	Text       string `json:"text"`
	Idx        int    `json:"idx"`
	End        int    `json:"end"`
	Whitespace string `json:"whitespace"`
	Tag        string `json:"tag"`
	POS        string `json:"pos"`
	Morph      string `json:"morph"`
	Lemma      string `json:"lemma"`
	Head       int    `json:"head"`
	Dep        string `json:"dep"`
	SentStart  *bool  `json:"sent_start"`
	EntIOB     string `json:"ent_iob"`
	EntType    string `json:"ent_type"`
}

func TestSwedishOfficialModelsExactPipelineParity(t *testing.T) {
	models := []struct {
		name   string
		golden string
	}{
		{name: "sv_core_news_sm", golden: "pipeline_sv.json"},
		{name: "sv_core_news_md", golden: "pipeline_sv_md.json"},
		{name: "sv_core_news_lg", golden: "pipeline_sv_lg.json"},
	}
	modelRoot := os.Getenv("GOSPACY_MODEL_ROOT")
	if modelRoot == "" {
		modelRoot = filepath.Join("..", "testdata", "models")
	}
	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			modelPath := filepath.Join(modelRoot, tc.name)
			if _, err := os.Stat(filepath.Join(modelPath, "meta.json")); err != nil {
				t.Skipf("%s not downloaded; run make download-assets-sv", tc.name)
			}
			goldenPath := filepath.Join("..", "testdata", "golden", tc.golden)
			raw, err := os.ReadFile(goldenPath)
			if err != nil {
				t.Fatalf("read %s: %v", goldenPath, err)
			}
			var golden pipelineGolden
			require.NoError(t, json.Unmarshal(raw, &golden))

			b, err := FromDisk(modelPath)
			require.NoError(t, err)
			require.Equal(t, "sv", golden.Language)
			require.Equal(t, "sv", b.Vocab.Language())
			for _, name := range golden.Pipeline {
				pipe := b.Pipes[name]
				require.NotNilf(t, pipe, "active pipeline component %q missing", name)
				require.Falsef(t, pipe.Skipped, "active pipeline component %q skipped: %s", name, pipe.SkippedReason)
			}
			for _, name := range golden.Disabled {
				pipe := b.Pipes[name]
				require.NotNilf(t, pipe, "disabled pipeline component %q missing", name)
				require.Truef(t, pipe.Skipped, "disabled pipeline component %q must be skipped", name)
				require.Equal(t, "disabled in nlp.disabled", pipe.SkippedReason)
			}

			for _, testCase := range golden.Cases {
				t.Run(testCase.ID, func(t *testing.T) {
					got, err := b.Pipe(testCase.Text)
					require.NoError(t, err)
					assertPipelineTokens(t, got, testCase.Tokens)
					assertPipelineNounChunks(t, got, testCase.NounChunks)
				})
			}

			if len(golden.Cases) > 0 {
				clone, err := b.Clone()
				require.NoError(t, err)
				require.Equal(t, "sv", clone.Vocab.Language())
				sourceDoc, err := b.Pipe(golden.Cases[0].Text)
				require.NoError(t, err)
				cloneDoc, err := clone.Pipe(golden.Cases[0].Text)
				require.NoError(t, err)
				require.Equal(t, sourceDoc.Tokens, cloneDoc.Tokens)
				assertSwedishCloneIsolation(t, b, clone, golden.Cases[0].Text)
			}
		})
	}
}

func assertPipelineNounChunks(t *testing.T, got *doc.Doc, want []pipelineGoldenChunk) {
	t.Helper()
	chunks := got.NounChunks()
	require.Len(t, chunks, len(want))
	for i, expected := range want {
		require.Equalf(t, expected.Start, chunks[i].Start, "noun chunk %d start", i)
		require.Equalf(t, expected.End, chunks[i].End, "noun chunk %d end", i)
		require.Equalf(t, expected.Text, chunks[i].Text(), "noun chunk %d text", i)
	}
}

func assertSwedishCloneIsolation(t *testing.T, source, clone *Bundle, text string) {
	t.Helper()
	require.NotSame(t, source.Vocab, clone.Vocab)
	require.NotSame(t, source.Vocab.StringStore(), clone.Vocab.StringStore())
	require.NotSame(t, source.tagger, clone.tagger)
	require.NotSame(t, source.morphologizer, clone.morphologizer)
	require.NotSame(t, source.trainableLemma, clone.trainableLemma)
	require.NotSame(t, source.parser, clone.parser)
	require.NotSame(t, source.ner, clone.ner)
	require.NotSame(t, source.Pipes["tok2vec"].Model, clone.Pipes["tok2vec"].Model)

	sourceOnly := fmt.Sprintf("källa-%p", source)
	cloneOnly := fmt.Sprintf("kopia-%p", clone)
	sourceHash := source.Vocab.StringStore().Add(sourceOnly)
	cloneHash := clone.Vocab.StringStore().Add(cloneOnly)
	_, cloneHasSource := clone.Vocab.StringStore().Lookup(sourceHash)
	_, sourceHasClone := source.Vocab.StringStore().Lookup(cloneHash)
	require.False(t, cloneHasSource)
	require.False(t, sourceHasClone)

	bundles := []*Bundle{source, clone}
	errCh := make(chan error, len(bundles))
	var wg sync.WaitGroup
	for i, b := range bundles {
		i, b := i, b
		wg.Add(1)
		go func() {
			defer wg.Done()
			for run := 0; run < 3; run++ {
				if _, err := b.Pipe(fmt.Sprintf("%s %d %s", text, i, sourceOnly)); err != nil {
					errCh <- err
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		require.NoError(t, err)
	}
}

func assertPipelineTokens(t *testing.T, got *doc.Doc, want []pipelineGoldenToken) {
	t.Helper()
	require.Len(t, got.Tokens, len(want))
	ss := got.Vocab.StringStore()
	for i, expected := range want {
		actual := got.Tokens[i]
		require.Equalf(t, expected.Text, actual.Text, "token %d text", i)
		require.Equalf(t, expected.Idx, actual.Idx, "token %d idx", i)
		require.Equalf(t, expected.End, actual.Idx+utf8.RuneCountInString(actual.Text), "token %d end", i)
		require.Equalf(t, expected.Whitespace, actual.Whitespace, "token %d whitespace", i)
		require.Equalf(t, expected.Tag, ss.LookupOrEmpty(actual.Tag), "token %d tag", i)
		require.Equalf(t, expected.POS, ss.LookupOrEmpty(actual.POS), "token %d pos", i)
		require.Equalf(t, expected.Morph, actual.Morph, "token %d morph", i)
		require.Equalf(t, expected.Lemma, ss.LookupOrEmpty(actual.Lemma), "token %d lemma", i)
		require.Equalf(t, expected.Head, actual.Head, "token %d head", i)
		require.Equalf(t, expected.Dep, ss.LookupOrEmpty(actual.Dep), "token %d dep", i)
		require.Equalf(t, sentStartValue(expected.SentStart), actual.SentStart, "token %d sent_start", i)
		require.Equalf(t, expected.EntIOB, entIOBString(actual.EntIOB), "token %d ent_iob", i)
		require.Equalf(t, expected.EntType, ss.LookupOrEmpty(actual.EntType), "token %d ent_type", i)
	}
}

func sentStartValue(value *bool) int8 {
	if value == nil {
		return -1
	}
	if *value {
		return 1
	}
	return 0
}

func entIOBString(value uint8) string {
	switch value {
	case 1:
		return "I"
	case 2:
		return "O"
	case 3:
		return "B"
	default:
		return ""
	}
}
