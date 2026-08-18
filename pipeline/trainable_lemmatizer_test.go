package pipeline

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/bioshock/gospacy/v3/doc"
	"github.com/bioshock/gospacy/v3/nn"
	"github.com/bioshock/gospacy/v3/vocab"
)

func TestReadBoundedPipelineFileRejectsOversizeAndSymlink(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "data")
	require.NoError(t, os.WriteFile(path, []byte("12345"), 0o644))
	_, err := readBoundedPipelineFile(path, 4)
	require.ErrorContains(t, err, "exceeds limit")

	link := filepath.Join(dir, "link")
	require.NoError(t, os.Symlink(path, link))
	_, err = readBoundedPipelineFile(link, 16)
	require.ErrorContains(t, err, "not a regular file")
}

func TestTrainableLemmatizerIdentityAndExistingLemma(t *testing.T) {
	v := vocab.NewVocab()
	model := syntheticClassifierModel(t, 1, []float32{1})
	lm, err := newTrainableLemmatizer(model, []uint32{0}, []editTree{{
		kind: editTreeMatch, prefixTree: nullEditTreeID, suffixTree: nullEditTreeID,
	}}, v, 1, "orth", false)
	require.NoError(t, err)

	d := doc.NewDoc(v, "hus")
	d.Tokens = []doc.Token{{Text: "hus", Orth: v.StringStore().Add("hus")}}
	require.NoError(t, lm.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1}))
	require.Equal(t, "hus", v.StringStore().LookupOrEmpty(d.Tokens[0].Lemma))

	d.Tokens[0].Lemma = v.StringStore().Add("befintlig")
	require.NoError(t, lm.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1}))
	require.Equal(t, "befintlig", v.StringStore().LookupOrEmpty(d.Tokens[0].Lemma))
}

func TestTrainableLemmatizerRecursiveRuneEdit(t *testing.T) {
	v := vocab.NewVocab()
	model := syntheticClassifierModel(t, 1, []float32{1})
	trees := []editTree{
		{kind: editTreeSubstitution, orig: "å", subst: "a"},
		{kind: editTreeMatch, prefixLen: 1, prefixTree: 0, suffixTree: nullEditTreeID},
	}
	lm, err := newTrainableLemmatizer(model, []uint32{1}, trees, v, 1, "orth", false)
	require.NoError(t, err)
	d := doc.NewDoc(v, "åker")
	d.Tokens = []doc.Token{{Text: "åker", Orth: v.StringStore().Add("åker")}}
	require.NoError(t, lm.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1}))
	require.Equal(t, "aker", v.StringStore().LookupOrEmpty(d.Tokens[0].Lemma))
}

func TestTrainableLemmatizerRecursiveSuffixEdit(t *testing.T) {
	v := vocab.NewVocab()
	model := syntheticClassifierModel(t, 1, []float32{1})
	trees := []editTree{
		{kind: editTreeSubstitution, orig: "ö", subst: "o"},
		{kind: editTreeMatch, suffixLen: 1, prefixTree: nullEditTreeID, suffixTree: 0},
	}
	lm, err := newTrainableLemmatizer(model, []uint32{1}, trees, v, 1, "orth", false)
	require.NoError(t, err)
	d := doc.NewDoc(v, "frö")
	d.Tokens = []doc.Token{{Text: "frö", Orth: v.StringStore().Add("frö")}}
	require.NoError(t, lm.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1}))
	require.Equal(t, "fro", v.StringStore().LookupOrEmpty(d.Tokens[0].Lemma))
}

func TestTrainableLemmatizerOverwriteAndBackoffModes(t *testing.T) {
	v := vocab.NewVocab()
	model := syntheticClassifierModel(t, 1, []float32{1})
	identity := []editTree{{kind: editTreeMatch, prefixTree: nullEditTreeID, suffixTree: nullEditTreeID}}
	lm, err := newTrainableLemmatizer(model, []uint32{0}, identity, v, 1, "orth", true)
	require.NoError(t, err)
	d := doc.NewDoc(v, "hus")
	d.Tokens = []doc.Token{{
		Text: "hus", Orth: v.StringStore().Add("hus"), Lemma: v.StringStore().Add("befintlig"),
	}}
	require.NoError(t, lm.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1}))
	require.Equal(t, "hus", v.StringStore().LookupOrEmpty(d.Tokens[0].Lemma))

	inapplicable := []editTree{{kind: editTreeSubstitution, orig: "x", subst: "y"}}
	for _, tt := range []struct {
		backoff string
		want    uint64
	}{
		{"lower", v.StringStore().Add("lägre")},
		{"norm", v.StringStore().Add("normal")},
		{"none", 0},
		{"", 0},
	} {
		t.Run("backoff_"+tt.backoff, func(t *testing.T) {
			candidate, err := newTrainableLemmatizer(model, []uint32{0}, inapplicable, v, 1, tt.backoff, true)
			require.NoError(t, err)
			d.Tokens[0].Lower = v.StringStore().Add("lägre")
			d.Tokens[0].Norm = v.StringStore().Add("normal")
			require.NoError(t, candidate.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1}))
			require.Equal(t, tt.want, d.Tokens[0].Lemma)
		})
	}
}

func TestTrainableLemmatizerTopKFallbackAndOrthBackoff(t *testing.T) {
	v := vocab.NewVocab()
	model := syntheticClassifierModel(t, 2, []float32{5, 4})
	trees := []editTree{
		{kind: editTreeSubstitution, orig: "x", subst: "fel"},
		{kind: editTreeMatch, prefixTree: nullEditTreeID, suffixTree: nullEditTreeID},
	}
	lm, err := newTrainableLemmatizer(model, []uint32{0, 1}, trees, v, 2, "orth", false)
	require.NoError(t, err)
	d := doc.NewDoc(v, "ord")
	d.Tokens = []doc.Token{{Text: "ord", Orth: v.StringStore().Add("ord")}}
	require.NoError(t, lm.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1}))
	require.Equal(t, "ord", v.StringStore().LookupOrEmpty(d.Tokens[0].Lemma))

	lm.topK = 1
	d.Tokens[0].Lemma = 0
	require.NoError(t, lm.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1}))
	require.Equal(t, d.Tokens[0].Orth, d.Tokens[0].Lemma, "inapplicable top-1 tree must use orth backoff")
}

func TestValidateEditTreesRejectsReferenceAndCycle(t *testing.T) {
	require.ErrorContains(t, validateEditTrees([]editTree{{
		kind: editTreeMatch, prefixTree: 7, suffixTree: nullEditTreeID,
	}}), "references tree 7")
	require.ErrorContains(t, validateEditTrees([]editTree{
		{kind: editTreeMatch, prefixTree: 1, suffixTree: nullEditTreeID},
		{kind: editTreeMatch, prefixTree: 0, suffixTree: nullEditTreeID},
	}), "cycle detected")
}

func TestDecodeEditTreesRejectsMalformedAndUnresolvedStrings(t *testing.T) {
	v := vocab.NewVocab()
	malformed, err := msgpack.Marshal(map[string]any{
		"trees": []map[string]any{{"orig": uint64(0)}},
	})
	require.NoError(t, err)
	_, err = decodeEditTrees(malformed, v.StringStore())
	require.ErrorContains(t, err, "must contain exactly orig and subst")

	unresolved, err := msgpack.Marshal(map[string]any{
		"trees": []map[string]any{{"orig": uint64(12345), "subst": uint64(0)}},
	})
	require.NoError(t, err)
	_, err = decodeEditTrees(unresolved, v.StringStore())
	require.ErrorContains(t, err, "unresolved orig string hash")

	malformedMatch, err := msgpack.Marshal(map[string]any{
		"trees": []map[string]any{{
			"prefix_len": uint64(0), "suffix_len": uint64(0),
			"prefix_tree": uint64(nullEditTreeID),
		}},
	})
	require.NoError(t, err)
	_, err = decodeEditTrees(malformedMatch, v.StringStore())
	require.ErrorContains(t, err, "match node must contain exactly")
}

func TestDecodeEditTreesRejectsTinyOversizedHeaders(t *testing.T) {
	v := vocab.NewVocab()
	store := v.StringStore()

	t.Run("envelope map", func(t *testing.T) {
		_, err := decodeEditTrees([]byte{0xdf, 0xff, 0xff, 0xff, 0xff}, store)
		require.ErrorContains(t, err, "envelope field count")
	})

	t.Run("trees array over limit", func(t *testing.T) {
		payload := append([]byte{0x81, 0xa5}, "trees"...)
		payload = append(payload, 0xdd, 0xff, 0xff, 0xff, 0xff)
		_, err := decodeEditTrees(payload, store)
		require.ErrorContains(t, err, "too many trees")
	})

	t.Run("trees array impossible for body", func(t *testing.T) {
		payload := append([]byte{0x81, 0xa5}, "trees"...)
		payload = append(payload, 0xdc, 0x01, 0x00)
		_, err := decodeEditTrees(payload, store)
		require.ErrorContains(t, err, "remaining payload bytes")
	})

	t.Run("tree map", func(t *testing.T) {
		payload := append([]byte{0x81, 0xa5}, "trees"...)
		payload = append(payload, 0x91, 0xdf, 0xff, 0xff, 0xff, 0xff)
		_, err := decodeEditTrees(payload, store)
		require.ErrorContains(t, err, "node field count")
	})

	t.Run("tree field string", func(t *testing.T) {
		payload := append([]byte{0x81, 0xa5}, "trees"...)
		payload = append(payload, 0x91, 0x81, 0xdb, 0xff, 0xff, 0xff, 0xff)
		_, err := decodeEditTrees(payload, store)
		require.ErrorContains(t, err, "string length")
	})
}

func TestTrainableLemmatizerRejectsLabelAndModelDimensions(t *testing.T) {
	v := vocab.NewVocab()
	identity := []editTree{{kind: editTreeMatch, prefixTree: nullEditTreeID, suffixTree: nullEditTreeID}}
	_, err := newTrainableLemmatizer(syntheticClassifierModel(t, 1, []float32{1}), []uint32{2}, identity, v, 1, "orth", false)
	require.ErrorContains(t, err, "references tree 2")
	_, err = newTrainableLemmatizer(syntheticClassifierModel(t, 2, []float32{1, 0}), []uint32{0}, identity, v, 1, "orth", false)
	require.ErrorContains(t, err, "model output dimension 2 != labels 1")
}

func TestTrainableLemmatizerRejectsOversizedAndExpandingTreesSafely(t *testing.T) {
	v := vocab.NewVocab()
	model := syntheticClassifierModel(t, 1, []float32{1})
	overflowing := []editTree{{
		kind: editTreeMatch, prefixLen: math.MaxInt, suffixLen: math.MaxInt,
		prefixTree: nullEditTreeID, suffixTree: nullEditTreeID,
	}}
	lm, err := newTrainableLemmatizer(model, []uint32{0}, overflowing, v, 1, "orth", false)
	require.NoError(t, err)
	_, ok := lm.applyTree(0, "kort")
	require.False(t, ok, "oversized lengths must be inapplicable, not panic")

	branching := make([]editTree, 20)
	for i := 0; i < len(branching)-1; i++ {
		branching[i] = editTree{
			kind: editTreeMatch, prefixTree: uint32(i + 1), suffixTree: uint32(i + 1),
		}
	}
	branching[len(branching)-1] = editTree{kind: editTreeSubstitution, orig: "", subst: "x"}
	lm, err = newTrainableLemmatizer(model, []uint32{0}, branching, v, 1, "orth", false)
	require.NoError(t, err)
	_, ok = lm.applyTree(0, "")
	require.False(t, ok, "exponential zero-width output must hit the expansion bound")

	branching[len(branching)-1] = editTree{kind: editTreeSubstitution, orig: "", subst: ""}
	lm, err = newTrainableLemmatizer(model, []uint32{0}, branching, v, 1, "orth", false)
	require.NoError(t, err)
	_, ok = lm.applyTree(0, "")
	require.False(t, ok, "empty exponential branches must hit the evaluation bound")

	deep := make([]editTree, maxEditTreeDepth+1)
	for i := 0; i < len(deep)-1; i++ {
		deep[i] = editTree{kind: editTreeMatch, prefixTree: uint32(i + 1), suffixTree: nullEditTreeID}
	}
	deep[len(deep)-1] = editTree{kind: editTreeSubstitution}
	require.ErrorContains(t, validateEditTrees(deep), "depth")
}
