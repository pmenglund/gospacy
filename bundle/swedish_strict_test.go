package bundle

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestSwedishFromDiskFailsAtomicallyForMissingActiveModel(t *testing.T) {
	path := copyOfficialBundleForTest(t, "sv_core_news_sm")
	require.NoError(t, os.Remove(filepath.Join(path, "morphologizer", "model")))

	b, err := FromDisk(path)
	require.Nil(t, b)
	require.ErrorContains(t, err, "read required Swedish component morphologizer/model")
}

func TestEnglishFromDiskRetainsPermissiveMissingModelBehavior(t *testing.T) {
	path := copyOfficialBundleForTest(t, "en_core_web_sm")
	require.NoError(t, os.Remove(filepath.Join(path, "tagger", "model")))

	b, err := FromDisk(path)
	require.NoError(t, err)
	require.NotNil(t, b)
	require.True(t, b.Pipes["tagger"].Skipped)
	require.Contains(t, b.Pipes["tagger"].SkippedReason, "model file missing")
}

func TestSwedishPipeRejectsListenerBeforeTok2Vec(t *testing.T) {
	path := copyOfficialBundleForTest(t, "sv_core_news_sm")
	configPath := filepath.Join(path, "config.cfg")
	raw, err := os.ReadFile(configPath)
	require.NoError(t, err)
	updated := strings.Replace(
		string(raw),
		`pipeline = ["tok2vec","tagger","morphologizer","parser","lemmatizer","senter","attribute_ruler","ner"]`,
		`pipeline = ["tagger","tok2vec","morphologizer","parser","lemmatizer","senter","attribute_ruler","ner"]`,
		1,
	)
	require.NotEqual(t, string(raw), updated, "expected official pipeline declaration")
	require.NoError(t, os.WriteFile(configPath, []byte(updated), 0o644))

	b, err := FromDisk(path)
	require.NoError(t, err)
	_, err = b.Pipe("Svenska är ett nordiskt språk.")
	require.ErrorContains(t, err, "tagger ran before a loaded tok2vec")
}

func TestBundlePathValidationRejectsUnsafeEntriesAndComponentNames(t *testing.T) {
	require.False(t, validPipelineName("../tagger"))
	require.False(t, validPipelineName("tagger/model"))
	require.False(t, validPipelineName(""))
	require.True(t, validPipelineName("attribute_ruler"))

	root := t.TempDir()
	target := filepath.Join(t.TempDir(), "outside")
	require.NoError(t, os.WriteFile(target, []byte("x"), 0o644))
	require.NoError(t, os.Symlink(target, filepath.Join(root, "linked")))
	_, err := validateBundlePath(root)
	require.ErrorContains(t, err, "symbolic link")
}

func TestBundlePathValidationRejectsOversizedFile(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "oversized")
	require.NoError(t, os.WriteFile(path, nil, 0o644))
	require.NoError(t, os.Truncate(path, maxBundleFileBytes+1))

	_, err := validateBundlePath(root)
	require.ErrorContains(t, err, "exceeds limit")
}

func TestBundlePathValidationRejectsOversizedAggregate(t *testing.T) {
	root := t.TempDir()
	fileSize := maxBundleTotalBytes/2 + 1
	for _, name := range []string{"first", "second"} {
		path := filepath.Join(root, name)
		require.NoError(t, os.WriteFile(path, nil, 0o644))
		require.NoError(t, os.Truncate(path, fileSize))
	}

	_, err := validateBundlePath(root)
	require.ErrorContains(t, err, "total size exceeds limit")
}

func copyOfficialBundleForTest(t *testing.T, model string) string {
	t.Helper()
	source := filepath.Join("..", "testdata", "models", model)
	if _, err := os.Stat(filepath.Join(source, "meta.json")); err != nil {
		t.Skipf("%s not downloaded: %v", model, err)
	}
	target := filepath.Join(t.TempDir(), model)
	require.NoError(t, os.CopyFS(target, os.DirFS(source)))
	return target
}
