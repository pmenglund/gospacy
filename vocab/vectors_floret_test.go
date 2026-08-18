package vocab

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestVectorsFloretNGramsUseRunesAndKeepDuplicates(t *testing.T) {
	v := &Vectors{minn: 4, maxn: 5, bow: "<", eow: ">"}
	require.Equal(t, []string{
		"<åäö>",
		"<åäö",
		"åäö>",
		"<åäö>",
	}, v.floretNGrams("åäö"))
	require.Equal(t, []string{"<ab>", "<ab>"}, v.floretNGrams("ab"))
	require.Nil(t, v.floretNGrams(""))
}

func TestVectorsFloretVectorUsesFloat32Mean(t *testing.T) {
	v := &Vectors{
		mode:      vectorsModeFloret,
		data:      []float32{10, 1, 20, 2, 40, 4},
		cols:      2,
		minn:      4,
		maxn:      5,
		hashCount: 2,
		hashSeed:  2166136261,
		bow:       "<",
		eow:       ">",
		attr:      orthAttr,
	}
	require.NoError(t, v.validate())

	// "å" has only the complete padded key, "<å>": its two hashes map to
	// rows 0 and 2 modulo 3, so the result is their arithmetic mean.
	got, ok := v.Vector("å")
	require.True(t, ok)
	require.Equal(t, []float32{25, 2.5}, got)

	empty, ok := v.Vector("")
	require.True(t, ok)
	require.Equal(t, []float32{0, 0}, empty)
}

func TestVectorsFloretValidationRejectsMalformedConfig(t *testing.T) {
	valid := Vectors{
		mode:      vectorsModeFloret,
		data:      []float32{1},
		cols:      1,
		minn:      4,
		maxn:      5,
		hashCount: 2,
		attr:      orthAttr,
	}
	tests := []struct {
		name   string
		mutate func(*Vectors)
		want   string
	}{
		{"empty matrix", func(v *Vectors) { v.data = nil }, "non-empty matrix"},
		{"zero minn", func(v *Vectors) { v.minn = 0 }, "ngram bounds"},
		{"reversed bounds", func(v *Vectors) { v.maxn = 3 }, "ngram bounds"},
		{"oversized maxn", func(v *Vectors) { v.maxn = maxFloretNGramSize + 1 }, "supported limit"},
		{"zero hashes", func(v *Vectors) { v.hashCount = 0 }, "hash_count"},
		{"too many hashes", func(v *Vectors) { v.hashCount = 5 }, "hash_count"},
		{"unsupported attr", func(v *Vectors) { v.attr = 66 }, "unsupported floret attr"},
		{"oversized boundary", func(v *Vectors) { v.bow = "123456789" }, "boundary marker"},
		{"unsupported mode", func(v *Vectors) { v.mode = "mystery" }, "unsupported mode"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := valid
			tt.mutate(&got)
			err := got.validate()
			require.Error(t, err)
			require.Contains(t, err.Error(), tt.want)
		})
	}
}

func TestVectorsDecodeRejectsMalformedNumpyShapesWithoutPanic(t *testing.T) {
	tests := []struct {
		name   string
		header string
		data   []byte
		want   string
	}{
		{"negative", npyHeader("<f4", false, "(-1, 2)"), nil, "invalid matrix shape"},
		{"one zero", npyHeader("<f4", false, "(0, 300)"), nil, "invalid matrix shape"},
		{"overflow", npyHeader("<f4", false, fmt.Sprintf("(%d, 2)", math.MaxInt)), nil, "overflows int"},
		{"wrong dtype", npyHeader(">f4", false, "(1, 1)"), make([]byte, 4), "little-endian float32"},
		{"fortran", npyHeader("<f4", true, "(1, 1)"), make([]byte, 4), "Fortran-order"},
		{"truncated", npyHeader("<f4", false, "(2, 2)"), make([]byte, 4), "data length"},
		{"trailing", npyHeader("<f4", false, "(1, 1)"), make([]byte, 8), "data length"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			v := &Vectors{}
			require.NotPanics(t, func() {
				err := v.decodeVectors(makeNpy(tt.header, tt.data))
				require.ErrorContains(t, err, tt.want)
			})
		})
	}
}

func npyHeader(dtype string, fortran bool, shape string) string {
	return fmt.Sprintf("{'descr': '%s', 'fortran_order': %t, 'shape': %s, }", dtype, fortran, shape)
}

func makeNpy(header string, data []byte) []byte {
	// Numpy writes capitalized booleans in the v1 header.
	if len(header) > 0 {
		header = strings.ReplaceAll(header, "true", "True")
		header = strings.ReplaceAll(header, "false", "False")
	}
	out := make([]byte, 10+len(header)+len(data))
	copy(out, []byte{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0})
	binary.LittleEndian.PutUint16(out[8:10], uint16(len(header)))
	copy(out[10:], header)
	copy(out[10+len(header):], data)
	return out
}

func TestVectorsLoadOfficialSwedishFloret(t *testing.T) {
	models := []struct {
		name string
		rows int
	}{
		{"sv_core_news_md", 50000},
		{"sv_core_news_lg", 200000},
	}
	for _, model := range models {
		t.Run(model.name, func(t *testing.T) {
			dir := filepath.Join("..", "testdata", "models", model.name, "vocab")
			if _, err := os.Stat(filepath.Join(dir, "vectors")); err != nil {
				t.Skipf("%s not downloaded: %v", model.name, err)
			}
			vec, err := LoadVectorsDir(dir)
			require.NoError(t, err)
			require.Equal(t, vectorsModeFloret, vec.Mode())
			require.Equal(t, model.rows, vec.Rows())
			require.Equal(t, 300, vec.Cols())
			require.Equal(t, 0, vec.NumKeys())

			for _, text := range []string{"svenska", "åäö", "asdfghjklqwerty1234"} {
				row, ok := vec.Vector(text)
				require.Truef(t, ok, "floret lookup %q", text)
				require.Len(t, row, 300)
				require.NotEqualf(t, make([]float32, 300), row, "non-empty %q must not be OOV", text)
			}
		})
	}
}
