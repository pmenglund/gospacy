package pipeline

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/bioshock/gospacy/v3/doc"
	"github.com/bioshock/gospacy/v3/nn"
	"github.com/bioshock/gospacy/v3/nn/backend/gonum"
	"github.com/bioshock/gospacy/v3/nn/layers"
	"github.com/bioshock/gospacy/v3/vocab"
)

func TestParseMorphologizerConfigPreservesSerializedOrder(t *testing.T) {
	raw := []byte(`{
		"labels_morph":{"z-label":"Case=Nom","a-label":"Number=Plur"},
		"labels_pos":{"a-label":100,"z-label":92},
		"overwrite":true,"extend":false
	}`)
	cfg, err := parseMorphologizerConfig(raw)
	require.NoError(t, err)
	require.Equal(t, []orderedStringPair{
		{key: "z-label", value: "Case=Nom"},
		{key: "a-label", value: "Number=Plur"},
	}, cfg.labelsMorph)
	require.True(t, cfg.overwrite)
	require.False(t, cfg.extend)
}

func TestDecodeOrderedStringObjectRejectsDuplicateKeys(t *testing.T) {
	_, err := decodeOrderedStringObject([]byte(`{"x":"a","x":"b"}`))
	require.ErrorContains(t, err, `duplicate key "x"`)
}

func TestMorphologizerApplyUsesClassOrderAndOverwrite(t *testing.T) {
	model := syntheticClassifierModel(t, 2, []float32{-5, 5})
	classifier, err := newClassifier("Morphologizer.Apply", model)
	require.NoError(t, err)
	morph := &Morphologizer{
		classifier: classifier,
		labels: []morphologizerLabel{
			{name: "z-label", morph: "Case=Nom", pos: vocab.POSNoun},
			{name: "a-label", morph: "Number=Plur", pos: vocab.POSVerb},
		},
		overwrite: true,
	}
	v := vocab.NewVocab()
	d := doc.NewDoc(v, "är")
	d.Tokens = []doc.Token{{Text: "är", POS: vocab.POSAdj, Morph: "Degree=Pos"}}
	require.NoError(t, morph.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1}))
	require.Equal(t, vocab.POSVerb, d.Tokens[0].POS)
	require.Equal(t, "Number=Plur", d.Tokens[0].Morph)
}

func TestMorphologizerExtendPreservesExistingFeatureValues(t *testing.T) {
	model := syntheticClassifierModel(t, 1, []float32{1})
	classifier, err := newClassifier("Morphologizer.Apply", model)
	require.NoError(t, err)
	morph := &Morphologizer{
		classifier: classifier,
		labels: []morphologizerLabel{{
			name: "label", morph: "Case=Nom|Number=Plur", pos: vocab.POSNoun,
		}},
		extend: true,
	}
	v := vocab.NewVocab()
	d := doc.NewDoc(v, "ord")
	d.Tokens = []doc.Token{{Text: "ord", POS: vocab.POSAdj, Morph: "Degree=Pos|Number=Sing"}}
	require.NoError(t, morph.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1}))
	require.Equal(t, vocab.POSAdj, d.Tokens[0].POS, "extend alone must not overwrite an existing POS")
	require.Equal(t, "Case=Nom|Degree=Pos|Number=Sing", d.Tokens[0].Morph)
}

func TestMorphologizerExtendAndOverwriteUsesPredictedValues(t *testing.T) {
	model := syntheticClassifierModel(t, 1, []float32{1})
	classifier, err := newClassifier("Morphologizer.Apply", model)
	require.NoError(t, err)
	morph := &Morphologizer{
		classifier: classifier,
		labels: []morphologizerLabel{{
			name: "label", morph: "Case=Nom|Number=Plur", pos: vocab.POSNoun,
		}},
		extend: true, overwrite: true,
	}
	v := vocab.NewVocab()
	d := doc.NewDoc(v, "ord")
	d.Tokens = []doc.Token{{Text: "ord", POS: vocab.POSAdj, Morph: "Degree=Pos|Number=Sing"}}
	require.NoError(t, morph.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1}))
	require.Equal(t, vocab.POSNoun, d.Tokens[0].POS)
	require.Equal(t, "Case=Nom|Degree=Pos|Number=Plur", d.Tokens[0].Morph)
}

func TestMorphologizerRejectsScoreLabelDimensionMismatch(t *testing.T) {
	model := syntheticClassifierModel(t, 2, []float32{0, 0})
	classifier, err := newClassifier("Morphologizer.Apply", model)
	require.NoError(t, err)
	morph := &Morphologizer{
		classifier: classifier,
		labels:     []morphologizerLabel{{name: "only", pos: vocab.POSNoun}},
	}
	v := vocab.NewVocab()
	d := doc.NewDoc(v, "x")
	d.Tokens = []doc.Token{{Text: "x"}}
	err = morph.Apply(d, nn.Floats2d{Data: []float32{0}, Rows: 1, Cols: 1})
	require.ErrorContains(t, err, "scores cols 2 != labels 1")
}

func syntheticClassifierModel(t *testing.T, nO int, bias []float32) *nn.Model {
	t.Helper()
	ops := gonum.New()
	listener := &nn.Model{
		Name: "tok2vec_listener", Ops: ops,
		Dims: map[string]int{"nO": 1}, Attrs: map[string]any{"upstream": "tok2vec", "width": int64(1)},
	}
	softmax := layers.Softmax(ops, nO, 1)
	softmax.Params["W"] = make([]float32, nO)
	softmax.Params["b"] = append([]float32(nil), bias...)
	return layers.Chain(ops, listener, layers.WithArray(ops, softmax))
}
