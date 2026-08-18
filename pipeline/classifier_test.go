package pipeline

import (
	"testing"

	"github.com/bioshock/gospacy/v3/doc"
	"github.com/bioshock/gospacy/v3/nn"
	"github.com/bioshock/gospacy/v3/vocab"
	"github.com/stretchr/testify/require"
)

func TestNewClassifierRejectsMalformedTopology(t *testing.T) {
	valid := syntheticClassifierModel(t, 1, []float32{1})
	tests := []struct {
		name   string
		mutate func(*nn.Model)
		want   string
	}{
		{"nil listener", func(m *nn.Model) { m.Layers[0] = nil }, "nil tok2vec listener"},
		{"nil wrapper", func(m *nn.Model) { m.Layers[1] = nil }, "nil with_array classifier"},
		{"wrapper without forward", func(m *nn.Model) { m.Layers[1].Forward = nil }, "no forward function"},
		{"wrapper without output", func(m *nn.Model) { m.Layers[1].Layers = nil }, "exactly one"},
		{"nil output", func(m *nn.Model) { m.Layers[1].Layers[0] = nil }, "exactly one"},
		{"output without forward", func(m *nn.Model) { m.Layers[1].Layers[0].Forward = nil }, "output layer has no forward"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := cloneTestModel(valid)
			tt.mutate(model)
			_, err := newClassifier("test", model)
			require.ErrorContains(t, err, tt.want)
		})
	}
}

func TestClassifierRejectsMalformedTok2VecMatrix(t *testing.T) {
	model := syntheticClassifierModel(t, 1, []float32{1})
	c, err := newClassifier("test", model)
	require.NoError(t, err)
	v := vocab.NewVocab()
	d := doc.NewDoc(v, "x")
	d.Tokens = []doc.Token{{Text: "x"}}

	_, err = c.scores(d, nn.Floats2d{Rows: 1, Cols: 1}, 1)
	require.ErrorContains(t, err, "data length")
	_, err = c.scores(d, nn.Floats2d{Data: []float32{1}, Rows: 1, Cols: 0}, 1)
	require.ErrorContains(t, err, "cols must be positive")
	_, err = c.scores(d, nn.Floats2d{Data: []float32{1, 2}, Rows: 1, Cols: 2}, 1)
	require.ErrorContains(t, err, "listener width")
}

func TestNewTaggerFromMalformedModelReturnsApplyError(t *testing.T) {
	tagger := NewTaggerFromModel(&nn.Model{Layers: []*nn.Model{nil, nil}}, []string{"X"}, nil)
	v := vocab.NewVocab()
	d := doc.NewDoc(v, "x")
	d.Tokens = []doc.Token{{Text: "x"}}
	require.ErrorContains(t,
		tagger.Apply(d, nn.Floats2d{Data: []float32{1}, Rows: 1, Cols: 1}),
		"classifier is not initialized",
	)
}

func cloneTestModel(src *nn.Model) *nn.Model {
	dst := *src
	dst.Layers = append([]*nn.Model(nil), src.Layers...)
	for i, layer := range dst.Layers {
		if layer == nil {
			continue
		}
		copyLayer := *layer
		copyLayer.Layers = append([]*nn.Model(nil), layer.Layers...)
		for j, child := range copyLayer.Layers {
			if child != nil {
				childCopy := *child
				copyLayer.Layers[j] = &childCopy
			}
		}
		dst.Layers[i] = &copyLayer
	}
	return &dst
}
