package pipeline

import (
	"fmt"
	"sort"

	"github.com/bioshock/gospacy/v3/doc"
	"github.com/bioshock/gospacy/v3/nn"
)

// classifier runs the listener-backed Tagger.v2 shape shared by the tagger,
// morphologizer, and trainable edit-tree lemmatizer. The upstream tok2vec
// component is evaluated once by Bundle; this helper only evaluates the
// with_array(softmax) half of Chain(listener, with_array(softmax)).
type classifier struct {
	name  string
	model *nn.Model
}

func newClassifier(name string, model *nn.Model) (*classifier, error) {
	if model == nil {
		return nil, fmt.Errorf("%s: nil model", name)
	}
	if len(model.Layers) < 2 {
		return nil, fmt.Errorf("%s: model has %d sub-layers, expected >= 2 (Chain(listener, with_array(softmax)))",
			name, len(model.Layers))
	}
	if model.Layers[0] == nil {
		return nil, fmt.Errorf("%s: nil tok2vec listener", name)
	}
	withArray := model.Layers[1]
	if withArray == nil {
		return nil, fmt.Errorf("%s: nil with_array classifier", name)
	}
	if withArray.Forward == nil {
		return nil, fmt.Errorf("%s: with_array classifier has no forward function", name)
	}
	if len(withArray.Layers) != 1 || withArray.Layers[0] == nil {
		return nil, fmt.Errorf("%s: with_array classifier must contain exactly one non-nil output layer", name)
	}
	if withArray.Layers[0].Forward == nil {
		return nil, fmt.Errorf("%s: classifier output layer has no forward function", name)
	}
	return &classifier{name: name, model: model}, nil
}

// outputDim returns the serialized softmax output dimension when available.
// A zero result means that a synthetic model did not declare the dimension;
// scores still receive a strict runtime shape check.
func (c *classifier) outputDim() int {
	withArray := c.model.Layers[1]
	return withArray.Layers[0].Dims["nO"]
}

func (c *classifier) scores(d *doc.Doc, tok2vecOutput nn.Floats2d, labels int) (nn.Ragged, error) {
	if d == nil {
		return nn.Ragged{}, fmt.Errorf("%s: nil doc", c.name)
	}
	if d.Vocab == nil {
		return nn.Ragged{}, fmt.Errorf("%s: doc has nil vocabulary", c.name)
	}
	if labels <= 0 {
		return nn.Ragged{}, fmt.Errorf("%s: invalid label count %d", c.name, labels)
	}
	if d.NumTokens() == 0 {
		return nn.Ragged{Lengths: []int32{0}, Cols: labels}, nil
	}
	if tok2vecOutput.Rows != d.NumTokens() {
		return nn.Ragged{}, fmt.Errorf("%s: tok2vec rows %d != tokens %d",
			c.name, tok2vecOutput.Rows, d.NumTokens())
	}
	if tok2vecOutput.Cols <= 0 {
		return nn.Ragged{}, fmt.Errorf("%s: tok2vec cols must be positive, got %d", c.name, tok2vecOutput.Cols)
	}
	maxInt := int(^uint(0) >> 1)
	if tok2vecOutput.Rows > maxInt/tok2vecOutput.Cols ||
		len(tok2vecOutput.Data) != tok2vecOutput.Rows*tok2vecOutput.Cols {
		return nn.Ragged{}, fmt.Errorf("%s: tok2vec data length %d != rows*cols (%d*%d)",
			c.name, len(tok2vecOutput.Data), tok2vecOutput.Rows, tok2vecOutput.Cols)
	}
	if expected := c.model.Layers[0].Dims["nO"]; expected > 0 && tok2vecOutput.Cols != expected {
		return nn.Ragged{}, fmt.Errorf("%s: tok2vec cols %d != listener width %d", c.name, tok2vecOutput.Cols, expected)
	}
	withArray := c.model.Layers[1]
	ragged := nn.Ragged{
		Data:    tok2vecOutput.Data,
		Lengths: []int32{int32(d.NumTokens())},
		Cols:    tok2vecOutput.Cols,
	}
	raw, err := withArray.Predict(ragged)
	if err != nil {
		return nn.Ragged{}, fmt.Errorf("%s: predict: %w", c.name, err)
	}
	scores, ok := raw.(nn.Ragged)
	if !ok {
		return nn.Ragged{}, fmt.Errorf("%s: predict returned %T, want Ragged", c.name, raw)
	}
	totalRows := 0
	for _, length := range scores.Lengths {
		if length < 0 {
			return nn.Ragged{}, fmt.Errorf("%s: scores contain negative sequence length %d", c.name, length)
		}
		if int64(totalRows)+int64(length) > int64(maxInt) {
			return nn.Ragged{}, fmt.Errorf("%s: scores row count overflows int", c.name)
		}
		totalRows += int(length)
	}
	if totalRows != d.NumTokens() {
		return nn.Ragged{}, fmt.Errorf("%s: scores rows %d != tokens %d", c.name, totalRows, d.NumTokens())
	}
	if scores.Cols != labels {
		return nn.Ragged{}, fmt.Errorf("%s: scores cols %d != labels %d", c.name, scores.Cols, labels)
	}
	if scores.Cols <= 0 {
		return nn.Ragged{}, fmt.Errorf("%s: scores cols must be positive, got %d", c.name, scores.Cols)
	}
	if totalRows > maxInt/scores.Cols {
		return nn.Ragged{}, fmt.Errorf("%s: scores dimensions %d*%d overflow int", c.name, totalRows, scores.Cols)
	}
	wantScores := totalRows * scores.Cols
	if len(scores.Data) != wantScores {
		return nn.Ragged{}, fmt.Errorf("%s: scores data length %d != rows*cols %d", c.name, len(scores.Data), wantScores)
	}
	return scores, nil
}

func argmax(row []float32) int {
	best := 0
	for i := 1; i < len(row); i++ {
		if row[i] > row[best] {
			best = i
		}
	}
	return best
}

// rankedIndices returns at most k class indices ordered by descending score.
// Equal scores retain the lower class index, matching argmax's first-maximum
// behavior for the common top_k=1 path.
func rankedIndices(row []float32, k int) []int {
	indices := make([]int, len(row))
	for i := range indices {
		indices[i] = i
	}
	sort.SliceStable(indices, func(i, j int) bool {
		return row[indices[i]] > row[indices[j]]
	})
	if k < len(indices) {
		indices = indices[:k]
	}
	return indices
}
