// Package pipeline holds the rule-based and neural components that mutate a
// Doc after tokenization: Tagger, AttributeRuler, Lemmatizer (and later
// Parser, NER). Each component exposes Apply(d *doc.Doc, ...) error.
package pipeline

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/bioshock/gospacy/v3/doc"
	"github.com/bioshock/gospacy/v3/nn"
)

// Tagger writes Token.Tag for every token in a Doc by running the bundle's
// tagger model on a pre-computed tok2vec output and argmax-ing per token.
// The fine→coarse POS mapping is the AttributeRuler's job, not the Tagger's.
//
// Apply takes the tok2vec output as a parameter (rather than invoking the
// listener's upstream chain itself) so that Bundle.Pipe can compute the
// tok2vec forward once and feed it to both Tagger and Parser.
type Tagger struct {
	model      *nn.Model
	classifier *classifier
	labels     []string
	src        BundleSource
}

// NewTagger constructs a Tagger from a loaded bundle. Requires:
//   - b.PipeLookup("tagger") returns a non-nil, non-skipped model
//   - tagger/cfg present on disk with a non-empty "labels" array
func NewTagger(b BundleSource) (*Tagger, error) {
	model, skipped, skipReason, ok := b.PipeLookup("tagger")
	if !ok {
		return nil, fmt.Errorf("Tagger: bundle has no 'tagger' pipe")
	}
	if skipped || model == nil {
		return nil, fmt.Errorf("Tagger: pipe skipped (%s)", skipReason)
	}
	cfgPath := filepath.Join(b.BundlePath(), "tagger", "cfg")
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return nil, fmt.Errorf("Tagger: read tagger/cfg: %w", err)
	}
	var taggerCfg struct {
		Labels []string `json:"labels"`
	}
	if err := json.Unmarshal(raw, &taggerCfg); err != nil {
		return nil, fmt.Errorf("Tagger: parse tagger/cfg: %w", err)
	}
	if len(taggerCfg.Labels) == 0 {
		return nil, fmt.Errorf("Tagger: tagger/cfg has empty labels")
	}
	// Intern labels into the shared StringStore so Apply can resolve hashes
	// later without re-Adding on every call.
	for _, lbl := range taggerCfg.Labels {
		b.BundleVocab().StringStore().Add(lbl)
	}
	classifier, err := newClassifier("Tagger.Apply", model)
	if err != nil {
		return nil, fmt.Errorf("Tagger: %w", err)
	}
	if nO := classifier.outputDim(); nO != 0 && nO != len(taggerCfg.Labels) {
		return nil, fmt.Errorf("Tagger: model output dimension %d != labels %d", nO, len(taggerCfg.Labels))
	}
	return &Tagger{model: model, classifier: classifier, labels: taggerCfg.Labels, src: b}, nil
}

// NewTaggerFromModel constructs a Tagger directly from a hand-built model and
// label list — the synthetic-weights unit test entry point. The vocab is the
// StringStore owner that receives labels via Add and is read by Apply.
func NewTaggerFromModel(model *nn.Model, labels []string, b BundleSource) *Tagger {
	if b != nil {
		for _, lbl := range labels {
			b.BundleVocab().StringStore().Add(lbl)
		}
	}
	classifier, _ := newClassifier("Tagger.Apply", model)
	return &Tagger{model: model, classifier: classifier, labels: labels, src: b}
}

// Apply runs the tagger over a single Doc using a pre-computed tok2vec
// output, writing Token.Tag (interned via d.Vocab.StringStore).
//
// tok2vecOutput must have one row per token (Rows == d.NumTokens()) and Cols
// equal to the model's input width (the listener's nO). The function pushes
// the rows through the model's `with_array(softmax)` sub-layer (Layers[1] of
// the 4-node tree built by buildTaggerV2) wrapped as a single Ragged
// sequence, then argmax per row → labels[i] → token.Tag.
func (t *Tagger) Apply(d *doc.Doc, tok2vecOutput nn.Floats2d) error {
	if d == nil {
		return fmt.Errorf("Tagger.Apply: nil doc")
	}
	if d.NumTokens() == 0 {
		return nil
	}
	if t.classifier == nil {
		return fmt.Errorf("Tagger.Apply: classifier is not initialized")
	}
	scores, err := t.classifier.scores(d, tok2vecOutput, len(t.labels))
	if err != nil {
		return err
	}
	ss := d.Vocab.StringStore()
	for i := 0; i < d.NumTokens(); i++ {
		row := scores.Data[i*scores.Cols : (i+1)*scores.Cols]
		best := argmax(row)
		d.Tokens[i].Tag = ss.Add(t.labels[best])
	}
	return nil
}
