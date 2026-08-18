package pipeline

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/bioshock/gospacy/v3/doc"
	"github.com/bioshock/gospacy/v3/nn"
)

// Morphologizer predicts a combined POS/morphology class for each token and
// writes Token.POS and Token.Morph. Class order is the serialized insertion
// order of labels_morph; it must not be reconstructed from a Go map.
type Morphologizer struct {
	classifier *classifier
	labels     []morphologizerLabel
	overwrite  bool
	extend     bool
}

type morphologizerLabel struct {
	name  string
	morph string
	pos   uint64
}

type morphologizerConfig struct {
	labelsMorph []orderedStringPair
	labelsPOS   map[string]uint64
	overwrite   bool
	extend      bool
}

type orderedStringPair struct {
	key   string
	value string
}

// NewMorphologizer loads the official spaCy morphologizer model metadata.
func NewMorphologizer(b BundleSource) (*Morphologizer, error) {
	model, skipped, skipReason, ok := b.PipeLookup("morphologizer")
	if !ok {
		return nil, fmt.Errorf("Morphologizer: bundle has no 'morphologizer' pipe")
	}
	if skipped || model == nil {
		return nil, fmt.Errorf("Morphologizer: pipe skipped (%s)", skipReason)
	}

	cfgPath := filepath.Join(b.BundlePath(), "morphologizer", "cfg")
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return nil, fmt.Errorf("Morphologizer: read morphologizer/cfg: %w", err)
	}
	cfg, err := parseMorphologizerConfig(raw)
	if err != nil {
		return nil, fmt.Errorf("Morphologizer: parse morphologizer/cfg: %w", err)
	}
	labels := make([]morphologizerLabel, 0, len(cfg.labelsMorph))
	seen := make(map[string]struct{}, len(cfg.labelsMorph))
	for _, pair := range cfg.labelsMorph {
		if _, duplicate := seen[pair.key]; duplicate {
			return nil, fmt.Errorf("Morphologizer: duplicate labels_morph key %q", pair.key)
		}
		seen[pair.key] = struct{}{}
		pos, ok := cfg.labelsPOS[pair.key]
		if !ok {
			return nil, fmt.Errorf("Morphologizer: labels_pos missing key %q", pair.key)
		}
		labels = append(labels, morphologizerLabel{name: pair.key, morph: pair.value, pos: pos})
	}
	if len(labels) == 0 {
		return nil, fmt.Errorf("Morphologizer: empty labels_morph")
	}
	if len(cfg.labelsPOS) != len(labels) {
		return nil, fmt.Errorf("Morphologizer: labels_pos has %d entries, labels_morph has %d", len(cfg.labelsPOS), len(labels))
	}

	classifier, err := newClassifier("Morphologizer.Apply", model)
	if err != nil {
		return nil, fmt.Errorf("Morphologizer: %w", err)
	}
	if nO := classifier.outputDim(); nO != 0 && nO != len(labels) {
		return nil, fmt.Errorf("Morphologizer: model output dimension %d != labels %d", nO, len(labels))
	}

	return &Morphologizer{
		classifier: classifier,
		labels:     labels,
		overwrite:  cfg.overwrite,
		extend:     cfg.extend,
	}, nil
}

func parseMorphologizerConfig(raw []byte) (morphologizerConfig, error) {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return morphologizerConfig{}, err
	}
	morphRaw, ok := envelope["labels_morph"]
	if !ok {
		return morphologizerConfig{}, fmt.Errorf("missing labels_morph")
	}
	labelsMorph, err := decodeOrderedStringObject(morphRaw)
	if err != nil {
		return morphologizerConfig{}, fmt.Errorf("labels_morph: %w", err)
	}
	var labelsPOS map[string]uint64
	if rawPOS, ok := envelope["labels_pos"]; !ok {
		return morphologizerConfig{}, fmt.Errorf("missing labels_pos")
	} else if err := json.Unmarshal(rawPOS, &labelsPOS); err != nil {
		return morphologizerConfig{}, fmt.Errorf("labels_pos: %w", err)
	}
	if labelsPOS == nil {
		return morphologizerConfig{}, fmt.Errorf("labels_pos is null")
	}
	var overwrite, extend bool
	if value, ok := envelope["overwrite"]; ok {
		if err := json.Unmarshal(value, &overwrite); err != nil {
			return morphologizerConfig{}, fmt.Errorf("overwrite: %w", err)
		}
	}
	if value, ok := envelope["extend"]; ok {
		if err := json.Unmarshal(value, &extend); err != nil {
			return morphologizerConfig{}, fmt.Errorf("extend: %w", err)
		}
	}
	return morphologizerConfig{
		labelsMorph: labelsMorph,
		labelsPOS:   labelsPOS,
		overwrite:   overwrite,
		extend:      extend,
	}, nil
}

func decodeOrderedStringObject(raw []byte) ([]orderedStringPair, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	open, err := dec.Token()
	if err != nil {
		return nil, err
	}
	if delim, ok := open.(json.Delim); !ok || delim != '{' {
		return nil, fmt.Errorf("expected object")
	}
	var out []orderedStringPair
	seen := map[string]struct{}{}
	for dec.More() {
		keyToken, err := dec.Token()
		if err != nil {
			return nil, err
		}
		key, ok := keyToken.(string)
		if !ok {
			return nil, fmt.Errorf("object key has type %T", keyToken)
		}
		if _, duplicate := seen[key]; duplicate {
			return nil, fmt.Errorf("duplicate key %q", key)
		}
		seen[key] = struct{}{}
		var value string
		if err := dec.Decode(&value); err != nil {
			return nil, fmt.Errorf("key %q: %w", key, err)
		}
		out = append(out, orderedStringPair{key: key, value: value})
	}
	closeToken, err := dec.Token()
	if err != nil {
		return nil, err
	}
	if delim, ok := closeToken.(json.Delim); !ok || delim != '}' {
		return nil, fmt.Errorf("expected object close")
	}
	if dec.More() {
		return nil, fmt.Errorf("unexpected trailing data")
	}
	return out, nil
}

// Apply predicts and writes POS/morphology using a shared tok2vec output.
func (m *Morphologizer) Apply(d *doc.Doc, tok2vecOutput nn.Floats2d) error {
	if d == nil {
		return fmt.Errorf("Morphologizer.Apply: nil doc")
	}
	if d.NumTokens() == 0 {
		return nil
	}
	if m.classifier == nil {
		return fmt.Errorf("Morphologizer.Apply: classifier is not initialized")
	}
	scores, err := m.classifier.scores(d, tok2vecOutput, len(m.labels))
	if err != nil {
		return err
	}
	for i := range d.Tokens {
		row := scores.Data[i*scores.Cols : (i+1)*scores.Cols]
		label := m.labels[argmax(row)]
		tok := &d.Tokens[i]
		if tok.Morph == "" || m.overwrite || m.extend {
			switch {
			case m.extend && m.overwrite:
				tok.Morph = mergeMorph(tok.Morph, label.morph)
			case m.extend:
				tok.Morph = mergeMorph(label.morph, tok.Morph)
			default:
				tok.Morph = label.morph
			}
		}
		if tok.POS == 0 || m.overwrite {
			tok.POS = label.pos
		}
	}
	return nil
}

func mergeMorph(base, overlay string) string {
	features := parseMorphFeatures(base)
	for key, value := range parseMorphFeatures(overlay) {
		features[key] = value
	}
	if len(features) == 0 {
		return ""
	}
	keys := make([]string, 0, len(features))
	for key := range features {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, key := range keys {
		parts = append(parts, key+"="+features[key])
	}
	return strings.Join(parts, "|")
}

func parseMorphFeatures(value string) map[string]string {
	features := map[string]string{}
	if value == "" || value == "_" {
		return features
	}
	for _, item := range strings.Split(value, "|") {
		key, featureValue, ok := strings.Cut(item, "=")
		if !ok || key == "" {
			continue
		}
		features[key] = featureValue
	}
	return features
}
