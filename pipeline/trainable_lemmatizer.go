package pipeline

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"unicode/utf8"

	"github.com/vmihailenco/msgpack/v5"

	"github.com/bioshock/gospacy/v3/doc"
	"github.com/bioshock/gospacy/v3/nn"
	"github.com/bioshock/gospacy/v3/vocab"
)

const (
	nullEditTreeID             = uint32(math.MaxUint32)
	maxEditTreeCount           = 1 << 16
	maxEditTreeConfigBytes     = 1 << 20
	maxEditTreePayloadBytes    = 64 << 20
	maxEditTreeDepth           = 256
	maxEditTreeStringRunes     = 4096
	maxEditTreeExpansionRunes  = 4096
	maxEditTreeEvaluationSteps = 8192
)

// TrainableLemmatizer predicts and applies serialized spaCy edit trees. It is
// intentionally separate from Lemmatizer, which remains the English
// rule/lookup implementation.
type TrainableLemmatizer struct {
	classifier *classifier
	labels     []uint32
	trees      []editTree
	vocab      *vocab.Vocab
	topK       int
	backoff    string
	overwrite  bool
}

type editTreeKind uint8

const (
	editTreeSubstitution editTreeKind = iota
	editTreeMatch
)

type editTree struct {
	kind editTreeKind

	orig  string
	subst string

	prefixLen  int
	suffixLen  int
	prefixTree uint32
	suffixTree uint32
}

// NewTrainableLemmatizer loads a trainable edit-tree lemmatizer from the
// official spaCy on-disk component format.
func NewTrainableLemmatizer(b BundleSource) (*TrainableLemmatizer, error) {
	model, skipped, skipReason, ok := b.PipeLookup("lemmatizer")
	if !ok {
		return nil, fmt.Errorf("TrainableLemmatizer: bundle has no 'lemmatizer' pipe")
	}
	if skipped || model == nil {
		return nil, fmt.Errorf("TrainableLemmatizer: pipe skipped (%s)", skipReason)
	}

	cfgPath := filepath.Join(b.BundlePath(), "lemmatizer", "cfg")
	rawCfg, err := readBoundedPipelineFile(cfgPath, maxEditTreeConfigBytes)
	if err != nil {
		return nil, fmt.Errorf("TrainableLemmatizer: read lemmatizer/cfg: %w", err)
	}
	var componentCfg struct {
		Labels []uint32 `json:"labels"`
	}
	if err := json.Unmarshal(rawCfg, &componentCfg); err != nil {
		return nil, fmt.Errorf("TrainableLemmatizer: parse lemmatizer/cfg: %w", err)
	}
	if len(componentCfg.Labels) == 0 {
		return nil, fmt.Errorf("TrainableLemmatizer: lemmatizer/cfg has empty labels")
	}

	treesPath := filepath.Join(b.BundlePath(), "lemmatizer", "trees")
	rawTrees, err := readBoundedPipelineFile(treesPath, maxEditTreePayloadBytes)
	if err != nil {
		return nil, fmt.Errorf("TrainableLemmatizer: read lemmatizer/trees: %w", err)
	}
	trees, err := decodeEditTrees(rawTrees, b.BundleVocab().StringStore())
	if err != nil {
		return nil, fmt.Errorf("TrainableLemmatizer: decode lemmatizer/trees: %w", err)
	}

	config := b.BundleConfig()
	topK := int(config.GetInt("components.lemmatizer.top_k"))
	if topK == 0 {
		topK = 1
	}
	backoff := "orth"
	if config.Has("components.lemmatizer.backoff") {
		backoff = config.GetString("components.lemmatizer.backoff")
	}
	return newTrainableLemmatizer(
		model,
		componentCfg.Labels,
		trees,
		b.BundleVocab(),
		topK,
		backoff,
		config.GetBool("components.lemmatizer.overwrite"),
	)
}

func readBoundedPipelineFile(path string, maxBytes int64) ([]byte, error) {
	entry, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !entry.Mode().IsRegular() {
		return nil, fmt.Errorf("%s is not a regular file", path)
	}
	if entry.Size() < 0 || entry.Size() > maxBytes {
		return nil, fmt.Errorf("%s size %d exceeds limit %d", path, entry.Size(), maxBytes)
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	opened, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if !opened.Mode().IsRegular() || !os.SameFile(entry, opened) {
		return nil, fmt.Errorf("%s changed while opening", path)
	}
	data, err := io.ReadAll(io.LimitReader(file, maxBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxBytes {
		return nil, fmt.Errorf("%s exceeds limit %d while reading", path, maxBytes)
	}
	return data, nil
}

func newTrainableLemmatizer(
	model *nn.Model,
	labels []uint32,
	trees []editTree,
	v *vocab.Vocab,
	topK int,
	backoff string,
	overwrite bool,
) (*TrainableLemmatizer, error) {
	if v == nil {
		return nil, fmt.Errorf("TrainableLemmatizer: nil vocabulary")
	}
	if len(labels) == 0 {
		return nil, fmt.Errorf("TrainableLemmatizer: empty labels")
	}
	if topK <= 0 {
		return nil, fmt.Errorf("TrainableLemmatizer: top_k must be positive, got %d", topK)
	}
	switch backoff {
	case "", "none", "orth", "lower", "norm":
	default:
		return nil, fmt.Errorf("TrainableLemmatizer: unsupported backoff %q", backoff)
	}
	if err := validateEditTrees(trees); err != nil {
		return nil, fmt.Errorf("TrainableLemmatizer: invalid edit trees: %w", err)
	}
	for i, treeID := range labels {
		if uint64(treeID) >= uint64(len(trees)) {
			return nil, fmt.Errorf("TrainableLemmatizer: label %d references tree %d, have %d trees", i, treeID, len(trees))
		}
	}
	classifier, err := newClassifier("TrainableLemmatizer.Apply", model)
	if err != nil {
		return nil, fmt.Errorf("TrainableLemmatizer: %w", err)
	}
	if nO := classifier.outputDim(); nO != 0 && nO != len(labels) {
		return nil, fmt.Errorf("TrainableLemmatizer: model output dimension %d != labels %d", nO, len(labels))
	}
	return &TrainableLemmatizer{
		classifier: classifier,
		labels:     append([]uint32(nil), labels...),
		trees:      append([]editTree(nil), trees...),
		vocab:      v,
		topK:       topK,
		backoff:    backoff,
		overwrite:  overwrite,
	}, nil
}

// Apply predicts an edit tree for every token and writes Token.Lemma. When a
// high-scoring tree is inapplicable, up to top_k candidates are tried before
// the configured token-attribute backoff is used.
func (l *TrainableLemmatizer) Apply(d *doc.Doc, tok2vecOutput nn.Floats2d) error {
	if d == nil {
		return fmt.Errorf("TrainableLemmatizer.Apply: nil doc")
	}
	if d.NumTokens() == 0 {
		return nil
	}
	if l.classifier == nil {
		return fmt.Errorf("TrainableLemmatizer.Apply: classifier is not initialized")
	}
	scores, err := l.classifier.scores(d, tok2vecOutput, len(l.labels))
	if err != nil {
		return err
	}
	k := l.topK
	if k > len(l.labels) {
		k = len(l.labels)
	}
	for i := range d.Tokens {
		tok := &d.Tokens[i]
		if tok.Lemma != 0 && !l.overwrite {
			continue
		}
		row := scores.Data[i*scores.Cols : (i+1)*scores.Cols]
		tryClass := func(classID int) bool {
			lemma, ok := l.applyTree(l.labels[classID], tok.Text)
			if !ok {
				return false
			}
			tok.Lemma = d.Vocab.StringStore().Add(lemma)
			return true
		}
		applied := false
		if k == 1 {
			applied = tryClass(argmax(row))
		} else {
			for _, classID := range rankedIndices(row, k) {
				if tryClass(classID) {
					applied = true
					break
				}
			}
		}
		if !applied {
			tok.Lemma = l.backoffHash(tok)
		}
	}
	return nil
}

func (l *TrainableLemmatizer) backoffHash(tok *doc.Token) uint64 {
	switch l.backoff {
	case "orth":
		return tok.Orth
	case "lower":
		return tok.Lower
	case "norm":
		return tok.Norm
	default:
		return 0
	}
}

func (l *TrainableLemmatizer) applyTree(treeID uint32, form string) (string, bool) {
	if uint64(treeID) >= uint64(len(l.trees)) {
		return "", false
	}
	formRunes := []rune(form)
	if len(formRunes) > math.MaxInt-maxEditTreeExpansionRunes {
		return "", false
	}
	pieces := make([]rune, 0, len(formRunes))
	steps := 0
	if !applyEditTree(l.trees, treeID, formRunes, &pieces, 0,
		len(formRunes)+maxEditTreeExpansionRunes, &steps) {
		return "", false
	}
	return string(pieces), true
}

func applyEditTree(
	trees []editTree,
	treeID uint32,
	formPart []rune,
	pieces *[]rune,
	depth, outputLimit int,
	steps *int,
) bool {
	if uint64(treeID) >= uint64(len(trees)) || depth >= maxEditTreeDepth ||
		steps == nil || *steps >= maxEditTreeEvaluationSteps {
		return false
	}
	*steps = *steps + 1
	tree := trees[treeID]
	if tree.kind == editTreeSubstitution {
		if string(formPart) != tree.orig {
			return false
		}
		return appendEditRunes(pieces, []rune(tree.subst), outputLimit)
	}
	if tree.prefixLen < 0 || tree.suffixLen < 0 ||
		tree.prefixLen > len(formPart) || tree.suffixLen > len(formPart)-tree.prefixLen {
		return false
	}
	suffixStart := len(formPart) - tree.suffixLen
	if tree.prefixTree != nullEditTreeID {
		if !applyEditTree(trees, tree.prefixTree, formPart[:tree.prefixLen], pieces, depth+1, outputLimit, steps) {
			return false
		}
	}
	if !appendEditRunes(pieces, formPart[tree.prefixLen:suffixStart], outputLimit) {
		return false
	}
	if tree.suffixTree != nullEditTreeID {
		if !applyEditTree(trees, tree.suffixTree, formPart[suffixStart:], pieces, depth+1, outputLimit, steps) {
			return false
		}
	}
	return true
}

func appendEditRunes(dst *[]rune, src []rune, limit int) bool {
	if len(*dst) > limit || len(src) > limit-len(*dst) {
		return false
	}
	*dst = append(*dst, src...)
	return true
}

func decodeEditTrees(raw []byte, strings *vocab.StringStore) ([]editTree, error) {
	if strings == nil {
		return nil, fmt.Errorf("nil string store")
	}
	if len(raw) > maxEditTreePayloadBytes {
		return nil, fmt.Errorf("edit-tree payload length %d exceeds limit %d", len(raw), maxEditTreePayloadBytes)
	}
	r := bytes.NewReader(raw)
	dec := msgpack.NewDecoder(r)
	envelopeLen, err := dec.DecodeMapLen()
	if err != nil {
		return nil, err
	}
	if envelopeLen < 0 || envelopeLen > 8 {
		return nil, fmt.Errorf("edit-tree envelope field count %d exceeds limit 8", envelopeLen)
	}
	var trees []editTree
	seenTrees := false
	for i := 0; i < envelopeLen; i++ {
		key, err := decodeEditTreeString(dec, 32)
		if err != nil {
			return nil, fmt.Errorf("envelope field %d: %w", i, err)
		}
		if key != "trees" {
			return nil, fmt.Errorf("unexpected edit-tree envelope field %q", key)
		}
		if seenTrees {
			return nil, fmt.Errorf("duplicate edit-tree envelope field %q", key)
		}
		seenTrees = true
		treeCount, err := dec.DecodeArrayLen()
		if err != nil {
			return nil, fmt.Errorf("decode trees length: %w", err)
		}
		if treeCount <= 0 {
			return nil, fmt.Errorf("empty trees")
		}
		if treeCount > maxEditTreeCount {
			return nil, fmt.Errorf("too many trees: %d exceeds %d", treeCount, maxEditTreeCount)
		}
		// Every encoded tree requires at least one byte. Reject impossible tiny
		// envelopes before allocating the destination slice.
		if treeCount > r.Len() {
			return nil, fmt.Errorf("trees length %d exceeds remaining payload bytes %d", treeCount, r.Len())
		}
		trees = make([]editTree, treeCount)
		for j := range trees {
			tree, err := decodeEditTreeFromDecoder(dec, strings)
			if err != nil {
				return nil, fmt.Errorf("tree %d: %w", j, err)
			}
			trees[j] = tree
		}
	}
	if !seenTrees || len(trees) == 0 {
		return nil, fmt.Errorf("empty trees")
	}
	if r.Len() != 0 {
		return nil, fmt.Errorf("edit-tree envelope has %d trailing bytes", r.Len())
	}
	if err := validateEditTrees(trees); err != nil {
		return nil, err
	}
	return trees, nil
}

func decodeEditTreeFromDecoder(dec *msgpack.Decoder, strings *vocab.StringStore) (editTree, error) {
	fieldCount, err := dec.DecodeMapLen()
	if err != nil {
		return editTree{}, err
	}
	if fieldCount < 0 || fieldCount > 4 {
		return editTree{}, fmt.Errorf("node field count %d exceeds limit 4", fieldCount)
	}
	values := make(map[string]uint64, fieldCount)
	for i := 0; i < fieldCount; i++ {
		key, err := decodeEditTreeString(dec, 32)
		if err != nil {
			return editTree{}, fmt.Errorf("field %d name: %w", i, err)
		}
		switch key {
		case "orig", "subst", "prefix_len", "suffix_len", "prefix_tree", "suffix_tree":
		default:
			return editTree{}, fmt.Errorf("node has unrecognized field %q", key)
		}
		if _, ok := values[key]; ok {
			return editTree{}, fmt.Errorf("node has duplicate field %q", key)
		}
		value, err := dec.DecodeUint64()
		if err != nil {
			return editTree{}, fmt.Errorf("%s: %w", key, err)
		}
		values[key] = value
	}

	_, hasOrig := values["orig"]
	_, hasSubst := values["subst"]
	_, hasPrefixLen := values["prefix_len"]
	_, hasSuffixLen := values["suffix_len"]
	_, hasPrefixTree := values["prefix_tree"]
	_, hasSuffixTree := values["suffix_tree"]
	switch {
	case hasOrig || hasSubst:
		if !hasOrig || !hasSubst || len(values) != 2 {
			return editTree{}, fmt.Errorf("substitution node must contain exactly orig and subst")
		}
		orig, ok := strings.Lookup(values["orig"])
		if !ok {
			return editTree{}, fmt.Errorf("unresolved orig string hash %d", values["orig"])
		}
		subst, ok := strings.Lookup(values["subst"])
		if !ok {
			return editTree{}, fmt.Errorf("unresolved subst string hash %d", values["subst"])
		}
		return editTree{kind: editTreeSubstitution, orig: orig, subst: subst}, nil
	case hasPrefixLen || hasSuffixLen || hasPrefixTree || hasSuffixTree:
		if !hasPrefixLen || !hasSuffixLen || !hasPrefixTree || !hasSuffixTree || len(values) != 4 {
			return editTree{}, fmt.Errorf("match node must contain exactly prefix_len, suffix_len, prefix_tree, and suffix_tree")
		}
		if values["prefix_len"] > uint64(math.MaxInt) {
			return editTree{}, fmt.Errorf("prefix_len: invalid unsigned integer")
		}
		if values["suffix_len"] > uint64(math.MaxInt) {
			return editTree{}, fmt.Errorf("suffix_len: invalid unsigned integer")
		}
		prefixTree, err := uint32TreeReference(values["prefix_tree"])
		if err != nil {
			return editTree{}, fmt.Errorf("prefix_tree: %w", err)
		}
		suffixTree, err := uint32TreeReference(values["suffix_tree"])
		if err != nil {
			return editTree{}, fmt.Errorf("suffix_tree: %w", err)
		}
		return editTree{
			kind: editTreeMatch, prefixLen: int(values["prefix_len"]), suffixLen: int(values["suffix_len"]),
			prefixTree: prefixTree, suffixTree: suffixTree,
		}, nil
	default:
		return editTree{}, fmt.Errorf("node has no recognized fields")
	}
}

func decodeEditTreeString(dec *msgpack.Decoder, limit int) (string, error) {
	length, err := dec.DecodeBytesLen()
	if err != nil {
		return "", err
	}
	if length < 0 || length > limit {
		return "", fmt.Errorf("string length %d exceeds limit %d", length, limit)
	}
	data := make([]byte, length)
	if err := dec.ReadFull(data); err != nil {
		return "", err
	}
	return string(data), nil
}

func uint32TreeReference(value uint64) (uint32, error) {
	if value > math.MaxUint32 {
		return 0, fmt.Errorf("value %d exceeds uint32", value)
	}
	return uint32(value), nil
}

func validateEditTrees(trees []editTree) error {
	if len(trees) == 0 {
		return fmt.Errorf("empty trees")
	}
	if len(trees) > maxEditTreeCount {
		return fmt.Errorf("too many trees: %d exceeds %d", len(trees), maxEditTreeCount)
	}
	for i, tree := range trees {
		if tree.kind != editTreeSubstitution && tree.kind != editTreeMatch {
			return fmt.Errorf("tree %d has invalid kind %d", i, tree.kind)
		}
		if tree.kind == editTreeSubstitution {
			if utf8.RuneCountInString(tree.orig) > maxEditTreeStringRunes ||
				utf8.RuneCountInString(tree.subst) > maxEditTreeStringRunes {
				return fmt.Errorf("tree %d substitution string exceeds %d runes", i, maxEditTreeStringRunes)
			}
			continue
		}
		if tree.prefixLen < 0 || tree.suffixLen < 0 {
			return fmt.Errorf("tree %d has negative match length", i)
		}
		for _, ref := range []uint32{tree.prefixTree, tree.suffixTree} {
			if ref != nullEditTreeID && uint64(ref) >= uint64(len(trees)) {
				return fmt.Errorf("tree %d references tree %d, have %d trees", i, ref, len(trees))
			}
		}
	}

	type frame struct {
		id   int
		next int
	}
	colors := make([]uint8, len(trees))
	depths := make([]int, len(trees))
	for start := range trees {
		if colors[start] != 0 {
			continue
		}
		colors[start] = 1
		stack := []frame{{id: start}}
		for len(stack) > 0 {
			top := &stack[len(stack)-1]
			tree := trees[top.id]
			if tree.kind == editTreeMatch && top.next < 2 {
				refs := [2]uint32{tree.prefixTree, tree.suffixTree}
				ref := refs[top.next]
				top.next++
				if ref == nullEditTreeID {
					continue
				}
				switch colors[ref] {
				case 0:
					colors[ref] = 1
					stack = append(stack, frame{id: int(ref)})
				case 1:
					return fmt.Errorf("cycle detected at tree %d", ref)
				}
				continue
			}

			depth := 1
			if tree.kind == editTreeMatch {
				for _, ref := range [2]uint32{tree.prefixTree, tree.suffixTree} {
					if ref != nullEditTreeID && depths[ref]+1 > depth {
						depth = depths[ref] + 1
					}
				}
			}
			if depth > maxEditTreeDepth {
				return fmt.Errorf("tree %d depth %d exceeds %d", top.id, depth, maxEditTreeDepth)
			}
			depths[top.id] = depth
			colors[top.id] = 2
			stack = stack[:len(stack)-1]
		}
	}
	return nil
}
