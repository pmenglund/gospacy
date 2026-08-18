package doc

import "github.com/bioshock/gospacy/v3/vocab"

// nounChunkDepLabelsEN is the np_deps list from
// spacy/lang/en/syntax_iterators.py.
var nounChunkDepLabelsEN = []string{
	"oprd",
	"nsubj",
	"dobj",
	"nsubjpass",
	"pcomp",
	"pobj",
	"dative",
	"appos",
	"attr",
	"ROOT",
}

// nounChunkDepLabelsSV is the np_deps list from
// spacy/lang/sv/syntax_iterators.py.
var nounChunkDepLabelsSV = []string{
	"nsubj",
	"nsubj:pass",
	"dobj",
	"obj",
	"iobj",
	"ROOT",
	"appos",
	"nmod",
	"nmod:poss",
}

// NounChunks returns base noun-phrase spans using the syntax iterator for the
// Doc's vocabulary language. Walks tokens left-to-right;
// for each token whose POS is NOUN/PROPN/PRON, emits the [left_edge,i+1)
// span when the dep is in np_deps OR when the dep is "conj" and the
// resolved head's dep is in np_deps. Skips nested chunks by tracking the
// previous chunk's end and rejecting tokens whose left_edge lies at or
// before that boundary.
//
// Caller must have run the parser (sentences without DEP
// labels yield an empty result rather than panicking; spaCy raises
// ValueError in that case but we can't tell "no chunks" from "no parse"
// without a separate has-annotation flag, so we silently return nil).
func (d *Doc) NounChunks() []Span {
	if len(d.Tokens) == 0 {
		return nil
	}
	if d.Vocab == nil {
		return nil
	}
	depLabels := nounChunkDepLabelsEN
	useRightEdge := false
	switch d.Vocab.Language() {
	case "en":
	case "sv":
		depLabels = nounChunkDepLabelsSV
		useRightEdge = true
	default:
		return nil
	}
	ss := d.Vocab.StringStore()
	npDeps := make(map[uint64]struct{}, len(depLabels))
	for _, lab := range depLabels {
		npDeps[ss.Hash(lab)] = struct{}{}
	}
	conjHash := ss.Hash("conj")
	prevEnd := -1
	var out []Span
	for i := range d.Tokens {
		pos := d.Tokens[i].POS
		if pos != vocab.POSNoun && pos != vocab.POSPropn && pos != vocab.POSPron {
			continue
		}
		// left_edge = min index in the token's subtree.
		sub := SubtreeOf(d, i)
		if len(sub) == 0 {
			continue
		}
		leftEdge := sub[0]
		if leftEdge <= prevEnd {
			continue
		}
		dep := d.Tokens[i].Dep
		spanEnd := i + 1
		if useRightEdge {
			spanEnd = sub[len(sub)-1] + 1
		}
		if _, ok := npDeps[dep]; ok {
			prevEnd = spanEnd - 1
			out = append(out, Span{Doc: d, Start: leftEdge, End: spanEnd})
			continue
		}
		if dep == conjHash {
			head := d.Tokens[i].Head
			if head < 0 || head >= len(d.Tokens) {
				continue
			}
			// Climb conj chain while head.dep == conj and head.head.i < head.i.
			for d.Tokens[head].Dep == conjHash && d.Tokens[head].Head < head {
				next := d.Tokens[head].Head
				if next < 0 || next >= len(d.Tokens) {
					break
				}
				head = next
			}
			if _, ok := npDeps[d.Tokens[head].Dep]; ok {
				prevEnd = spanEnd - 1
				out = append(out, Span{Doc: d, Start: leftEdge, End: spanEnd})
			}
		}
	}
	return out
}
