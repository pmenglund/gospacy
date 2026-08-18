package layers

import (
	"fmt"
	"math"

	"github.com/bioshock/gospacy/v3/doc"
	"github.com/bioshock/gospacy/v3/nn"
	"github.com/bioshock/gospacy/v3/vocab"
)

const (
	maxStaticVectorDimension    = 1 << 20
	maxStaticVectorWorkElements = 64 << 20 // 256 MiB of float32 scratch/output
)

// StaticVectors mirrors spacy.ml.staticvectors.StaticVectors.
//
// Inference contract (two dispatch arms, matching upstream's polymorphism on
// input kind):
//
//  1. nn.Ints1d of resolved row indices → nn.Floats2d{Rows, nO}. Used by
//     per-layer unit tests where the lookup is mocked. Row index -1 marks an
//     OOV token (zero output row).
//
//  2. []any (List[*doc.Doc]) → nn.Ragged{Cols=nO, Lengths=per-doc-tok-count}.
//     Used in the real tok2vec graph for en_core_web_md / _lg. The layer
//     resolves keyed ORTH rows in default mode or synthesizes floret subword
//     vectors from token text, then applies the projection. Only default-mode
//     OOV rows are zeroed.
//
// Dims:
//
//	nO : output dim (= MultiHashEmbed.width, e.g. 96 in en_core_web_md/lg)
//	nM : vector-table column width (= upstream "vecW", typically 300)
//
// Params:
//
//	W : (nO, nM) linear projection (= spacy's `model.get_param("W")`)
//
// Attrs (populated externally — NOT serialised in the thinc payload):
//
//	"vocab_vectors" : *vocab.Vectors    (bundle loader sets this from
//	                                     vocab/vectors after FromBytes)
//	"vectors"       : []float32         (fallback flat-table for unit tests
//	                                     that skip the Vocab dependency)
//	"nV"            : int               (row count when "vectors" is set)
//
// Note: in production (md/lg), the layer reads from "vocab_vectors". In unit
// tests we set "vectors"+"nV" directly so we don't need a *vocab.Vectors.
func StaticVectors(ops nn.Ops, nO, nM int) *nn.Model {
	return &nn.Model{
		Name:   "static_vectors",
		Ops:    ops,
		Dims:   map[string]int{"nO": nO, "nM": nM},
		Params: map[string][]float32{"W": nil},
		Attrs: map[string]any{
			"vocab_vectors": (*vocab.Vectors)(nil),
			"vectors":       []float32(nil),
			"nV":            int(0),
		},
		Forward: func(m *nn.Model, X any) (any, error) {
			switch in := X.(type) {
			case nn.Ints1d:
				out, err := projectRows(m, in.Data)
				if err != nil {
					return nil, err
				}
				return out, nil
			case []any:
				return forwardDocs(m, in)
			default:
				return nil, fmt.Errorf("StaticVectors: expected Ints1d or []any, got %T", X)
			}
		},
	}
}

// projectRows gathers vector rows (per the int32 row index slice; -1 → zero
// row) and applies the W.T projection. Returns Floats2d (len(rows), nO).
//
// Reads the vector table from Attrs["vectors"] (raw flat slice + nV) when set,
// else from Attrs["vocab_vectors"].
func projectRows(m *nn.Model, rows []int32) (nn.Floats2d, error) {
	_, nM, err := staticVectorDims(m)
	if err != nil {
		return nn.Floats2d{}, err
	}
	N := len(rows)

	flatVecs, nV, err := tableFrom(m, nM)
	if err != nil {
		return nn.Floats2d{}, err
	}

	lookupElements, err := staticVectorProduct("rows*nM", N, nM, maxStaticVectorWorkElements)
	if err != nil {
		return nn.Floats2d{}, err
	}
	lookup := make([]float32, lookupElements)
	for i, r := range rows {
		ri := int(r)
		if ri < 0 {
			continue // OOV → leave zeros
		}
		if ri >= nV {
			return nn.Floats2d{}, fmt.Errorf("StaticVectors: row index %d out of range [0, %d)", ri, nV)
		}
		copy(lookup[i*nM:(i+1)*nM], flatVecs[ri*nM:(ri+1)*nM])
	}
	return projectDense(m, lookup, N)
}

// projectDense applies the serialized W projection to N already-resolved
// vectors. lookup must be row-major (N,nM).
func projectDense(m *nn.Model, lookup []float32, N int) (nn.Floats2d, error) {
	nO, nM, err := staticVectorDims(m)
	if err != nil {
		return nn.Floats2d{}, err
	}
	if N < 0 {
		return nn.Floats2d{}, fmt.Errorf("StaticVectors: rows must be non-negative, got %d", N)
	}
	W := m.Params["W"]
	wElements, err := staticVectorProduct("nO*nM", nO, nM, maxStaticVectorWorkElements)
	if err != nil {
		return nn.Floats2d{}, err
	}
	if len(W) != wElements {
		return nn.Floats2d{}, fmt.Errorf(
			"StaticVectors: W has %d floats, expected nO*nM=%d (nO=%d nM=%d)",
			len(W), wElements, nO, nM,
		)
	}
	lookupElements, err := staticVectorProduct("rows*nM", N, nM, maxStaticVectorWorkElements)
	if err != nil {
		return nn.Floats2d{}, err
	}
	if len(lookup) != lookupElements {
		return nn.Floats2d{}, fmt.Errorf(
			"StaticVectors: dense input has %d floats, expected rows*nM=%d",
			len(lookup), lookupElements,
		)
	}
	if N == 0 {
		return nn.Floats2d{Data: nil, Rows: 0, Cols: nO}, nil
	}
	outElements, err := staticVectorProduct("rows*nO", N, nO, maxStaticVectorWorkElements)
	if err != nil {
		return nn.Floats2d{}, err
	}
	if m.Ops == nil {
		return nn.Floats2d{}, fmt.Errorf("StaticVectors: nil Ops")
	}
	out := make([]float32, outElements)
	zeroBias := make([]float32, nO)
	m.Ops.Affine(out, lookup, N, nM, W, nO, zeroBias)
	return nn.Floats2d{Data: out, Rows: N, Cols: nO}, nil
}

// tableFrom returns the underlying vector table as a flat float32 slice and
// nV. Prefers Attrs["vocab_vectors"] (production path); falls back to
// Attrs["vectors"]+Attrs["nV"] (unit-test path).
func tableFrom(m *nn.Model, nM int) ([]float32, int, error) {
	if nM <= 0 || nM > maxStaticVectorDimension {
		return nil, 0, fmt.Errorf("StaticVectors: nM must be in [1,%d], got %d", maxStaticVectorDimension, nM)
	}
	if vec, ok := m.Attrs["vocab_vectors"].(*vocab.Vectors); ok && vec != nil && vec.Rows() > 0 {
		if vec.Cols() != nM {
			return nil, 0, fmt.Errorf(
				"StaticVectors: vocab.Vectors cols=%d, expected nM=%d",
				vec.Cols(), nM,
			)
		}
		return vec.Data(), vec.Rows(), nil
	}
	flatVecs, _ := m.Attrs["vectors"].([]float32)
	nV, _ := m.Attrs["nV"].(int)
	if nV < 0 {
		return nil, 0, fmt.Errorf("StaticVectors: nV must be non-negative, got %d", nV)
	}
	tableElements, err := staticVectorProduct("nV*nM", nV, nM, math.MaxInt)
	if err != nil {
		return nil, 0, err
	}
	if nV > 0 && len(flatVecs) != tableElements {
		return nil, 0, fmt.Errorf(
			"StaticVectors: vectors has %d floats, expected nV*nM=%d (nV=%d nM=%d)",
			len(flatVecs), tableElements, nV, nM,
		)
	}
	return flatVecs, nV, nil
}

func staticVectorDims(m *nn.Model) (nO, nM int, err error) {
	if m == nil {
		return 0, 0, fmt.Errorf("StaticVectors: nil model")
	}
	nO = m.Dims["nO"]
	nM = m.Dims["nM"]
	if nO <= 0 || nO > maxStaticVectorDimension {
		return 0, 0, fmt.Errorf("StaticVectors: nO must be in [1,%d], got %d", maxStaticVectorDimension, nO)
	}
	if nM <= 0 || nM > maxStaticVectorDimension {
		return 0, 0, fmt.Errorf("StaticVectors: nM must be in [1,%d], got %d", maxStaticVectorDimension, nM)
	}
	return nO, nM, nil
}

func staticVectorProduct(name string, left, right, limit int) (int, error) {
	if left < 0 || right < 0 {
		return 0, fmt.Errorf("StaticVectors: %s has negative factor %d*%d", name, left, right)
	}
	if left != 0 && right > math.MaxInt/left {
		return 0, fmt.Errorf("StaticVectors: %s dimensions %d*%d overflow int", name, left, right)
	}
	product := left * right
	if product > limit {
		return 0, fmt.Errorf("StaticVectors: %s has %d elements, limit %d", name, product, limit)
	}
	return product, nil
}

// forwardDocs resolves vectors through vocab.Vectors, applies the projection,
// and emits a Ragged matching the per-doc token counts. Mirrors upstream's
// spacy.ml.staticvectors.forward:
//
//	default: rows = vectors.find(keys); V = vectors.data[rows]
//	floret:  V = vectors.get_batch(keys)
//	vectors_data = gemm(V, W, trans2=True)
//	default only: vectors_data[rows < 0] = 0
//	return Ragged(vectors_data, lengths=[len(doc) for doc in docs])
func forwardDocs(m *nn.Model, docs []any) (nn.Ragged, error) {
	nO, nM, err := staticVectorDims(m)
	if err != nil {
		return nn.Ragged{}, err
	}
	totalTokens := 0
	for i, raw := range docs {
		d, ok := raw.(*doc.Doc)
		if !ok {
			return nn.Ragged{}, fmt.Errorf("StaticVectors: item %d is %T, want *doc.Doc", i, raw)
		}
		if d.NumTokens() > math.MaxInt-totalTokens {
			return nn.Ragged{}, fmt.Errorf("StaticVectors: total token count overflows int")
		}
		totalTokens += d.NumTokens()
	}
	if totalTokens == 0 {
		return nn.Ragged{Data: nil, Lengths: make([]int32, len(docs)), Cols: nO}, nil
	}

	vec, ok := m.Attrs["vocab_vectors"].(*vocab.Vectors)
	if !ok || vec == nil {
		return nn.Ragged{}, fmt.Errorf("StaticVectors: missing vocab_vectors attr for doc-mode forward")
	}
	if vec.Cols() != nM {
		return nn.Ragged{}, fmt.Errorf(
			"StaticVectors: vocab.Vectors cols=%d, expected nM=%d",
			vec.Cols(), nM,
		)
	}
	lookupElements, err := staticVectorProduct("tokens*nM", totalTokens, vec.Cols(), maxStaticVectorWorkElements)
	if err != nil {
		return nn.Ragged{}, err
	}

	lengths := make([]int32, len(docs))
	if vec.IsFloret() {
		lookup := make([]float32, 0, lookupElements)
		cache := make(map[string][]float32)
		for i, raw := range docs {
			d := raw.(*doc.Doc) // type-checked above
			lengths[i] = int32(d.NumTokens())
			for _, tok := range d.Tokens {
				row, cached := cache[tok.Text]
				if !cached {
					var hit bool
					row, hit = vec.Vector(tok.Text)
					if !hit || len(row) != vec.Cols() {
						return nn.Ragged{}, fmt.Errorf("StaticVectors: failed floret lookup for %q", tok.Text)
					}
					cache[tok.Text] = row
				}
				lookup = append(lookup, row...)
			}
		}
		proj, err := projectDense(m, lookup, totalTokens)
		if err != nil {
			return nn.Ragged{}, err
		}
		return nn.Ragged{Data: proj.Data, Lengths: lengths, Cols: nO}, nil
	}

	rows := make([]int32, 0, totalTokens)
	for i, raw := range docs {
		d := raw.(*doc.Doc) // type-checked above
		lengths[i] = int32(d.NumTokens())
		for _, tok := range d.Tokens {
			// upstream uses ORTH (= the literal surface form hash) as the
			// lookup key. Token.Orth is precisely that — see
			// tokenizer/tokenizer.go which interns Tok.Text via
			// vocab.StringStore.Add.
			ri, hit := vec.RowIndex(tok.Orth)
			if !hit {
				rows = append(rows, -1)
				continue
			}
			rows = append(rows, int32(ri))
		}
	}

	proj, err := projectRows(m, rows)
	if err != nil {
		return nn.Ragged{}, err
	}
	return nn.Ragged{Data: proj.Data, Lengths: lengths, Cols: nO}, nil
}
