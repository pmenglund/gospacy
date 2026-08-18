package vocab

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/bioshock/gospacy/v3/internal/murmur"
	"github.com/vmihailenco/msgpack/v5"
)

const (
	vectorsModeDefault = "default"
	vectorsModeFloret  = "floret"
	orthAttr           = 65

	maxVectorsFileBytes  = 768 << 20
	maxKey2RowFileBytes  = 256 << 20
	maxVectorsConfigSize = 1 << 20
	maxKey2RowEntries    = 1 << 20
	maxFloretNGramSize   = 16
	maxFloretBoundaryLen = 8
)

// Vectors holds a word-vector matrix and a hash→row index. Mirrors
// spacy.vectors.Vectors in default mode. Empty Vectors (no rows) is valid
// and is the default for en_core_web_sm.
type Vectors struct {
	data    []float32      // flattened (rows*cols) row-major
	cols    int            // dimensionality per row
	key2row map[uint64]int // orth-hash → row index

	mode      string
	minn      int
	maxn      int
	hashCount int
	hashSeed  uint32
	bow       string
	eow       string
	attr      int
}

type vectorsDiskConfig struct {
	Mode      string `json:"mode"`
	Minn      int    `json:"minn"`
	Maxn      int    `json:"maxn"`
	HashCount int    `json:"hash_count"`
	HashSeed  uint32 `json:"hash_seed"`
	BOW       string `json:"bow"`
	EOW       string `json:"eow"`
	Attr      int    `json:"attr"`
}

// NumKeys returns len(v.key2row).
func (v *Vectors) NumKeys() int { return len(v.key2row) }

// Rows returns the number of vector rows.
func (v *Vectors) Rows() int {
	if v.cols == 0 {
		return 0
	}
	return len(v.data) / v.cols
}

// Cols returns the per-row dimensionality.
func (v *Vectors) Cols() int { return v.cols }

// Mode reports the spaCy vector-table mode. The zero value is the historical
// "default" keyed-vector mode.
func (v *Vectors) Mode() string {
	if v == nil || v.mode == "" {
		return vectorsModeDefault
	}
	return v.mode
}

// IsFloret reports whether vectors are computed from floret subword hashes.
func (v *Vectors) IsFloret() bool { return v != nil && v.Mode() == vectorsModeFloret }

// Row returns the vector for a given orth hash, or (nil,false) if absent.
// The returned slice is a view into v.data; do not mutate.
func (v *Vectors) Row(hash uint64) ([]float32, bool) {
	if v.cols == 0 {
		return nil, false
	}
	r, ok := v.key2row[hash]
	if !ok {
		return nil, false
	}
	off := r * v.cols
	if off+v.cols > len(v.data) {
		return nil, false
	}
	return v.data[off : off+v.cols], true
}

// RowIndex returns the row index for a given orth hash, or (-1, false) if
// absent. Used by the StaticVectors layer to feed Ints1d into the gemm path.
func (v *Vectors) RowIndex(hash uint64) (int, bool) {
	r, ok := v.key2row[hash]
	if !ok {
		return -1, false
	}
	return r, true
}

// Data returns the flat (rows*cols) float32 backing slice. The caller must not
// mutate the returned slice — it is a view into v.data. Used by the
// StaticVectors layer to perform batched row lookups without re-resolving the
// hash → row mapping inside the layer.
func (v *Vectors) Data() []float32 { return v.data }

// Vector returns the vector for text. Default-mode tables resolve the same
// canonical string hash used by StringStore and can miss. Floret tables
// synthesize a vector for every non-empty string; the empty string is the
// defined all-zero vector.
//
// The returned default-mode slice aliases the immutable table. A floret
// result is newly allocated and may be mutated by the caller.
func (v *Vectors) Vector(text string) ([]float32, bool) {
	if v == nil || v.cols == 0 {
		return nil, false
	}
	if !v.IsFloret() {
		return v.Row(new(StringStore).Hash(text))
	}
	if v.Rows() == 0 || v.hashCount < 1 || v.hashCount > 4 ||
		v.minn <= 0 || v.maxn < v.minn || v.maxn > maxFloretNGramSize {
		return nil, false
	}

	out := make([]float32, v.cols)
	if text == "" {
		return out, true
	}
	padded := []rune(v.bow + text + v.eow)
	ngramCount, ok := v.floretNGramCount(len(padded))
	if !ok || ngramCount > int(^uint(0)>>1)/v.hashCount {
		return nil, false // guarded by config validation; keep zero values safe
	}
	count := ngramCount * v.hashCount
	scale := float32(1) / float32(count)
	rows := v.Rows()
	v.forEachFloretNGram(padded, func(ngram string) {
		hashes := murmur.Hash3X64_128([]byte(ngram), v.hashSeed)
		for i := 0; i < v.hashCount; i++ {
			row := int(hashes[i] % uint32(rows))
			off := row * v.cols
			for col := range out {
				out[col] += scale * v.data[off+col]
			}
		}
	})
	return out, true
}

func (v *Vectors) floretNGramCount(paddedLen int) (int, bool) {
	count := 1 // the complete padded key is always first
	maxInt := int(^uint(0) >> 1)
	for size := v.minn; size <= v.maxn; size++ {
		if size > paddedLen {
			continue
		}
		n := paddedLen - size + 1
		if n > maxInt-count {
			return 0, false
		}
		count += n
	}
	return count, true
}

func (v *Vectors) forEachFloretNGram(padded []rune, visit func(string)) {
	visit(string(padded))
	for size := v.minn; size <= v.maxn; size++ {
		for start := 0; start+size <= len(padded); start++ {
			visit(string(padded[start : start+size]))
		}
	}
}

// floretNGrams returns spaCy's ordered subword sequence: the complete padded
// key followed by rune-sliced ngrams in ascending size/start order. Duplicate
// strings are intentionally retained because each occurrence contributes to
// the mean.
func (v *Vectors) floretNGrams(text string) []string {
	if text == "" {
		return nil
	}
	padded := []rune(v.bow + text + v.eow)
	ngrams := make([]string, 0)
	v.forEachFloretNGram(padded, func(ngram string) { ngrams = append(ngrams, ngram) })
	return ngrams
}

// LoadVectorsDir reads vectors + key2row from dir. Accepts the empty-bundle
// shape (vectors file present but matrix has zero rows) used by
// en_core_web_sm. Returns an empty *Vectors with cfg-supplied cols when the
// matrix is absent.
func LoadVectorsDir(dir string) (*Vectors, error) {
	vec := &Vectors{key2row: map[uint64]int{}, mode: vectorsModeDefault}

	vecBytes, err := readOptionalRegularFile(filepath.Join(dir, "vectors"), maxVectorsFileBytes)
	if err != nil {
		return nil, fmt.Errorf("LoadVectorsDir: read vectors: %w", err)
	}
	if vecBytes != nil {
		if err := vec.decodeVectors(vecBytes); err != nil {
			return nil, fmt.Errorf("LoadVectorsDir: decode vectors: %w", err)
		}
	}

	k2rBytes, err := readOptionalRegularFile(filepath.Join(dir, "key2row"), maxKey2RowFileBytes)
	if err != nil {
		return nil, fmt.Errorf("LoadVectorsDir: read key2row: %w", err)
	}
	if k2rBytes != nil && len(k2rBytes) > 0 {
		if err := vec.decodeKey2Row(k2rBytes); err != nil {
			return nil, fmt.Errorf("LoadVectorsDir: decode key2row: %w", err)
		}
	}

	cfgBytes, err := readOptionalRegularFile(filepath.Join(dir, "vectors.cfg"), maxVectorsConfigSize)
	if err != nil {
		return nil, fmt.Errorf("LoadVectorsDir: read vectors.cfg: %w", err)
	}
	if cfgBytes != nil {
		if err := vec.decodeConfig(cfgBytes); err != nil {
			return nil, fmt.Errorf("LoadVectorsDir: decode vectors.cfg: %w", err)
		}
	}
	if err := vec.validate(); err != nil {
		return nil, fmt.Errorf("LoadVectorsDir: %w", err)
	}

	return vec, nil
}

func readOptionalRegularFile(path string, maxBytes int64) ([]byte, error) {
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%s is not a regular file", path)
	}
	if info.Size() < 0 || info.Size() > maxBytes {
		return nil, fmt.Errorf("%s size %d exceeds limit %d", path, info.Size(), maxBytes)
	}
	return os.ReadFile(path)
}

func (v *Vectors) decodeConfig(b []byte) error {
	var cfg vectorsDiskConfig
	if err := json.Unmarshal(b, &cfg); err != nil {
		return err
	}
	if cfg.Mode == "" {
		cfg.Mode = vectorsModeDefault
	}
	v.mode = cfg.Mode
	v.minn = cfg.Minn
	v.maxn = cfg.Maxn
	v.hashCount = cfg.HashCount
	v.hashSeed = cfg.HashSeed
	v.bow = cfg.BOW
	v.eow = cfg.EOW
	v.attr = cfg.Attr
	return nil
}

func (v *Vectors) validate() error {
	switch v.Mode() {
	case vectorsModeDefault:
		for key, row := range v.key2row {
			if row < 0 || row >= v.Rows() {
				return fmt.Errorf("vectors: key %d references row %d outside [0, %d)", key, row, v.Rows())
			}
		}
		return nil
	case vectorsModeFloret:
		if v.Rows() == 0 || v.cols == 0 {
			return fmt.Errorf("vectors: floret mode requires a non-empty matrix")
		}
		if v.minn <= 0 || v.maxn < v.minn {
			return fmt.Errorf("vectors: invalid floret ngram bounds minn=%d maxn=%d", v.minn, v.maxn)
		}
		if v.maxn > maxFloretNGramSize {
			return fmt.Errorf("vectors: floret maxn %d exceeds supported limit %d", v.maxn, maxFloretNGramSize)
		}
		if v.hashCount < 1 || v.hashCount > 4 {
			return fmt.Errorf("vectors: floret hash_count must be in [1,4], got %d", v.hashCount)
		}
		if v.attr != orthAttr {
			return fmt.Errorf("vectors: unsupported floret attr %d (only ORTH=%d is supported)", v.attr, orthAttr)
		}
		if utf8.RuneCountInString(v.bow) > maxFloretBoundaryLen ||
			utf8.RuneCountInString(v.eow) > maxFloretBoundaryLen {
			return fmt.Errorf("vectors: floret boundary marker exceeds %d runes", maxFloretBoundaryLen)
		}
		if uint64(v.Rows()) > uint64(math.MaxUint32) {
			return fmt.Errorf("vectors: floret row count %d exceeds uint32 hashing range", v.Rows())
		}
		return nil
	default:
		return fmt.Errorf("vectors: unsupported mode %q", v.mode)
	}
}

// decodeVectors parses the numpy .npy file format used by spaCy to store
// word vectors. The .npy magic is \x93NUMPY followed by version bytes and
// a Python dict header describing shape and dtype.
// An empty shape (0,0) means no vectors; we accept this and return early.
func (v *Vectors) decodeVectors(b []byte) error {
	// Numpy magic: \x93NUMPY
	npyMagic := []byte{0x93, 'N', 'U', 'M', 'P', 'Y'}
	if len(b) < 10 || !bytes.HasPrefix(b, npyMagic) {
		return fmt.Errorf("vectors: not a numpy .npy file (magic mismatch)")
	}
	major := b[6]
	if major != 1 {
		return fmt.Errorf("vectors: unsupported numpy .npy version %d.x", major)
	}
	// header_len is a little-endian uint16 at offset 8.
	headerLen := int(binary.LittleEndian.Uint16(b[8:10]))
	headerEnd := 10 + headerLen
	if headerEnd > len(b) {
		return fmt.Errorf("vectors: header truncated")
	}
	header := strings.TrimSpace(string(b[10:headerEnd]))
	if strings.Count(header, "'descr'") != 1 || !strings.Contains(header, "'descr': '<f4'") {
		return fmt.Errorf("vectors: expected little-endian float32 dtype")
	}
	if strings.Count(header, "'fortran_order'") != 1 ||
		!strings.Contains(header, "'fortran_order': False") {
		return fmt.Errorf("vectors: Fortran-order arrays are not supported")
	}
	rows, cols, err := parseNpyHeader(header)
	if err != nil {
		return fmt.Errorf("vectors: parse header: %w", err)
	}
	if rows == 0 && cols == 0 {
		return nil // empty bundle — no vectors to load
	}
	if rows <= 0 || cols <= 0 {
		return fmt.Errorf("vectors: invalid matrix shape (%d,%d)", rows, cols)
	}
	maxInt := int(^uint(0) >> 1)
	if rows > maxInt/cols {
		return fmt.Errorf("vectors: matrix shape (%d,%d) overflows int", rows, cols)
	}
	elements := rows * cols
	if elements > maxInt/4 {
		return fmt.Errorf("vectors: matrix byte size overflows int")
	}
	dataBytes := b[headerEnd:]
	want := elements * 4 // float32 = 4 bytes
	if want > maxVectorsFileBytes {
		return fmt.Errorf("vectors: matrix data %d bytes exceeds limit %d", want, maxVectorsFileBytes)
	}
	if len(dataBytes) != want {
		return fmt.Errorf("vectors: data length: got %d bytes, want %d", len(dataBytes), want)
	}
	v.cols = cols
	v.data = make([]float32, elements)
	for i := range v.data {
		bits := binary.LittleEndian.Uint32(dataBytes[i*4:])
		v.data[i] = math.Float32frombits(bits)
	}
	return nil
}

// parseNpyHeader extracts rows and cols from a numpy header dict string such as:
// {'descr': '<f4', 'fortran_order': False, 'shape': (0, 0), }
func parseNpyHeader(header string) (rows, cols int, err error) {
	// Find 'shape': (...)
	shapeIdx := strings.Index(header, "'shape'")
	if shapeIdx == -1 {
		return 0, 0, fmt.Errorf("no 'shape' key in header: %q", header)
	}
	rest := header[shapeIdx+len("'shape'"):]
	parenOpen := strings.Index(rest, "(")
	parenClose := strings.Index(rest, ")")
	if parenOpen == -1 || parenClose == -1 || parenClose <= parenOpen {
		return 0, 0, fmt.Errorf("malformed shape in header: %q", header)
	}
	shapePart := strings.TrimSpace(rest[parenOpen+1 : parenClose])
	if shapePart == "" {
		return 0, 0, nil // scalar
	}
	dims := strings.Split(shapePart, ",")
	if len(dims) != 2 {
		return 0, 0, fmt.Errorf("vectors must be a 2-D matrix, got shape %q", shapePart)
	}
	r, e1 := strconv.Atoi(strings.TrimSpace(dims[0]))
	c, e2 := strconv.Atoi(strings.TrimSpace(dims[1]))
	if e1 != nil || e2 != nil {
		return 0, 0, fmt.Errorf("bad shape dims: %q", shapePart)
	}
	return r, c, nil
}

func (v *Vectors) decodeKey2Row(b []byte) error {
	r := bytes.NewReader(b)
	dec := msgpack.NewDecoder(r)
	entryCount, err := dec.DecodeMapLen()
	if err != nil {
		return err
	}
	if entryCount < 0 {
		return nil
	}
	if entryCount > maxKey2RowEntries {
		return fmt.Errorf("key2row entry count %d exceeds limit %d", entryCount, maxKey2RowEntries)
	}
	// Every map entry needs at least one byte each for its key and value.
	// Reject impossible small payloads before growing the destination map.
	if entryCount > r.Len()/2 {
		return fmt.Errorf("key2row entry count %d exceeds remaining payload capacity %d", entryCount, r.Len()/2)
	}
	if v.key2row == nil {
		v.key2row = make(map[uint64]int, min(entryCount, 4096))
	}
	for i := 0; i < entryCount; i++ {
		key, err := dec.DecodeUint64()
		if err != nil {
			return fmt.Errorf("key2row entry %d key: %w", i, err)
		}
		row, err := dec.DecodeInt64()
		if err != nil {
			return fmt.Errorf("key2row entry %d row: %w", i, err)
		}
		if row < int64(math.MinInt) || row > int64(math.MaxInt) {
			return fmt.Errorf("key2row entry %d row %d exceeds int range", i, row)
		}
		v.key2row[key] = int(row)
	}
	if r.Len() != 0 {
		return fmt.Errorf("key2row payload has %d trailing bytes", r.Len())
	}
	return nil
}
