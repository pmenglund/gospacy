package nn

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"

	"github.com/vmihailenco/msgpack/v5"
	"github.com/vmihailenco/msgpack/v5/msgpcode"
)

const (
	maxThincPayloadBytes       = 128 << 20
	maxMsgpackCollectionLength = 1 << 16
	maxMsgpackValues           = 1 << 20
	maxMsgpackDepth            = 128
	maxNDArrayDimensions       = 16
	maxNDArrayFields           = 16
	maxNDArrayDtypeBytes       = 64
	decoderReadChunkBytes      = 64 << 10
)

// thincPayload mirrors the top-level dict produced by thinc Model.to_bytes().
type thincPayload struct {
	Nodes  []thincNode                     `msgpack:"nodes"`
	Attrs  []map[string]msgpack.RawMessage `msgpack:"attrs"`
	Params []map[string]ndarray            `msgpack:"params"`
	Shims  []msgpack.RawMessage            `msgpack:"shims"`
}

type thincNode struct {
	Index int                           `msgpack:"index"`
	Name  string                        `msgpack:"name"`
	Dims  map[string]int                `msgpack:"dims"`
	Refs  map[string]msgpack.RawMessage `msgpack:"refs"`
}

// ndarray is the Go decoding of srsly's msgpack-numpy ext payload.
// The msgpack-numpy convention encodes numpy ndarrays as ext type with body
// being a sub-msgpack dict containing nd/type/kind/shape/data.
type ndarray struct {
	Shape []int
	Dtype string // e.g., "<f4" for little-endian float32, or "float32"
	Data  []byte
}

func (n *ndarray) DecodeMsgpack(dec *msgpack.Decoder) error {
	code, err := dec.PeekCode()
	if err != nil {
		return err
	}
	if msgpcode.IsExt(code) {
		_, extLen, err := dec.DecodeExtHeader()
		if err != nil {
			return fmt.Errorf("ndarray.DecodeMsgpack: decode numpy ext header: %w", err)
		}
		body, err := readDecoderPayload(dec, extLen, maxThincPayloadBytes)
		if err != nil {
			return fmt.Errorf("ndarray.DecodeMsgpack: read numpy ext body: %w", err)
		}
		return n.decodeFromMap(body)
	}
	return n.decodeMap(dec)
}

func (n *ndarray) decodeFromMap(body []byte) error {
	if err := preflightMsgpack(body); err != nil {
		return fmt.Errorf("preflight numpy body: %w", err)
	}
	r := bytes.NewReader(body)
	dec := msgpack.NewDecoder(r)
	if err := n.decodeMap(dec); err != nil {
		return fmt.Errorf("unmarshal numpy body: %w", err)
	}
	if r.Len() != 0 {
		return fmt.Errorf("unmarshal numpy body: %d trailing bytes", r.Len())
	}
	return nil
}

func (n *ndarray) decodeMap(dec *msgpack.Decoder) error {
	fieldCount, err := dec.DecodeMapLen()
	if err != nil {
		return err
	}
	if fieldCount < 0 || fieldCount > maxNDArrayFields {
		return fmt.Errorf("numpy payload field count %d exceeds limit %d", fieldCount, maxNDArrayFields)
	}

	var typeName, dtypeName, kind string
	seenShape := false
	seenData := false
	seen := make(map[string]struct{}, fieldCount)
	for i := 0; i < fieldCount; i++ {
		key, err := decodeBoundedString(dec, maxNDArrayDtypeBytes)
		if err != nil {
			return fmt.Errorf("numpy field %d name: %w", i, err)
		}
		if _, ok := seen[key]; ok {
			return fmt.Errorf("numpy payload has duplicate field %q", key)
		}
		seen[key] = struct{}{}
		switch key {
		case "shape":
			shapeLen, err := dec.DecodeArrayLen()
			if err != nil {
				return fmt.Errorf("decode shape: %w", err)
			}
			if shapeLen < 0 || shapeLen > maxNDArrayDimensions {
				return fmt.Errorf("decode shape: dimension count %d exceeds limit %d", shapeLen, maxNDArrayDimensions)
			}
			n.Shape = make([]int, shapeLen)
			for j := range n.Shape {
				dim, err := dec.DecodeInt64()
				if err != nil || dim < 0 || uint64(dim) > uint64(math.MaxInt) {
					return fmt.Errorf("decode shape: invalid dimension %d", j)
				}
				n.Shape[j] = int(dim)
			}
			seenShape = true
		case "data":
			dataLen, err := dec.DecodeBytesLen()
			if err != nil {
				return fmt.Errorf("decode data length: %w", err)
			}
			n.Data, err = readDecoderPayload(dec, dataLen, maxThincPayloadBytes)
			if err != nil {
				return fmt.Errorf("decode data: %w", err)
			}
			seenData = true
		case "type":
			typeName, err = decodeBoundedString(dec, maxNDArrayDtypeBytes)
			if err != nil {
				return fmt.Errorf("decode type: %w", err)
			}
		case "dtype":
			dtypeName, err = decodeBoundedString(dec, maxNDArrayDtypeBytes)
			if err != nil {
				return fmt.Errorf("decode dtype: %w", err)
			}
		case "kind":
			kind, err = decodeBoundedString(dec, maxNDArrayDtypeBytes)
			if err != nil {
				return fmt.Errorf("decode kind: %w", err)
			}
		case "nd":
			if err := dec.Skip(); err != nil {
				return fmt.Errorf("decode nd: %w", err)
			}
		default:
			return fmt.Errorf("numpy payload has unexpected field %q", key)
		}
	}
	if !seenShape {
		return fmt.Errorf("numpy payload missing 'shape'")
	}
	if !seenData {
		return fmt.Errorf("numpy payload missing 'data'")
	}
	n.Dtype = typeName
	if n.Dtype == "" {
		n.Dtype = dtypeName
	}
	if n.Dtype == "" {
		n.Dtype = kind
	}
	return nil
}

// asFloat32 decodes an ndarray into a []float32 slice (little-endian).
// Accepts dtype strings like "float32", "<f4", "f4".
func (n *ndarray) asFloat32() ([]float32, error) {
	if !isFloat32Dtype(n.Dtype) {
		return nil, fmt.Errorf("expected float32 ndarray, got dtype %q", n.Dtype)
	}
	if len(n.Data)%4 != 0 {
		return nil, fmt.Errorf("float32 data length %d not divisible by 4", len(n.Data))
	}
	elements := 1
	for i, dim := range n.Shape {
		if dim < 0 || (dim != 0 && elements > math.MaxInt/dim) {
			return nil, fmt.Errorf("invalid ndarray shape dimension %d: %d", i, dim)
		}
		elements *= dim
	}
	if elements != len(n.Data)/4 {
		return nil, fmt.Errorf("ndarray shape has %d elements but data has %d", elements, len(n.Data)/4)
	}
	out := make([]float32, len(n.Data)/4)
	for i := range out {
		bits := binary.LittleEndian.Uint32(n.Data[i*4:])
		out[i] = math.Float32frombits(bits)
	}
	return out, nil
}

func isFloat32Dtype(d string) bool {
	switch d {
	case "float32", "<f4", "f4", "=f4":
		return true
	}
	return false
}

// FromBytes deserialises a thinc model byte payload into m and its children.
// The caller must have pre-built a Model tree whose Walk() order matches what
// was serialised. Names and dims are overwritten from the payload.
func (m *Model) FromBytes(data []byte) error {
	if err := preflightMsgpack(data); err != nil {
		return fmt.Errorf("FromBytes: preflight thinc payload: %w", err)
	}
	var p thincPayload
	if err := msgpack.Unmarshal(data, &p); err != nil {
		return fmt.Errorf("FromBytes: decode thinc payload: %w", err)
	}
	walked := m.Walk()
	if len(walked) != len(p.Nodes) {
		return fmt.Errorf("FromBytes: walk-order mismatch: tree has %d nodes, payload has %d",
			len(walked), len(p.Nodes))
	}
	for i, node := range walked {
		info := p.Nodes[i]
		if info.Name != "" {
			node.Name = info.Name
		}
		if node.Dims == nil && len(info.Dims) > 0 {
			node.Dims = map[string]int{}
		}
		for k, v := range info.Dims {
			node.Dims[k] = v
		}
		if i < len(p.Params) {
			pmap := p.Params[i]
			if len(pmap) > 0 && node.Params == nil {
				node.Params = map[string][]float32{}
			}
			for name, arr := range pmap {
				vals, err := arr.asFloat32()
				if err != nil {
					return fmt.Errorf("FromBytes: param %q on node %q (%d): %w", name, node.Name, i, err)
				}
				node.Params[name] = vals
			}
		}
	}
	return nil
}

func readDecoderPayload(dec *msgpack.Decoder, length, limit int) ([]byte, error) {
	if length < 0 {
		return nil, fmt.Errorf("negative payload length %d", length)
	}
	if length > limit {
		return nil, fmt.Errorf("payload length %d exceeds limit %d", length, limit)
	}
	if length == 0 {
		return []byte{}, nil
	}
	capacity := min(length, decoderReadChunkBytes)
	out := make([]byte, 0, capacity)
	chunk := make([]byte, capacity)
	for len(out) < length {
		want := min(len(chunk), length-len(out))
		n, err := io.ReadFull(dec.Buffered(), chunk[:want])
		out = append(out, chunk[:n]...)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

func decodeBoundedString(dec *msgpack.Decoder, limit int) (string, error) {
	length, err := dec.DecodeBytesLen()
	if err != nil {
		return "", err
	}
	data, err := readDecoderPayload(dec, length, limit)
	if err != nil {
		return "", err
	}
	return string(data), nil
}

// preflightMsgpack validates all declared lengths and nesting before the
// reflection decoder can allocate slices, maps, raw messages, or extension
// bodies. It deliberately treats extension bodies as opaque; ndarray's custom
// decoder preflights the nested msgpack-numpy body separately.
func preflightMsgpack(data []byte) error {
	if len(data) > maxThincPayloadBytes {
		return fmt.Errorf("payload length %d exceeds limit %d", len(data), maxThincPayloadBytes)
	}
	p := msgpackPreflight{data: data}
	if err := p.value(0); err != nil {
		return err
	}
	if p.offset != len(data) {
		return fmt.Errorf("%d trailing bytes", len(data)-p.offset)
	}
	return nil
}

type msgpackPreflight struct {
	data   []byte
	offset int
	values int
}

func (p *msgpackPreflight) value(depth int) error { //nolint:gocyclo
	if depth > maxMsgpackDepth {
		return fmt.Errorf("nesting depth exceeds limit %d", maxMsgpackDepth)
	}
	p.values++
	if p.values > maxMsgpackValues {
		return fmt.Errorf("value count exceeds limit %d", maxMsgpackValues)
	}
	code, err := p.byte()
	if err != nil {
		return err
	}
	if msgpcode.IsFixedNum(code) || code == msgpcode.Nil || code == msgpcode.False || code == msgpcode.True {
		return nil
	}
	if msgpcode.IsFixedString(code) {
		return p.skip(uint64(code & msgpcode.FixedStrMask))
	}
	if msgpcode.IsFixedArray(code) {
		return p.collection(uint64(code&msgpcode.FixedArrayMask), 1, depth)
	}
	if msgpcode.IsFixedMap(code) {
		return p.collection(uint64(code&msgpcode.FixedMapMask), 2, depth)
	}
	switch code {
	case msgpcode.Uint8, msgpcode.Int8:
		return p.skip(1)
	case msgpcode.Uint16, msgpcode.Int16:
		return p.skip(2)
	case msgpcode.Uint32, msgpcode.Int32, msgpcode.Float:
		return p.skip(4)
	case msgpcode.Uint64, msgpcode.Int64, msgpcode.Double:
		return p.skip(8)
	case msgpcode.Str8, msgpcode.Bin8:
		return p.lengthThenSkip(1, false)
	case msgpcode.Str16, msgpcode.Bin16:
		return p.lengthThenSkip(2, false)
	case msgpcode.Str32, msgpcode.Bin32:
		return p.lengthThenSkip(4, false)
	case msgpcode.Array16:
		return p.lengthThenCollection(2, 1, depth)
	case msgpcode.Array32:
		return p.lengthThenCollection(4, 1, depth)
	case msgpcode.Map16:
		return p.lengthThenCollection(2, 2, depth)
	case msgpcode.Map32:
		return p.lengthThenCollection(4, 2, depth)
	case msgpcode.FixExt1:
		return p.skip(2)
	case msgpcode.FixExt2:
		return p.skip(3)
	case msgpcode.FixExt4:
		return p.skip(5)
	case msgpcode.FixExt8:
		return p.skip(9)
	case msgpcode.FixExt16:
		return p.skip(17)
	case msgpcode.Ext8:
		return p.lengthThenSkip(1, true)
	case msgpcode.Ext16:
		return p.lengthThenSkip(2, true)
	case msgpcode.Ext32:
		return p.lengthThenSkip(4, true)
	default:
		return fmt.Errorf("invalid msgpack code 0x%x at offset %d", code, p.offset-1)
	}
}

func (p *msgpackPreflight) collection(count uint64, multiplier int, depth int) error {
	if count > maxMsgpackCollectionLength {
		return fmt.Errorf("collection length %d exceeds limit %d", count, maxMsgpackCollectionLength)
	}
	items := count * uint64(multiplier)
	if items > uint64(len(p.data)-p.offset) {
		return fmt.Errorf("collection declares %d values with only %d bytes remaining", items, len(p.data)-p.offset)
	}
	for i := uint64(0); i < items; i++ {
		if err := p.value(depth + 1); err != nil {
			return err
		}
	}
	return nil
}

func (p *msgpackPreflight) lengthThenCollection(width, multiplier, depth int) error {
	length, err := p.uint(width)
	if err != nil {
		return err
	}
	return p.collection(length, multiplier, depth)
}

func (p *msgpackPreflight) lengthThenSkip(width int, extension bool) error {
	length, err := p.uint(width)
	if err != nil {
		return err
	}
	if extension {
		length++ // extension type byte
	}
	return p.skip(length)
}

func (p *msgpackPreflight) byte() (byte, error) {
	if p.offset >= len(p.data) {
		return 0, io.ErrUnexpectedEOF
	}
	b := p.data[p.offset]
	p.offset++
	return b, nil
}

func (p *msgpackPreflight) uint(width int) (uint64, error) {
	if width < 0 || width > len(p.data)-p.offset {
		return 0, io.ErrUnexpectedEOF
	}
	var value uint64
	for _, b := range p.data[p.offset : p.offset+width] {
		value = value<<8 | uint64(b)
	}
	p.offset += width
	return value, nil
}

func (p *msgpackPreflight) skip(length uint64) error {
	if length > maxThincPayloadBytes {
		return fmt.Errorf("scalar payload length %d exceeds limit %d", length, maxThincPayloadBytes)
	}
	if length > uint64(len(p.data)-p.offset) {
		return io.ErrUnexpectedEOF
	}
	p.offset += int(length)
	return nil
}
