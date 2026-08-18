package nn

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
)

func nnRepoRoot(t *testing.T) string {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..")
}

func TestFromBytesRejectsTinyOversizedCollectionHeaders(t *testing.T) {
	for _, field := range []string{"nodes", "attrs", "params"} {
		t.Run(field, func(t *testing.T) {
			payload := append([]byte{0x81, byte(0xa0 | len(field))}, field...)
			payload = append(payload, 0xdd, 0xff, 0xff, 0xff, 0xff)
			err := buildTinyChain().FromBytes(payload)
			require.ErrorContains(t, err, "collection length")
		})
	}
}

func TestNDArrayRejectsTinyOversizedHeaders(t *testing.T) {
	t.Run("extension body", func(t *testing.T) {
		payload := []byte{0xc9, 0x08, 0x00, 0x00, 0x01, 0x00}
		dec := msgpack.NewDecoder(bytes.NewReader(payload))
		var arr ndarray
		err := arr.DecodeMsgpack(dec)
		require.ErrorContains(t, err, "exceeds limit")
	})

	t.Run("shape", func(t *testing.T) {
		payload := append([]byte{0x81, 0xa5}, "shape"...)
		payload = append(payload, 0xdd, 0xff, 0xff, 0xff, 0xff)
		var arr ndarray
		err := msgpack.Unmarshal(payload, &arr)
		require.ErrorContains(t, err, "dimension count")
	})

	t.Run("data", func(t *testing.T) {
		payload := append([]byte{0x82, 0xa5}, "shape"...)
		payload = append(payload, 0x90, 0xa4)
		payload = append(payload, "data"...)
		payload = append(payload, 0xc6, 0xff, 0xff, 0xff, 0xff)
		var arr ndarray
		err := msgpack.Unmarshal(payload, &arr)
		require.ErrorContains(t, err, "exceeds limit")
	})
}

func TestNDArrayAcceptsStringEncodedData(t *testing.T) {
	data := make([]byte, 4)
	binary.LittleEndian.PutUint32(data, math.Float32bits(1.25))
	payload, err := msgpack.Marshal(map[string]any{
		"shape": []int{1},
		"type":  "<f4",
		"data":  string(data),
	})
	require.NoError(t, err)
	var arr ndarray
	require.NoError(t, msgpack.Unmarshal(payload, &arr))
	values, err := arr.asFloat32()
	require.NoError(t, err)
	require.Equal(t, []float32{1.25}, values)
}

// buildTinyChain returns the Go-side tree mirroring the Python chain in
// dump_thinc_model.py. The tree has 3 nodes in pre-order: root, linear, softmax.
// FromBytes will overwrite Names/Dims/Params from the payload.
func buildTinyChain() *Model {
	linear := &Model{
		Name:   "linear",
		Params: map[string][]float32{"W": nil, "b": nil},
		Dims:   map[string]int{},
	}
	softmax := &Model{
		Name:   "softmax",
		Params: map[string][]float32{"W": nil, "b": nil},
		Dims:   map[string]int{},
	}
	root := &Model{
		Name:   "linear>>softmax",
		Layers: []*Model{linear, softmax},
		Dims:   map[string]int{},
	}
	return root
}

func TestFromBytes_LoadsTinyChain(t *testing.T) {
	bytesPath := filepath.Join(nnRepoRoot(t), "testdata", "golden", "tiny_thinc_model.msgpack")
	bytesData, err := os.ReadFile(bytesPath)
	require.NoError(t, err, "run `testharness/.venv/bin/python testharness/dump_thinc_model.py` first")

	root := buildTinyChain()
	require.NoError(t, root.FromBytes(bytesData))

	// After loading, each leaf should have W and b populated to the right shape.
	linear := root.Layers[0]
	require.NotNil(t, linear.Params["W"])
	require.Len(t, linear.Params["W"], 4*3, "Linear W is (nO, nI) = (4, 3)")
	require.Len(t, linear.Params["b"], 4, "Linear b is (nO,) = (4,)")

	softmax := root.Layers[1]
	require.Len(t, softmax.Params["W"], 2*4, "Softmax W is (nO, nI) = (2, 4)")
	require.Len(t, softmax.Params["b"], 2, "Softmax b is (nO,) = (2,)")
}
