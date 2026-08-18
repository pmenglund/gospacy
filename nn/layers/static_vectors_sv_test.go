package layers

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/bioshock/gospacy/v3/doc"
	"github.com/bioshock/gospacy/v3/nn"
	"github.com/bioshock/gospacy/v3/nn/backend/gonum"
	"github.com/bioshock/gospacy/v3/vocab"
	"github.com/stretchr/testify/require"
)

func TestStaticVectorsSwedishFloretGoldenParity(t *testing.T) {
	for _, size := range []string{"md", "lg"} {
		t.Run(size, func(t *testing.T) {
			modelName := "sv_core_news_" + size
			root := filepath.Join("..", "..")
			modelDir := filepath.Join(root, "testdata", "models", modelName)
			goldenJSON := filepath.Join(root, "testdata", "golden", "static_vectors_sv_"+size+".json")
			goldenW := filepath.Join(root, "testdata", "golden", "static_vectors_W_sv_"+size+".bin")
			if _, err := os.Stat(filepath.Join(modelDir, "vocab", "vectors")); err != nil {
				t.Skipf("%s not downloaded: %v", modelName, err)
			}
			if _, err := os.Stat(goldenJSON); err != nil {
				t.Skipf("%s golden not present: %v", modelName, err)
			}

			type sample struct {
				Key string    `json:"key"`
				Vec []float32 `json:"vec"`
				Out []float32 `json:"out"`
			}
			var payload struct {
				Mode    string   `json:"mode"`
				NO      int      `json:"nO"`
				NM      int      `json:"nM"`
				Samples []sample `json:"samples"`
			}
			rawJSON, err := os.ReadFile(goldenJSON)
			require.NoError(t, err)
			require.NoError(t, json.Unmarshal(rawJSON, &payload))
			require.Equal(t, "floret", payload.Mode)

			rawW, err := os.ReadFile(goldenW)
			require.NoError(t, err)
			require.Len(t, rawW, payload.NO*payload.NM*4)
			W := make([]float32, payload.NO*payload.NM)
			for i := range W {
				W[i] = math.Float32frombits(binary.LittleEndian.Uint32(rawW[i*4:]))
			}

			vec, err := vocab.LoadVectorsDir(filepath.Join(modelDir, "vocab"))
			require.NoError(t, err)
			require.True(t, vec.IsFloret())
			for _, s := range payload.Samples {
				got, ok := vec.Vector(s.Key)
				require.True(t, ok)
				require.Len(t, got, payload.NM)
				for i, want := range s.Vec {
					require.InDeltaf(t, want, got[i], 2e-6, "%q vector column %d", s.Key, i)
				}
			}

			v := vocab.NewVocab()
			v.SetVectors(vec)
			d := doc.NewDoc(v, "")
			d.Tokens = make([]doc.Token, len(payload.Samples))
			for i, s := range payload.Samples {
				d.Tokens[i].Text = s.Key
			}
			model := StaticVectors(gonum.New(), payload.NO, payload.NM)
			model.Params["W"] = W
			model.Attrs["vocab_vectors"] = vec
			rawOut, err := model.Predict([]any{d})
			require.NoError(t, err)
			out, ok := rawOut.(nn.Ragged)
			require.True(t, ok)
			require.Equal(t, []int32{int32(len(payload.Samples))}, out.Lengths)
			for i, s := range payload.Samples {
				for j, want := range s.Out {
					require.InDeltaf(t, want, out.Data[i*payload.NO+j], 1e-5,
						"%q projected column %d", s.Key, j)
				}
			}
		})
	}
}
