"""Dump the StaticVectors W matrix from a populated bundle (md/lg) plus a
small set of golden lookups for use in nn/layers parity tests.

Reads the active model (GOSPACY_MODEL env var, default en_core_web_sm — which
has no StaticVectors and exits with a clear error). Writes the result to
testdata/golden/static_vectors{suffix}.json with:

  - "nO": projection output width (96 for md/lg)
  - "nM": vector-table column dim (300 for md/lg)
  - "W":  the StaticVectors layer's `W` param flattened row-major (length nO*nM)
  - "samples": [{ "key": str, "row": int|null, "out": [float32]*nO }, ...]

The sample words are deterministic language-specific tokens with high coverage
probability in md/lg's vector table. Each `out` uses an explicit scalar
float32 projection so regeneration is byte-stable across BLAS implementations;
the Go side compares it within the documented float32 tolerance.
"""

import json
import struct
import sys

import numpy as np
import spacy

from common import (
    GOLDEN,
    MODEL_NAME,
    MODEL_PATH,
    download_target,
    golden_suffix,
    model_language,
)


def find_static_vectors_node(model):
    for node in model.walk():
        if node.name == "static_vectors":
            return node
    return None


def f32(value: float) -> float:
    """Round one operation to IEEE-754 float32, independent of host BLAS."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def project_scalar_f32(vector, weights):
    """Compute vector @ weights.T with explicit float32 operation rounding."""
    output = []
    for weight_row in weights:
        assert len(vector) == len(weight_row)
        total = 0.0
        for value, weight in zip(vector, weight_row):
            total = f32(total + f32(float(value) * float(weight)))
        output.append(total)
    return np.asarray(output, dtype=np.float32)


def main():
    if MODEL_NAME.endswith("_sm"):
        print(f"{MODEL_NAME} has no StaticVectors arm; skip", file=sys.stderr)
        sys.exit(0)
    if not MODEL_PATH.exists():
        print(
            f"missing model: {MODEL_PATH}; run `make {download_target()}`",
            file=sys.stderr,
        )
        sys.exit(1)
    nlp = spacy.load(str(MODEL_PATH))
    sv = find_static_vectors_node(nlp.get_pipe("tok2vec").model)
    if sv is None:
        print(f"no static_vectors node in {MODEL_NAME}", file=sys.stderr)
        sys.exit(1)
    nO = sv.get_dim("nO")
    nM = sv.get_dim("nM")
    W = sv.get_param("W")  # (nO, nM)
    assert W.shape == (nO, nM), f"unexpected W shape {W.shape}"

    vocab = nlp.vocab
    vectors = vocab.vectors
    # The last item verifies default-mode OOV behavior. In floret mode it is
    # deliberately still non-zero: every non-empty string has a subword vector.
    if model_language() == "sv":
        sample_words = [
            "svenska", "och", "Stockholm", "företag", "springer", "Sverige",
            "miljard", "köpa", "språk", "över", "asdfghjklqwerty1234",
        ]
    else:
        sample_words = [
            "apple", "the", "Google", "company", "running", "United",
            "Kingdom", "billion", "buying", "looking", "asdfghjklqwerty1234",
        ]
    samples = []
    for w in sample_words:
        key = vocab.strings.add(w)
        keys = np.array([key], dtype=np.uint64)
        if vectors.mode == "floret":
            row = None
            V = vectors.get_batch(keys)
            vec = V[0].astype(np.float32)
        else:
            rows = vectors.find(keys=keys)
            row = int(rows[0])
            if row < 0:
                vec = None
            else:
                V = vectors.data[row : row + 1]  # (1, nM)
                vec = V[0].astype(np.float32)
        out = (
            np.zeros(nO, dtype=np.float32)
            if vec is None
            else project_scalar_f32(vec, W)
        )
        samples.append(
            {
                "key": w,
                "key_hash": int(key),
                "row": row,
                "vec": None if vec is None else vec.tolist(),
                "out": out.tolist(),
            }
        )

    payload = {
        "mode": vectors.mode,
        "nO": int(nO),
        "nM": int(nM),
        # W is written as a separate file (static_vectors_W{suffix}.bin) so
        # the JSON stays small. The bin file is raw little-endian float32
        # row-major (nO*nM*4 bytes).
        "W_file": f"static_vectors_W{golden_suffix()}.bin",
        "samples": samples,
    }

    GOLDEN.mkdir(parents=True, exist_ok=True)
    out_path = GOLDEN / f"static_vectors{golden_suffix()}.json"
    out_path.write_text(json.dumps(payload, indent=None))
    w_path = GOLDEN / payload["W_file"]
    W.astype("<f4").tofile(w_path)
    print(f"wrote {out_path}  (nO={nO}, nM={nM}, samples={len(samples)})")
    print(f"wrote {w_path}  ({W.nbytes} bytes)")


if __name__ == "__main__":
    main()
