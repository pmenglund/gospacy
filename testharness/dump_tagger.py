"""Dump per-token POS tags (tag_ AND pos_) for the shared pipeline cases.

Output: testdata/golden/tagger{_suffix}.json — keyed by case id, each value is
a list of {text, tag, pos} dicts in token order.

Set GOSPACY_MODEL to any supported English or Swedish sm/md/lg bundle. English
filenames are preserved; Swedish uses _sv, _sv_md, and _sv_lg.
"""

from __future__ import annotations

import json
import pathlib
import sys

import spacy

from common import MODEL_PATH, download_target, golden_suffix, pipeline_cases_path

REPO = pathlib.Path(__file__).resolve().parents[1]
CASES = pipeline_cases_path()
OUT = REPO / "testdata" / "golden" / f"tagger{golden_suffix()}.json"


def main() -> int:
    if not MODEL_PATH.exists():
        print(
            f"model not present at {MODEL_PATH}; run make {download_target()}",
            file=sys.stderr,
        )
        return 1
    nlp = spacy.load(str(MODEL_PATH))
    with CASES.open("r", encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    out: dict[str, list[dict]] = {}
    for c in cases:
        doc = nlp(c["text"])
        out[c["id"]] = [
            {"text": t.text, "tag": t.tag_, "pos": t.pos_} for t in doc
        ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {OUT.relative_to(REPO)} ({len(out)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
