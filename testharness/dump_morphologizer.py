#!/usr/bin/env python3
"""Dump Swedish morphologizer output before later components can modify it.

Output: testdata/golden/morphologizer{_sv,_sv_md,_sv_lg}.json.
English bundles do not have this component and are skipped successfully.
"""

from __future__ import annotations

import json
import sys

from common import (
    GOLDEN,
    MODEL_NAME,
    golden_suffix,
    load_nlp,
    model_language,
    pipeline_cases_path,
)


def main() -> int:
    if model_language() != "sv":
        print(f"{MODEL_NAME} has no morphologizer; skip", file=sys.stderr)
        return 0

    nlp = load_nlp()
    morphologizer = nlp.get_pipe("morphologizer")
    with pipeline_cases_path().open(encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    output = {
        "model": MODEL_NAME,
        "labels": list(morphologizer.labels),
        "cases": {},
    }
    enabled = [
        name
        for name in ("tok2vec", "tagger", "morphologizer")
        if name in nlp.pipe_names
    ]
    with nlp.select_pipes(enable=enabled):
        for case in cases:
            doc = nlp(case["text"])
            output["cases"][case["id"]] = [
                {
                    "text": token.text,
                    "tag": token.tag_,
                    "pos": token.pos_,
                    "morph": str(token.morph),
                }
                for token in doc
            ]

    path = GOLDEN / f"morphologizer{golden_suffix()}.json"
    path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {path} ({len(cases)} cases, labels={len(morphologizer.labels)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
