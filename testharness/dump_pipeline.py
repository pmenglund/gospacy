#!/usr/bin/env python3
"""Dump complete per-token inference annotations for the active model.

The filenames are stable across the supported model matrix:

  en sm -> pipeline.json       sv sm -> pipeline_sv.json
  en md -> pipeline_md.json    sv md -> pipeline_sv_md.json
  en lg -> pipeline_lg.json    sv lg -> pipeline_sv_lg.json

Each token includes every field covered by the end-to-end parity contract.
Offsets use Python Unicode-codepoint indexing, matching gospacy's rune offsets.
"""

from __future__ import annotations

import json
import sys

import spacy

from common import (
    GOLDEN,
    MODEL_NAME,
    golden_suffix,
    load_nlp,
    model_language,
    pipeline_cases_path,
)


def main() -> int:
    nlp = load_nlp()
    cases_path = pipeline_cases_path()
    with cases_path.open(encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    output = {
        "spacy_version": spacy.__version__,
        "model": MODEL_NAME,
        "language": model_language(),
        "pipeline": list(nlp.pipe_names),
        "disabled": list(nlp.disabled),
        "cases": [],
    }
    for case in cases:
        doc = nlp(case["text"])
        output["cases"].append(
            {
                "id": case["id"],
                "text": case["text"],
                "noun_chunks": [
                    {
                        "start": chunk.start,
                        "end": chunk.end,
                        "text": chunk.text,
                    }
                    for chunk in doc.noun_chunks
                ],
                "tokens": [
                    {
                        "text": token.text,
                        "idx": token.idx,
                        "end": token.idx + len(token.text),
                        "whitespace": token.whitespace_,
                        "tag": token.tag_,
                        "pos": token.pos_,
                        "morph": str(token.morph),
                        "lemma": token.lemma_,
                        "head": token.head.i,
                        "dep": token.dep_,
                        "sent_start": token.is_sent_start,
                        "ent_iob": token.ent_iob_,
                        "ent_type": token.ent_type_,
                    }
                    for token in doc
                ],
            }
        )

    GOLDEN.mkdir(parents=True, exist_ok=True)
    path = GOLDEN / f"pipeline{golden_suffix()}.json"
    path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {path} ({len(cases)} cases, model={MODEL_NAME})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
