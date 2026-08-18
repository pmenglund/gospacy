#!/usr/bin/env python3
"""Dump Swedish stop-word and LIKE_NUM reference values.

Output: testdata/golden/lex_attrs_sv.json. These language-level values are
shared by all three Swedish model sizes, so only one fixture is generated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from spacy.lang.sv import Swedish

REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / "testdata" / "golden"

WORDS = [
    "och",
    "inte",
    "Sverige",
    "noll",
    "elva",
    "tjugo",
    "miljon",
    "kvadriljon",
    "+12",
    "-3,14",
    "10/20",
    "hundrade",
    "språk",
]


def main() -> int:
    nlp = Swedish()
    output = {"words": []}
    for text in WORDS:
        lexeme = nlp.vocab[text]
        output["words"].append(
            {
                "text": text,
                "is_stop": bool(lexeme.is_stop),
                "like_num": bool(lexeme.like_num),
            }
        )

    GOLDEN.mkdir(parents=True, exist_ok=True)
    path = GOLDEN / "lex_attrs_sv.json"
    path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
