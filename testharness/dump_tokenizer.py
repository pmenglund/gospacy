#!/usr/bin/env python3
"""Dump tokenizer output for a fixed set of test strings.

Output: testdata/golden/tokenizer_cases{suffix}.json
Schema: {"cases": [{"text": str,
                    "tokens": [{"orth": str, "idx": int, "ws": bool}]}]}
"""

import json
import sys
from pathlib import Path

from spacy.lang.en import English
from spacy.lang.sv import Swedish

from common import golden_suffix, model_language

REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / "testdata" / "golden"

CASES = [
    "",
    "hello",
    "hello world",
    "Hello, world!",
    "Don't go.",
    "He said \"yes\".",
    "U.S.A. is large.",
    "I went to the U.S.",
    "Visit https://example.com today.",
    "(hello)",
    "1+1=2",
    "$50",
    "50%",
    "What?!",
    "well-known issue",
    "co-author",
    "1999-2024",
    "Mr. Smith arrived.",
    "I.B.M. and A.I.",
    "It's a test, isn't it?",
    "Email: me@example.com.",
    "—",
    "...",
    "    leading spaces",
    "trailing spaces    ",
    "multiple   spaces",
    "\tTabbed\t",
    "ünïcødé tëst",
    "1. First\n2. Second",
    "no-pre—em—dash-fix",
]

CASES_SV = [
    "",
    "Svenska är ett nordiskt språk.",
    "Jag träffade bl.a. Åsa i går.",
    "Fattaru vad jag menar?",
    "Han springer i 12 m/s.",
    "Mötet börjar kl. 08.30.",
    "Besök https://www.sprakbanken.gu.se/ i dag.",
    "E-post: namn@example.se.",
    "(hej!) – sa hon.",
    "1+1=2",
    "50 %",
    "Vad?!",
    "väl-känd fråga",
    "1999–2024",
    "å ä ö Å Ä Ö",
    "    inledande blanksteg",
    "avslutande blanksteg    ",
    "flera   blanksteg",
    "\tTabb\t",
    "Första raden\nAndra raden",
]


def main() -> int:
    language = model_language()
    nlp = Swedish() if language == "sv" else English()
    cases = CASES_SV if language == "sv" else CASES
    out = {"cases": []}
    for text in cases:
        doc = nlp.tokenizer(text)
        out["cases"].append({
            "text": text,
            "tokens": [
                {"orth": t.text, "idx": t.idx, "ws": bool(t.whitespace_)}
                for t in doc
            ],
        })
    GOLDEN.mkdir(parents=True, exist_ok=True)
    path = GOLDEN / f"tokenizer_cases{golden_suffix()}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
