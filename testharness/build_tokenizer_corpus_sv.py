#!/usr/bin/env python3
"""Build a deterministic Swedish tokenizer corpus from pinned UD Talbanken r2.15.

download_assets_sv.sh resolves the release to commit
a409eb7dda6817b4a566bc947709850fcef3381c before this script reads it.

Output: testdata/corpora/sv-tokenizer-10k.txt. Talbanken contains fewer than
10,000 sentences; the suffix records the shared upper bound used by tokenizer
differentials rather than promising an exact sentence count.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
UD = REPO / "testdata" / "corpora" / "ud-swedish-talbanken"
OUT = REPO / "testdata" / "corpora" / "sv-tokenizer-10k.txt"
TARGET = 10_000


def iter_sentences(conllu_path: Path):
    with conllu_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("# text = "):
                yield line[len("# text = ") :].rstrip("\n")


def main() -> int:
    if not UD.exists():
        print(f"missing {UD}; run `make download-assets-sv` first", file=sys.stderr)
        return 1

    sentences: list[str] = []
    for split in (
        "sv_talbanken-ud-train.conllu",
        "sv_talbanken-ud-dev.conllu",
        "sv_talbanken-ud-test.conllu",
    ):
        path = UD / split
        if not path.exists():
            print(f"missing split: {path}", file=sys.stderr)
            return 1
        for sentence in iter_sentences(path):
            if sentence:
                sentences.append(sentence)
            if len(sentences) >= TARGET:
                break
        if len(sentences) >= TARGET:
            break

    OUT.write_text("\n".join(sentences[:TARGET]) + "\n", encoding="utf-8")
    print(f"wrote {min(len(sentences), TARGET)} sentences to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
