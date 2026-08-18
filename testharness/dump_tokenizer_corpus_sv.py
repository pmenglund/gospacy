#!/usr/bin/env python3
"""Dump Swedish tokenizer goldens without loading a trainable model bundle."""

from __future__ import annotations

import sys

import spacy
from spacy.lang.sv import Swedish

from common import CORPORA, GOLDEN, iter_corpus_lines, write_json

CORPUS_NAME = "sv-tokenizer-10k"


def main() -> int:
    corpus = CORPORA / f"{CORPUS_NAME}.txt"
    if not corpus.exists():
        print(f"missing corpus: {corpus}", file=sys.stderr)
        return 1

    nlp = Swedish()
    output = {
        "corpus": CORPUS_NAME,
        "spacy_version": spacy.__version__,
        "model": "spacy.lang.sv.Swedish",
        "sentences": [],
    }
    for text in iter_corpus_lines(corpus):
        doc = nlp.tokenizer(text)
        output["sentences"].append(
            {
                "text": text,
                "tokens": [
                    {"orth": token.text, "idx": token.idx, "ws": bool(token.whitespace_)}
                    for token in doc
                ],
            }
        )

    write_json(GOLDEN / f"tokens-{CORPUS_NAME}.json", output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
