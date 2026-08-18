"""Shared helpers for differential-test dump scripts."""

import json
import os
import sys
from pathlib import Path
from typing import Iterator

import spacy
from spacy.language import Language

REPO = Path(__file__).resolve().parent.parent
# GOSPACY_MODEL selects which bundle to load. The English small model remains
# the default so every pre-Swedish fixture keeps its historical filename.
MODEL_NAME = os.environ.get("GOSPACY_MODEL", "en_core_web_sm")
MODEL_PATH = Path(
    os.environ.get("GOSPACY_MODEL_PATH", REPO / "testdata" / "models" / MODEL_NAME)
)
GOLDEN = REPO / "testdata" / "golden"
CORPORA = REPO / "testdata" / "corpora"

MODEL_SUFFIXES = {
    "en_core_web_sm": "",
    "en_core_web_md": "_md",
    "en_core_web_lg": "_lg",
    "sv_core_news_sm": "_sv",
    "sv_core_news_md": "_sv_md",
    "sv_core_news_lg": "_sv_lg",
}


def golden_suffix() -> str:
    """Returns the filename suffix to use for goldens of the active model.

    English filenames are preserved. Swedish uses _sv, _sv_md, and _sv_lg.
    Reject unknown model names instead of silently colliding with a fixture.
    """
    try:
        return MODEL_SUFFIXES[MODEL_NAME]
    except KeyError as exc:
        supported = ", ".join(MODEL_SUFFIXES)
        raise ValueError(
            f"unsupported GOSPACY_MODEL={MODEL_NAME!r}; expected one of: {supported}"
        ) from exc


def model_language() -> str:
    """Return the spaCy language code represented by the active model."""
    golden_suffix()  # validate MODEL_NAME before deriving anything from it
    return MODEL_NAME.split("_", 1)[0]


def pipeline_cases_path() -> Path:
    """Return the fixed inference corpus for the active model's language."""
    suffix = "_sv" if model_language() == "sv" else ""
    return REPO / "testharness" / f"pipeline_cases{suffix}.json"


def download_target() -> str:
    """Return the make target that installs the active reference model."""
    return "download-assets-sv" if model_language() == "sv" else "download-assets"


def load_nlp() -> Language:
    if not MODEL_PATH.exists():
        print(
            f"missing model: {MODEL_PATH}; run `make {download_target()}`",
            file=sys.stderr,
        )
        sys.exit(1)
    return spacy.load(str(MODEL_PATH))


def iter_corpus_lines(path: Path) -> Iterator[str]:
    """Yield one sentence per line, stripping trailing newline. Skips blanks."""
    with path.open(encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if line:
                yield line


def write_json(path: Path, payload) -> None:
    GOLDEN.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=None), encoding="utf-8")
    print(f"wrote {path}")
