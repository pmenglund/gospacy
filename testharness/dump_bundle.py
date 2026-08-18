#!/usr/bin/env python3
"""Dump structural metadata for the active supported model.

Output: testdata/golden/bundle_meta{suffix}.json
Schema: {"lang": str, "pipeline": [str], "components": {name: {"architecture": str|null}}}
"""

import json
import sys
from spacy.util import load_config

from common import GOLDEN, MODEL_PATH, download_target, golden_suffix


def main() -> int:
    if not MODEL_PATH.exists():
        print(
            f"missing model: {MODEL_PATH}; run `make {download_target()}`",
            file=sys.stderr,
        )
        return 1
    cfg = load_config(MODEL_PATH / "config.cfg")
    pipeline = list(cfg["nlp"]["pipeline"])
    components = {}
    for name in cfg.get("components", {}):
        comp = cfg["components"][name]
        arch = None
        if isinstance(comp.get("model"), dict):
            arch = comp["model"].get("@architectures")
        components[name] = {"architecture": arch}
    out = {
        "lang": cfg["nlp"]["lang"],
        "pipeline": pipeline,
        "components": components,
    }
    GOLDEN.mkdir(parents=True, exist_ok=True)
    path = GOLDEN / f"bundle_meta{golden_suffix()}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
