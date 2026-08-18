#!/usr/bin/env bash
# Creates the Python reference venv used by the differential test harness.
# Idempotent: rerun safely after `make clean`.

set -euo pipefail

HERE="$(CDPATH= cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"
PYTHON_BIN="${PYTHON:-}"
PIP_VERSION="26.2.1"

if [ -z "$PYTHON_BIN" ]; then
  for candidate in python3.13 python3.12 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON_BIN="$candidate"
      break
    fi
  done
fi

if [ -z "$PYTHON_BIN" ] || ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(not ((3, 12) <= sys.version_info[:2] < (3, 14)))'; then
  echo "The pinned spaCy reference environment requires Python 3.12–3.13." >&2
  echo "Set PYTHON=/path/to/a/supported/python and rerun make bootstrap-ref." >&2
  exit 1
fi

if [ -d "$VENV" ] && ! "$VENV/bin/python" -c 'import sys; raise SystemExit(not ((3, 12) <= sys.version_info[:2] < (3, 14)))'; then
  echo "recreating incompatible reference venv: $VENV"
  rm -rf "$VENV"
fi

if [ ! -d "$VENV" ]; then
  "$PYTHON_BIN" -m venv "$VENV"
fi

"$VENV/bin/pip" install --upgrade "pip==$PIP_VERSION"
"$VENV/bin/pip" install --constraint "$HERE/requirements-ref.lock.txt" \
  --requirement "$HERE/requirements-ref.txt"

echo "ref env ready: $VENV"
echo "spaCy version:"
"$VENV/bin/python" -c "import spacy; print(spacy.__version__)"
