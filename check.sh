#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python=${RAG_PYTHON:-.venv/bin/python}
if [[ ! -x "$python" ]]; then
  printf '%s\n' 'FAIL Python environment: missing venv | Fix: run bash quickstart.sh or follow README step 1.' >&2
  exit 1
fi
exec "$python" -m ragbook check "$@"
