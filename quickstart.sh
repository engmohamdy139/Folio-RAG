#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ${1:-} == --install-ollama ]]; then
  if ! command -v ollama; then
    printf '%s\n' 'Running the official Ollama installer. It may ask for sudo.'
    script=$(mktemp)
    trap 'rm -f -- "$script"' EXIT
    curl -fL https://ollama.com/install.sh -o "$script"
    sh "$script"
    rm -f -- "$script"
    trap - EXIT
  fi
  shift
fi
if (( $# )); then printf '%s\n' 'Usage: bash quickstart.sh [--install-ollama]' >&2; exit 1; fi
if ! command -v ollama; then
  printf '%s\n' 'Ollama is not installed. Follow README step 3 or rerun with --install-ollama.' >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
if ! cmp -s requirements.txt .venv/rag-requirements.txt; then
  .venv/bin/python -m pip install -r requirements.txt
  cp -- requirements.txt .venv/rag-requirements.txt
fi
py=.venv/bin/python
if [[ ! -f .env ]]; then cp -- .env.example .env; fi
readarray -t cfg < <("$py" -m ragbook settings | "$py" -c 'import json,sys; d=json.load(sys.stdin); print(d["ollama_url"]); print(d["model"]); print(d["db"]); print(d["qdrant_url"])')
if [[ ${#cfg[@]} -ne 4 ]]; then printf 'Could not read settings. Check .env.\n' >&2; exit 1; fi
url=${cfg[0]} model=${cfg[1]} db=${cfg[2]}
if [[ -n ${cfg[3]} ]]; then printf 'Quickstart uses embedded Qdrant. Clear RAG_QDRANT_URL, or follow server steps in README.\n' >&2; exit 1; fi
# Force a locally managed Ollama instance to avoid using an inherited service destination.
export OLLAMA_HOST=${url#http://} OLLAMA_NO_CLOUD=1 CUDA_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
mkdir -p .data
if ! curl --noproxy '*' -fsS "$url/api/tags" -o .data/ollama-tags.json; then
  printf '%s\n' 'Starting temporary loopback Ollama. It will stop when Quickstart exits.'
  ollama serve >.data/ollama.log 2>&1 & ollama_pid=$!
  trap 'kill "$ollama_pid" 2>&1 || true; wait "$ollama_pid" || true' EXIT
  for _ in {1..24}; do
    sleep .25
    if curl --noproxy '*' -fsS "$url/api/tags" -o .data/ollama-tags.json; then break; fi
    if ! kill -0 "$ollama_pid"; then cat .data/ollama.log; exit 1; fi
  done
fi
if ! "$py" -c 'import json,sys; sys.exit(not any(v.get("name")==sys.argv[1] for v in json.load(open(".data/ollama-tags.json"))["models"]))' "$model"; then
  ollama pull "$model"
fi
"$py" -m ragbook fetch-models
paper=fixture/cmis-2023-paper15.pdf
if [[ ! -e "$db" ]]; then "$py" -m ragbook index "$paper"; fi
bash check.sh --expect "$paper"
"$py" -m ragbook ask 'Which operator measures each qubit on the computational basis?' | tee .data/first-answer.json
"$py" -c 'import json,re,sys; d=json.load(open(".data/first-answer.json")); ok=d["status"]=="answered" and re.search(r"pauli[-‐ ]z",d["answer"],re.I) and any(c["quote_page"]==5 for c in d["citations"]); sys.exit(0 if ok else "FAIL Sample answer: expected Pauli-Z on PDF page 5. Check the output above and try a stronger local Ollama model.")'
