#!/bin/bash
# Doppio clic nel Finder, oppure: bash start.command
set -e
cd "$(dirname "$0")"
command -v llama-server >/dev/null || { echo "llama.cpp is missing: brew install llama.cpp"; exit 1; }
if [ ! -x .venv/bin/python ]; then
  echo "First start: setting up the environment..."
  python3 -m venv .venv
  .venv/bin/python -m pip install -q -r requirements.txt
fi
if [ ! -f data/eval.txt ]; then
  echo "Downloading the texts used to measure quality (WikiText-2, 5 MB)..."
  mkdir -p data
  curl -fsSL -o data/w.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
  unzip -p data/w.zip wikitext-2-raw/wiki.valid.raw > data/calibration.txt
  unzip -p data/w.zip wikitext-2-raw/wiki.test.raw > data/eval.txt
  rm data/w.zip
fi
(sleep 1; open "http://localhost:${1:-8765}" 2>/dev/null || true) &
exec .venv/bin/python server.py "$@"
