#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <bundle-dir> [model-name]"
  exit 1
fi

BUNDLE_DIR="$1"
MODEL_NAME="${2:-prompt-optimiser}"

if [ ! -f "$BUNDLE_DIR/Modelfile" ]; then
  echo "Error: Modelfile not found in $BUNDLE_DIR" >&2
  exit 1
fi

if [ -f "$BUNDLE_DIR/SHA256SUMS" ]; then
  echo "Verifying SHA256SUMS..."
  (cd "$BUNDLE_DIR" && sha256sum -c SHA256SUMS)
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "Error: ollama is not installed. Get it at https://ollama.com/download" >&2
  exit 1
fi

(cd "$BUNDLE_DIR" && ollama create "$MODEL_NAME" -f Modelfile)

echo "Running Qwen3 non-thinking smoke check..."
PAYLOAD='{"history":[{"role":"user","text":"Please standardize naming across the whole tree."}],"attachments":[],"message":"unchanged except under `src/ui`"}'
ollama run "$MODEL_NAME" --think=false "$PAYLOAD"

echo ""
echo "Ready! Launch the local workbench with:"
echo "  python3 training_lab/web_ui.py --backend ollama --model $MODEL_NAME"
