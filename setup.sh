#!/usr/bin/env bash
# Set up the Python environment with uv (Python 3.12, locked dependencies, CUDA-enabled torch).
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi
uv sync --python 3.12 --locked --extra models --extra dev
uv run --extra models python - <<'PY'
import torch
print(f"torch {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
PY
echo "Environment ready. Next: ./reproduce.sh (see README.md)."
