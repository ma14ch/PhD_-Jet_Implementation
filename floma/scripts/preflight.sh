#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-python}"

echo "== host =="
hostname
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true

echo "== interpreter =="
"$PYTHON" - <<'PY'
import sys, torch
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

echo "== mamba_ssm =="
"$PYTHON" -c "import importlib.util; print(importlib.util.find_spec('mamba_ssm'))" || true

echo "== one-step preflight (floma_final.json) =="
"$PYTHON" floma/src/train.py \
  --config floma/configs/floma_final.json \
  --device cuda:0 \
  --epochs 1 \
  --limit-steps 1 \
  --max-train-images 0 \
  --max-val-images 64 \
  --no-resume \
  --output-dir floma/outputs/floma_preflight \
  --scan auto