#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
mkdir -p floma_v3/outputs/floma_v3_preflight
PYTHON="${PYTHON:-python}"
"$PYTHON" floma_v3/src/train_v3.py \
  --config floma_v3/configs/floma_v3.json \
  --device "${DEVICE:-cuda:0}" \
  --batch-size 256 \
  --grad-accum 4 \
  --epochs 1 \
  --limit-steps 1 \
  --max-train-images 0 \
  --max-val-images 64 \
  --no-resume \
  --output-dir floma_v3/outputs/floma_v3_preflight \
  --prior-chunk 32 \
  --scan auto