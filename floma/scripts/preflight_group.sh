#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-python}"
"$PYTHON" floma/src/train.py \
  --config floma/configs/floma_group.json \
  --device cuda:0 \
  --batch-size 256 \
  --grad-accum 4 \
  --epochs 1 \
  --limit-steps 1 \
  --max-train-images 0 \
  --max-val-images 64 \
  --no-resume \
  --output-dir floma/outputs/floma_group_preflight \
  --prior-chunk 32 \
  --scan auto