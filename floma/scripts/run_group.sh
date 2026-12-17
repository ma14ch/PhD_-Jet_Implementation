#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p floma/outputs/floma_group_m_200ep
PYTHON="${PYTHON:-python}"
"$PYTHON" floma/src/train.py \
  --config floma/configs/floma_group.json \
  --device cuda:0 \
  --scan auto "$@" 2>&1 | tee -a floma/outputs/floma_group_m_200ep/train.log