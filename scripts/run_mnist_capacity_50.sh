#!/usr/bin/env bash
# Run the three controlled float32 MNIST capacity experiments sequentially.
# Usage from the repository root: bash scripts/run_mnist_capacity_50.sh
set -euo pipefail

mkdir -p logs

for config in "$@"
do
  name="$(basename "$config" .json)"
  echo "[$(date --iso-8601=seconds)] starting $name (50 epochs)"
  python train.py --config "$config" 2>&1 | tee "logs/${name}.log"
  echo "[$(date --iso-8601=seconds)] completed $name"
done
