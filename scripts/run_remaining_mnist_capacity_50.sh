#!/usr/bin/env bash
# Resume after A: run B and C only, with memory-safe microbatches.
set -euo pipefail

bash scripts/run_mnist_capacity_50.sh \
  configs/mnist_capacity_b_16x2_200.json \
  configs/mnist_capacity_32x2_200.json
