#!/usr/bin/env bash
ROOT="$HOME/jet_run/jet_mamba_imagenet"
OUT="$ROOT/outputs/stage2_mambavision"
CKPT="$ROOT/checkpoints/stage2_mambavision"

echo "=== time ==="; date '+%F %T %Z'
echo "=== screen ==="; screen -ls 2>/dev/null | grep jetmamba2 || echo "jetmamba2 NOT RUNNING"
echo "=== gpu ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader
echo "=== train.log ==="; tail -n 4 "$OUT/train.log" 2>/dev/null || echo "no train.log"
echo "=== checkpoints ==="; ls -1t "$CKPT" 2>/dev/null | head -4
echo "=== results ==="; ls -l "$OUT/results.json" 2>/dev/null || echo "not finished"