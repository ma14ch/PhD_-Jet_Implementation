#!/usr/bin/env bash
ROOT="$HOME/jet_run"
OUT="$ROOT/outputs/jet_mambavision_52m_original_200ep"
CKPT="$ROOT/checkpoints/jet_mambavision_52m_original_200ep"

echo "=== time ==="; date '+%F %T %Z'
echo "=== screen ==="; screen -ls 2>/dev/null | grep jet200 || echo "jet200 NOT RUNNING"
echo "=== gpu ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw \
  --format=csv,noheader 2>/dev/null
echo "=== process ==="; pgrep -af "train.py.*200ep" | head -3 || echo "no train.py process"
echo "=== train.log (last 12) ==="; tail -n 12 "$OUT/train.log" 2>/dev/null || echo "no train.log"
echo "=== metrics.csv (last 4) ==="; tail -n 4 "$OUT/metrics.csv" 2>/dev/null || echo "no metrics.csv"
echo "=== checkpoints ==="; ls -1t "$CKPT" 2>/dev/null | head -6 || echo "no checkpoints"
echo "=== results.json ==="; ls -l "$OUT/results.json" 2>/dev/null || echo "not finished"
echo "=== stdout tail ==="; tail -n 5 "$ROOT/logs/stdout_200ep.log" 2>/dev/null