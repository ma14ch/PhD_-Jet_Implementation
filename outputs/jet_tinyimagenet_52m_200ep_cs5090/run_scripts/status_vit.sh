#!/usr/bin/env bash
ROOT="$HOME/jet_run"
OUT="$ROOT/outputs/jet_tinyimagenet_52m_200ep_cs5090"
CKPT="$ROOT/checkpoints/jet_tinyimagenet_52m_200ep_cs5090"

echo "=== time ==="; date '+%F %T %Z'
echo "=== screen ==="; screen -ls 2>/dev/null | grep jetvit200 || echo "jetvit200 NOT RUNNING"
echo "=== gpu ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu \
  --format=csv,noheader 2>/dev/null
echo "=== process ==="; pgrep -af "jet_tinyimagenet_52m/train[.]py" | head -2 || echo "no train.py process"
echo "=== train.log (last 8) ==="; tail -n 8 "$OUT/train.log" 2>/dev/null || echo "no train.log"
echo "=== metrics.csv (last 4) ==="; tail -n 4 "$OUT/metrics.csv" 2>/dev/null || echo "no metrics.csv"
echo "=== checkpoints ==="; ls -1t "$CKPT" 2>/dev/null | head -5 || echo "no checkpoints"
echo "=== results.json ==="; ls -l "$OUT/results.json" 2>/dev/null || echo "not present"
echo "=== stdout tail ==="; tail -n 4 "$ROOT/logs/stdout_vit200.log" 2>/dev/null