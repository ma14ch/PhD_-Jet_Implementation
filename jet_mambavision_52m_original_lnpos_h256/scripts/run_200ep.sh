#!/usr/bin/env bash
# Launch (or resume) the full 200-epoch final-arm run (LN + pos-emb + 256-wide
# readout) inside a detached screen session. Safe to re-run: it will not start
# a second copy while the session exists, and it resumes from checkpoints/.../last.pt.
set -euo pipefail

ARM_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$ARM_DIR/.." && pwd)"
SESS="h256_200"
NAME="jet_mambavision_52m_original_lnpos_h256_200ep"
OUT="$ROOT/outputs/$NAME"
PY="${PY:-$ROOT/venv/bin/python}"
CFG="$ARM_DIR/configs/tinyimagenet_mambavision_52m_original_lnpos_h256_200ep.json"

if [ ! -f "$CFG" ]; then echo "missing config: $CFG"; exit 1; fi
if [ ! -x "$PY" ]; then echo "python not executable: $PY (override with PY=...)"; exit 1; fi
mkdir -p "$ROOT/logs" "$OUT"

if [ -f "$OUT/results.json" ]; then
  status="$(sed -n 's/.*"status": "\([a-z]*\)".*/\1/p' "$OUT/results.json" | head -1)"
  if [ -n "$status" ] && [ "$status" != "running" ]; then
    echo "ALREADY_DONE: $OUT/results.json status=$status"
    exit 0
  fi
fi

if screen -ls 2>/dev/null | grep -q "\.${SESS}[[:space:]]"; then
  echo "ALREADY_RUNNING: screen session $SESS"
  exit 0
fi

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
screen -dmS "$SESS" bash -c \
  "cd '$ROOT' && exec '$PY' -u '$ARM_DIR/train.py' \
     --config '$CFG' --device cuda:0 >> '$ROOT/logs/h256_200.out' 2>&1"

sleep 5
if screen -ls 2>/dev/null | grep -q "\.${SESS}[[:space:]]"; then
  echo "LAUNCHED: screen -r $SESS (log: $ROOT/logs/h256_200.out)"
else
  echo "LAUNCH_FAILED: see $ROOT/logs/h256_200.out"
  tail -20 "$ROOT/logs/h256_200.out" 2>/dev/null
  exit 1
fi
