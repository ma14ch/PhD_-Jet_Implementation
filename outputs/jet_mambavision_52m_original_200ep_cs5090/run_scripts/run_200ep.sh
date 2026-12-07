#!/usr/bin/env bash
# Launch (or resume) the 200-epoch run inside a detached screen session.
# Safe to re-run: it will not start a second copy.
ROOT="$HOME/jet_run"
SESS="jet200"
OUT="$ROOT/outputs/jet_mambavision_52m_original_200ep"
PY="$ROOT/venv/bin/python"
CFG="$ROOT/jet_mambavision_52m_original/configs/tinyimagenet_mambavision_52m_original_200ep.json"

mkdir -p "$ROOT/logs" "$OUT"

status="$(sed -n 's/.*"status": "\([a-z]*\)".*/\1/p' "$OUT/results.json" 2>/dev/null | head -1)"
if [ -n "$status" ] && [ "$status" != "running" ]; then
  echo "ALREADY_DONE: results.json status=$status"
  exit 0
fi

if screen -ls 2>/dev/null | grep -q "\.${SESS}[[:space:]]"; then
  echo "ALREADY_RUNNING: screen session $SESS"
  exit 0
fi

cd "$ROOT" || exit 1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

screen -dmS "$SESS" bash -c \
  "cd '$ROOT' && exec '$PY' -u jet_mambavision_52m_original/train.py \
     --config '$CFG' --device cuda:0 >> '$ROOT/logs/stdout_200ep.log' 2>&1"

sleep 5
if screen -ls 2>/dev/null | grep -q "\.${SESS}[[:space:]]"; then
  echo "LAUNCHED: screen -r $SESS"
else
  echo "LAUNCH_FAILED: see $ROOT/logs/stdout_200ep.log"
  tail -20 "$ROOT/logs/stdout_200ep.log" 2>/dev/null
  exit 1
fi