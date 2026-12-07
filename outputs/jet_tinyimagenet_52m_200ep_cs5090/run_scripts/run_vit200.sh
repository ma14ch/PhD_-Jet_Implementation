#!/usr/bin/env bash
# Launch (or resume) the ViT 52M continuation to 200 epochs, detached in screen.
# Resumes from checkpoints/jet_tinyimagenet_52m_200ep_cs5090/last.pt (epoch 28).
ROOT="$HOME/jet_run"
SESS="jetvit200"
OUT="$ROOT/outputs/jet_tinyimagenet_52m_200ep_cs5090"
PY="$ROOT/venv/bin/python"
CFG="$ROOT/jet_tinyimagenet_52m/configs/tinyimagenet_52m_200ep_cs5090.json"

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
  "cd '$ROOT' && exec '$PY' -u jet_tinyimagenet_52m/train.py \
     --config '$CFG' --device cuda:0 >> '$ROOT/logs/stdout_vit200.log' 2>&1"

sleep 8
if screen -ls 2>/dev/null | grep -q "\.${SESS}[[:space:]]"; then
  echo "LAUNCHED: screen -r $SESS"
else
  echo "LAUNCH_FAILED: see $ROOT/logs/stdout_vit200.log"
  tail -20 "$ROOT/logs/stdout_vit200.log" 2>/dev/null
  exit 1
fi