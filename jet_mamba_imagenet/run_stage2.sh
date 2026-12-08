#!/usr/bin/env bash
# Launch (or resume) stage 2: MambaVision flow over stage-1 latents.
ROOT="$HOME/jet_run/jet_mamba_imagenet"
SESS="jetmamba2"
OUT="$ROOT/outputs/stage2_mambavision"
PY="$HOME/jet_run/venv/bin/python"
CFG="$ROOT/configs/stage2_mambavision.json"

mkdir -p "$ROOT/logs" "$OUT"

if grep -q '"status": "finished"' "$OUT/results.json" 2>/dev/null; then
  echo "ALREADY_DONE"; exit 0
fi
if screen -ls 2>/dev/null | grep -q "\.${SESS}[[:space:]]"; then
  echo "ALREADY_RUNNING"; exit 0
fi

screen -dmS "$SESS" bash -c \
  "cd '$ROOT' && exec '$PY' -u src/prior/train_latent_flow.py \
     --config '$CFG' >> '$ROOT/logs/stdout_stage2.log' 2>&1"

sleep 8
if screen -ls 2>/dev/null | grep -q "\.${SESS}[[:space:]]"; then
  echo "LAUNCHED: screen -r $SESS"
else
  echo "LAUNCH_FAILED"; tail -20 "$ROOT/logs/stdout_stage2.log"
  exit 1
fi