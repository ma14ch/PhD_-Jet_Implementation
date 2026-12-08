#!/usr/bin/env bash
# Watchdog for stage 2 (MambaVision flow over stage-1 latents).
ROOT="$HOME/jet_run/jet_mamba_imagenet"
OUT="$ROOT/outputs/stage2_mambavision"
LOG="$ROOT/logs/watchdog_stage2.log"

if grep -q '"status": "finished"' "$OUT/results.json" 2>/dev/null; then
  echo "$(date '+%F %T') heartbeat: finished" >>"$LOG"; exit 0
fi
if pgrep -f "train_latent_flow.py" >/dev/null \
   || screen -ls 2>/dev/null | grep -q "\.jetmamba2[[:space:]]"; then
  prog="$(grep -o 'step=[0-9]*/19400' "$OUT/train.log" 2>/dev/null | tail -1)"
  echo "$(date '+%F %T') heartbeat: alive ${prog:-?}" >>"$LOG"; exit 0
fi

echo "$(date '+%F %T') watchdog: not active -> restarting" >>"$LOG"
bash "$ROOT/run_stage2.sh" >>"$LOG" 2>&1
echo "$(date '+%F %T') watchdog: exit=$?" >>"$LOG"