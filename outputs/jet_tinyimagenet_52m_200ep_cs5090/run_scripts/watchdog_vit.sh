#!/usr/bin/env bash
# Watchdog for the ViT 52M continuation (epoch 28 -> 200) on cs-5090.
# Restarts only if the trainer is gone while results.json still says "running";
# train.resume="auto" then continues from last.pt (written every 250 steps).
ROOT="$HOME/jet_run"
OUT="$ROOT/outputs/jet_tinyimagenet_52m_200ep_cs5090"
LOG="$ROOT/logs/watchdog_vit.log"

status="$(sed -n 's/.*"status": "\([a-z]*\)".*/\1/p' "$OUT/results.json" 2>/dev/null | head -1)"

if [ -n "$status" ] && [ "$status" != "running" ]; then
  echo "$(date '+%F %T') heartbeat: terminal status=$status, nothing to do" >>"$LOG"
  exit 0
fi

if pgrep -f "jet_tinyimagenet_52m/train.py" >/dev/null \
   || screen -ls 2>/dev/null | grep -q "\.jetvit200[[:space:]]"; then
  prog="$(grep -o 'step=[0-9]*/19400' "$OUT/train.log" 2>/dev/null | tail -1)"
  echo "$(date '+%F %T') heartbeat: alive ${prog:-?}" >>"$LOG"
  exit 0
fi

prog="$(tail -n 1 "$OUT/train.log" 2>/dev/null | cut -c1-160)"
echo "$(date '+%F %T') watchdog: not active, status=${status:-unknown} -> restarting | last: $prog" >>"$LOG"
bash "$ROOT/run_vit200.sh" >>"$LOG" 2>&1
echo "$(date '+%F %T') watchdog: restart exit=$?" >>"$LOG"