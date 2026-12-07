#!/usr/bin/env bash
# Watchdog: restart the 200-epoch run if it is neither running nor finished.
# Completion is decided by results.json "status": the trainer keeps it at
# "running" while active and rewrites it to a terminal value at exit, so a
# crash leaves "running" behind and we restart (train.resume="auto" picks up
# from last.pt, written every 250 optimizer steps).
ROOT="$HOME/jet_run"
OUT="$ROOT/outputs/jet_mambavision_52m_original_200ep"
LOG="$ROOT/logs/watchdog.log"

status="$(sed -n 's/.*"status": "\([a-z]*\)".*/\1/p' "$OUT/results.json" 2>/dev/null | head -1)"

if [ -n "$status" ] && [ "$status" != "running" ]; then
  echo "$(date '+%F %T') heartbeat: terminal status=$status, nothing to do" >>"$LOG"
  exit 0
fi

if pgrep -f "jet_mambavision_52m_original/train.py" >/dev/null \
   || screen -ls 2>/dev/null | grep -q "\.jet200[[:space:]]"; then
  prog="$(grep -o 'step=[0-9]*/19400' "$OUT/train.log" 2>/dev/null | tail -1)"
  echo "$(date '+%F %T') heartbeat: alive ${prog:-?}" >>"$LOG"
  exit 0
fi

prog="$(tail -n 1 "$OUT/train.log" 2>/dev/null | cut -c1-160)"
echo "$(date '+%F %T') watchdog: not active, status=${status:-unknown} -> restarting | last: $prog" >>"$LOG"
bash "$ROOT/run_200ep.sh" >>"$LOG" 2>&1
echo "$(date '+%F %T') watchdog: restart exit=$?" >>"$LOG"