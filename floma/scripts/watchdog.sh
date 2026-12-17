#!/usr/bin/env bash
# Restart the FLoMA run if it died before epoch 200.  Run from cron every 10 min:
#   */10 * * * * /home/cs/jet_run/floma/scripts/watchdog.sh >> /home/cs/jet_run/floma_watchdog.log 2>&1
set -euo pipefail
cd "$HOME/jet_run"

if pgrep -f "floma/src/train.py" >/dev/null 2>&1; then
  exit 0
fi

METRICS="floma/outputs/floma_l_joint_200ep/metrics.csv"
last=""
if [ -f "$METRICS" ]; then
  last=$(tail -n 1 "$METRICS" | cut -d, -f1 | tr -dc '0-9')
fi
if [ -n "$last" ] && [ "$last" -ge 200 ]; then
  exit 0
fi

if screen -ls 2>/dev/null | grep -q "\.floma"; then
  screen -S floma -X quit >/dev/null 2>&1 || true
fi
screen -dmS floma bash -lc 'PYTHON=$HOME/jet_run/venv/bin/python bash $HOME/jet_run/floma/scripts/run_joint.sh'
echo "$(date -Is) restarted from epoch=${last:-none}"