#!/usr/bin/env bash
# Restart the FLoMA-v2 group-prior run if it died before epoch 200.
# Guarded by flock and by the screen session so two watchdogs cannot race.
# Cron every 10 minutes:
#   */10 * * * * /home/cs/jet_run/floma/scripts/watchdog_group.sh >> /home/cs/jet_run/floma_watchdog_group.log 2>&1
set -euo pipefail
cd "$HOME/jet_run"

exec 9>/tmp/floma_watchdog_group.lock
flock -n 9 || exit 0

LOG="$HOME/jet_run/floma_watchdog_group.log"
METRICS="floma/outputs/floma_group_m_200ep/metrics.csv"

if pgrep -f "floma/src/train.py" >/dev/null 2>&1; then
  exit 0
fi

# A live (or just-starting) screen means the run exists; never start a duplicate.
if screen -ls 2>/dev/null | grep -q "\.floma3"; then
  exit 0
fi

last=""
if [ -f "$METRICS" ]; then
  last=$(tail -n 1 "$METRICS" | cut -d, -f1 | tr -dc '0-9')
fi
if [ -n "$last" ] && [ "$last" -ge 200 ]; then
  exit 0
fi

screen -dmS floma3 bash -lc 'PYTHON=$HOME/jet_run/venv/bin/python bash $HOME/jet_run/floma/scripts/run_group.sh'
echo "$(date -Is) started floma3 at epoch=${last:-fresh}" >> "$LOG"