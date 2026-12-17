#!/usr/bin/env bash
# Restart the FLoMA-v3 run if it died before the configured last epoch.
# flock + a screen-session check so two watchdogs can never race into a
# duplicate run (the v2 arm OOMed exactly that way once).
#
#   */10 * * * * /path/to/floma_v3/scripts/watchdog_v3.sh >> ~/floma_v3_watchdog.log 2>&1
#
# Optional: EPOCHS=125 (default) DEVICE=cuda:0 SCREEN_NAME=floma_v3
# EPOCHS here is only the "is the run finished" guard and must be the *final*
# horizon; the actual --epochs per launch is decided by run_v3.sh from
# metrics.csv, so a crash inside cycle 1 resumes on the 50-epoch schedule.
set -euo pipefail
cd "$(dirname "$0")/../.."

EPOCHS="${EPOCHS:-125}"
DEVICE="${DEVICE:-cuda:0}"
SCREEN_NAME="${SCREEN_NAME:-floma_v3}"
METRICS="floma_v3/outputs/floma_v3_50ep/metrics.csv"
LOG="floma_v3/outputs/floma_v3_watchdog.log"
mkdir -p "$(dirname "$LOG")"

exec 9>/tmp/floma_v3_watchdog.lock
flock -n 9 || exit 0

if pgrep -f "floma_v3/src/train_v3.py" >/dev/null 2>&1; then
  exit 0
fi

# A live (or just-starting) screen means the run exists; never start a duplicate.
if screen -ls 2>/dev/null | grep -q "\.${SCREEN_NAME}"; then
  exit 0
fi

last=""
if [ -f "$METRICS" ]; then
  last=$(tail -n 1 "$METRICS" | cut -d, -f1 | tr -dc '0-9')
fi
if [ -n "$last" ] && [ "$last" -ge "$EPOCHS" ]; then
  exit 0
fi

# The interpreter must be the venv one: under cron there is no activated
# environment, so a bare `python` would resolve to the system interpreter and
# die on `import torch`.  Resolve it next to this repo; fall back only if absent.
VENV_PY="$(cd "$(dirname "$0")/../.." && pwd)/venv/bin/python"
[ -x "$VENV_PY" ] || VENV_PY="$(command -v python)"

# `env` (not `bash -lc`) so the restart gets the same allocator setting as the
# original launch and never re-reads a broken ~/.profile.
screen -dmS "$SCREEN_NAME" env \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONUNBUFFERED=1 \
  DEVICE="$DEVICE" \
  PYTHON="$VENV_PY" \
  bash "$PWD/floma_v3/scripts/run_v3.sh"
echo "$(date -Is) started ${SCREEN_NAME} at epoch=${last:-fresh} python=${VENV_PY}" >> "$LOG"