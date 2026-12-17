#!/usr/bin/env bash
# Cron guard for jet_paper_arms_campaign. Every tick: if no campaign is alive and
# not every arm has reached its epoch target, relaunch the sequencer in screen.
#
# Guards, in order (each one is an early exit, so a finished run is never
# resurrected):
#   1. flock -- two ticks cannot race.
#   2. a live campaign.sh / train.py for one of our arms.
#   3. a live (or just-created, not yet reaped) screen session.
#   4. a foreign GPU trainer on this box -- never fight another job for the 5090.
#   5. metrics.csv of every arm already at its epoch target, restricted to the arms
#      that logs/campaign.queue still selects (see campaign.sh).
set -uo pipefail

RUN_ROOT=${RUN_ROOT:-/home/cs/jet_run}
SESSION=jetcampaign
LOG=$RUN_ROOT/logs/watchdog_campaign.log
LOCK=$RUN_ROOT/logs/watchdog_campaign.lock
CAMPAIGN=$RUN_ROOT/jet_paper_arms_campaign/scripts/campaign.sh

# arm:output-dir:epochs -- must match campaign.sh (ImageNet arms run 50 epochs).
ARMS="jet_mambavision_cifar10:outputs/jet_mambavision_cifar10_200ep:200
jet_mambavision_in1k_64:outputs/jet_mambavision_in1k_64_50ep:50
jet_mambavision_in1k_32:outputs/jet_mambavision_in1k_32_50ep:50"

mkdir -p "$RUN_ROOT/logs"
exec 9>"$LOCK"
flock -n 9 || exit 0
stamp() { echo "[$(date '+%F %T')] $*" >>"$LOG"; }

# 2/3: something of ours already running?  The sequencer pattern is anchored on the
# interpreter so that an operator whose command line merely *mentions* campaign.sh
# (grep/vim/tail) does not silently disable this guard.
if pgrep -f '(bash|sh) .*campaign\.sh' >/dev/null 2>&1 \
   || pgrep -f 'jet_mambavision_cifar10/train.py' >/dev/null 2>&1 \
   || pgrep -f 'jet_mambavision_in1k_64/train.py' >/dev/null 2>&1 \
   || pgrep -f 'jet_mambavision_in1k_32/train.py' >/dev/null 2>&1; then
  exit 0
fi
if screen -ls 2>/dev/null | grep -q "\.$SESSION[[:space:]]"; then exit 0; fi

# 4: another tenant on the GPU.
if pgrep -f 'floma/src/train.py|src/train_v3.py|train_latent_flow.py' >/dev/null 2>&1; then
  stamp "foreign trainer alive -- standing down"
  exit 0
fi

# 5: everything done?  An arm excluded by logs/campaign.queue is not "pending" --
# campaign.sh honours the same file, so relaunching for it would be a no-op tick.
QUEUE=$RUN_ROOT/logs/campaign.queue
keep=""
if [ -s "$QUEUE" ]; then
  keep=$(sed -e 's/#.*//' -e 's/[[:space:]]//g' "$QUEUE" | awk 'NF')
fi
pending=0
while IFS=':' read -r arm out epochs; do
  [ -n "$arm" ] || continue
  if [ -n "$keep" ] && ! printf '%s\n' "$keep" | grep -qxF "$arm"; then continue; fi
  metrics="$RUN_ROOT/$out/metrics.csv"
  last=0
  if [ -f "$metrics" ]; then
    last=$(tail -n 1 "$metrics" | cut -d, -f1 | tr -dc '0-9')
    last=${last:-0}
  fi
  if [ "$last" -lt "$epochs" ]; then pending=1; fi
done <<<"$ARMS"
if [ "$pending" -eq 0 ]; then
  stamp "all queued arms at target -- standing down"
  exit 0
fi

if [ ! -x "$CAMPAIGN" ] && [ ! -f "$CAMPAIGN" ]; then
  stamp "missing $CAMPAIGN"
  exit 0
fi

screen -dmS "$SESSION" bash -lc "bash $CAMPAIGN"
stamp "relaunched $SESSION"
