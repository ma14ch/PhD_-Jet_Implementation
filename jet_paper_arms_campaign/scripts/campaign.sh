#!/usr/bin/env bash
# Sequential campaign for the three JET-protocol arms on the one RTX 5090.
#
# Order is cheapest-first so a complete number lands before the long runs:
#   1. CIFAR-10 32x32       200 ep   (~2 h)
#   2. ImageNet-1k 64x64     50 ep   (~12.6 h)
#   3. ImageNet-1k 32x32     50 ep   (~12.6 h)
#
# The two ImageNet arms use the *_50ep configs: a complete 50-epoch cosine (warmup
# = 10% of 50), NOT a truncation of the 200-epoch schedule.  Their val BPD is thus
# a self-consistent 50-epoch point and must not be tabulated against the paper's
# 200-epoch rows.  The 200-epoch configs are untouched for a possible later run.
#
# Every arm is launched with `--resume auto`, so if this script is restarted
# (reboot, watchdog relaunch, manual kill) the in-flight arm continues from
# `last.pt` and finished arms are skipped by their metrics.csv epoch count.
# Nothing here changes epochs/lr/batch on resume -- the scheduler is rebuilt
# from the config on every launch, so a changed config would silently change
# the schedule.
set -uo pipefail

RUN_ROOT=${RUN_ROOT:-/home/cs/jet_run}
PYTHON=${PYTHON:-$RUN_ROOT/venv/bin/python}
LOGDIR=$RUN_ROOT/logs
mkdir -p "$LOGDIR"
stamp() { echo "[$(date '+%F %T')] $*" >>"$LOGDIR/campaign.log"; }

# arm | config | output dir | epochs
JOBS="
jet_mambavision_cifar10|configs/cifar10_32_mambavision.json|outputs/jet_mambavision_cifar10_200ep|200
jet_mambavision_in1k_64|configs/imagenet1k_64_mambavision_50ep.json|outputs/jet_mambavision_in1k_64_50ep|50
jet_mambavision_in1k_32|configs/imagenet1k_32_mambavision_50ep.json|outputs/jet_mambavision_in1k_32_50ep|50
"

# Operator gate: if $RUN_ROOT/logs/campaign.queue exists and is non-empty, only the
# arm names listed in it (one per line, # comments allowed) are eligible.  This is
# how an arm is put on hold without editing this file and without disturbing a
# trainer that is already running -- watchdog.sh honours the same file, so the
# cron tick does not relaunch a sequencer that was asked to stay out of an arm.
# Delete the file to go back to the full list.
QUEUE=${QUEUE:-$LOGDIR/campaign.queue}
if [ -s "$QUEUE" ]; then
  keep=$(sed -e 's/#.*//' -e 's/[[:space:]]//g' "$QUEUE" | awk 'NF')
  eligible=""
  for spec in $JOBS; do
    arm=${spec%%|*}
    if printf '%s\n' "$keep" | grep -qxF "$arm"; then
      eligible+="$spec"$'\n'
    else
      stamp "hold $arm -- excluded by $QUEUE"
    fi
  done
  JOBS=$eligible
fi

cd "$RUN_ROOT" || exit 1

for spec in $JOBS; do
  IFS='|' read -r arm cfg out epochs <<<"$spec"
  metrics="$RUN_ROOT/$out/metrics.csv"
  done_epochs=0
  if [ -f "$metrics" ]; then
    done_epochs=$(tail -n 1 "$metrics" | cut -d, -f1 | tr -dc '0-9')
    done_epochs=${done_epochs:-0}
  fi
  if [ "$done_epochs" -ge "$epochs" ]; then
    stamp "skip $arm ($done_epochs/$epochs epochs already in metrics.csv)"
    continue
  fi
  if [ ! -f "$RUN_ROOT/$arm/train.py" ] || [ ! -f "$RUN_ROOT/$arm/$cfg" ]; then
    stamp "MISSING $arm -- skipping, not guessing a path"
    continue
  fi
  stamp "launch $arm ($done_epochs/$epochs done, log=$LOGDIR/${arm}.log)"
  "$PYTHON" "$arm/train.py" --config "$arm/$cfg" --device cuda:0 --resume auto \
    >>"$LOGDIR/${arm}.log" 2>&1
  rc=$?
  stamp "exit $arm rc=$rc"
  # A non-zero exit with the GPU wedged would otherwise burn the whole campaign.
  if [ "$rc" -ne 0 ]; then
    stamp "aborting campaign after failed arm; fix the cause and re-run this script"
    break
  fi
done

stamp "CAMPAIGN_DONE"
