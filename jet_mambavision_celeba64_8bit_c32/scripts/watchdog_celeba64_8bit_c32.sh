#!/usr/bin/env bash
# Cron guard for the CelebA-64 8-bit 32-coupling arm: bring the trainer back if it dies.
#
# The run already sits inside a screen, so an SSH drop cannot kill it. This guard is
# for the other ways a multi-hour job ends early -- an OOM kill, an unhandled exception,
# or a box reboot, all of which leave nothing attached to the session. Relaunching the
# same command is safe: the config carries `resume: auto`, so it continues from
# `last.pt`, which train.py rewrites at every epoch boundary, and one epoch here is
# ~2.5 min (measured below), so the worst-case loss is one epoch.
#
# Gates, in order. Each is an early exit, so a finished run is never resurrected:
#   1. flock                -- two ticks cannot race.
#   2. logs/celeba64_8bit_c32.stop   -- operator asked the guard to stand down (touch it to stop).
#   3. metrics.csv at target -- the run is complete, log once and never relaunch.
#   4. live trainer/screen   -- nothing to do.
#   5. foreign GPU trainer   -- never fight another tenant for the 5090.
#   6. crash-loop brake      -- if no epoch advanced across 3 relaunch ticks, stop and
#                              leave it for a human instead of burning the card on a
#                              deterministic crash.
#
#   install: */5 * * * * /home/cs/jet_run/jet_mambavision_celeba64_8bit_c32/scripts/watchdog_celeba64_8bit_c32.sh
#   status:  ssh jet5090 'tail -5 /home/cs/jet_run/logs/watchdog_celeba64_8bit_c32.log'
#   test:    WD_SKIP_LIVE=1 RUN_ROOT=/tmp/wdtest bash watchdog_celeba64_8bit_c32.sh   (from a file:
#            pgrep -f also matches the invoking shell's own command line)
set -uo pipefail

RUN_ROOT=${RUN_ROOT:-/home/cs/jet_run}
ARM=jet_mambavision_celeba64_8bit_c32
CONFIG=$ARM/configs/celeba64_8bit_c32_mambavision_200ep.json
OUT=outputs/jet_mambavision_celeba64_8bit_c32_200ep
SESSION=celeba64_8bit_c32
TARGET_EPOCHS=200
LOGDIR=$RUN_ROOT/logs
LOG=$LOGDIR/watchdog_celeba64_8bit_c32.log
LOCK=$LOGDIR/watchdog_celeba64_8bit_c32.lock
STATE=$LOGDIR/watchdog_celeba64_8bit_c32.state
STOP=$LOGDIR/celeba64_8bit_c32.stop
# Only a guard test sets this; it skips gate 4/5 so the relaunch path can be exercised
# while a real trainer is alive.
SKIP_LIVE=${WD_SKIP_LIVE:-0}

mkdir -p "$LOGDIR"
exec 9>"$LOCK"
flock -n 9 || exit 0
stamp() { echo "[$(date '+%F %T')] $*" >>"$LOG"; }

[ -e "$STOP" ] && exit 0

metrics=$RUN_ROOT/$OUT/metrics.csv
cur=0
if [ -f "$metrics" ]; then
  # Python's csv writer emits CRLF, so strip non-digits rather than trusting $NF.
  cur=$(tail -n 1 "$metrics" | cut -d, -f1 | tr -dc '0-9')
  cur=${cur:-0}
fi
if [ "$cur" -ge "$TARGET_EPOCHS" ]; then
  if [ "$(cat "$STATE" 2>/dev/null)" != "done" ]; then
    stamp "epoch $cur/$TARGET_EPOCHS reached -- standing down, run complete"
    echo done >"$STATE"
  fi
  exit 0
fi

if [ "$SKIP_LIVE" != "1" ]; then
  # The SCREEN wrapper keeps the same argv and dies with its child, so matching it is
  # not a false "alive". Anchored on the interpreter so a tail/vim that merely names
  # the script cannot disable the guard.
  if pgrep -f "/venv/bin/python $ARM/train\.py --config" >/dev/null 2>&1; then exit 0; fi
  if screen -ls 2>/dev/null | grep -q "\.$SESSION[[:space:]]"; then exit 0; fi
  if pgrep -f 'floma/src/train\.py|src/train_v3\.py|train_latent_flow\.py|jet_mambavision_(cifar10|in1k_64|in1k_32|celeba32|celeba64|celeba32_c32)/train\.py|jet_mamba_imagenet/train\.py' >/dev/null 2>&1; then
    stamp "foreign trainer alive -- standing down"
    exit 0
  fi
fi

prev=-1
strikes=0
if [ -f "$STATE" ]; then read -r prev strikes <"$STATE" 2>/dev/null || true; fi
case "$prev" in ''|*[!0-9]*) prev=-1 ;; esac
case "$strikes" in ''|*[!0-9]*) strikes=0 ;; esac
if [ "$cur" -le "$prev" ]; then strikes=$((strikes + 1)); else strikes=0; fi
if [ "$strikes" -ge 3 ]; then
  stamp "STAND DOWN: still at epoch $cur after $strikes relaunch ticks -- needs a human"
  echo "$cur $strikes" >"$STATE"
  exit 0
fi
echo "$cur $strikes" >"$STATE"

if [ ! -f "$RUN_ROOT/$CONFIG" ]; then stamp "missing $RUN_ROOT/$CONFIG"; exit 0; fi

cd "$RUN_ROOT" || exit 1
# PYTHONUNBUFFERED because this output goes to a file, not a pty: block-buffering hid
# every step line for minutes during the FLoMA-v3 launch.
screen -dmS "$SESSION" bash -lc "cd $RUN_ROOT && export PYTHONUNBUFFERED=1 && ./venv/bin/python $ARM/train.py --config $CONFIG --device cuda:0 --resume auto >> $LOGDIR/celeba64_8bit_c32.out 2>&1"
stamp "relaunched $SESSION at epoch=$cur/$TARGET_EPOCHS (strikes=$strikes)"
