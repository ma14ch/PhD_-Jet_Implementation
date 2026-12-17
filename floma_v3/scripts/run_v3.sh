#!/usr/bin/env bash
# From-scratch joint training for FLoMA-v3.
#
#   screen -dmS floma_v3 bash floma_v3/scripts/run_v3.sh
#
# One output dir carries two cosine cycles: epochs 1-50 on the 50-epoch
# schedule, then the same `last.pt` extended to 125 on a 125-epoch schedule
# (warm restart: lr climbs back to ~2.3e-4 at step 4850 and anneals to 0 by 125).
#
# The horizon is keyed on the last completed epoch in metrics.csv instead of
# being taken straight from the config, because train_v3.py rebuilds the LambdaLR
# from `epochs` on every launch (torch leaves `lr_lambdas` out of a scheduler
# state_dict, so the restored state carries only the step count).  A crash
# *before* epoch 50 must therefore relaunch with `--epochs 50`, or the watchdog
# would reheat the LR in the middle of the first cycle.
#
# Override explicitly with `bash run_v3.sh --epochs 200`; set DEVICE for the GPU.
# EPOCHS_CYCLE1 / EPOCHS_FINAL mirror "epochs_cycle1" / "epochs" in
# floma_v3/configs/floma_v3.json (that copy is what report scripts read).
set -euo pipefail
cd "$(dirname "$0")/../.."
# stdout goes through `tee`, i.e. a pipe, so Python would block-buffer the log
# and a 30-minute epoch would not show up until ~8 KB of lines accumulated.
export PYTHONUNBUFFERED=1
PYTHON="${PYTHON:-python}"
RUN_DIR="${RUN_DIR:-floma_v3/outputs/floma_v3_50ep}"
METRICS="${METRICS:-$RUN_DIR/metrics.csv}"
EPOCHS_CYCLE1="${EPOCHS_CYCLE1:-50}"
EPOCHS_FINAL="${EPOCHS_FINAL:-125}"
mkdir -p "$RUN_DIR"

last=0
if [ -f "$METRICS" ]; then
  last=$(tail -n 1 "$METRICS" | cut -d, -f1 | tr -dc '0-9')
  last="${last:-0}"
fi
if [ "$last" -lt "$EPOCHS_CYCLE1" ]; then
  target="$EPOCHS_CYCLE1"
else
  target="$EPOCHS_FINAL"
fi

"$PYTHON" floma_v3/src/train_v3.py \
  --config floma_v3/configs/floma_v3.json \
  --device "${DEVICE:-cuda:0}" \
  --scan auto \
  --epochs "$target" "$@" 2>&1 \
  | { echo "[run_v3] $(date -Is) last_epoch=${last} horizon=${target} python=${PYTHON}"; cat; } \
    | tee -a "$RUN_DIR/train.log"
