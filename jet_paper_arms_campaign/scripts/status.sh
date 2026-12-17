#!/usr/bin/env bash
# Read-only campaign status: per-arm progress, best val BPD, measured s/epoch, ETA.
#
#   on the box:      bash /home/cs/jet_run/jet_paper_arms_campaign/scripts/status.sh
#   from the laptop: ssh jet5090 bash -s < jet_paper_arms_campaign/scripts/status.sh
#
# Nothing here writes a file or signals a process.  Columns are resolved from the
# metrics.csv header rather than hard-coded, because train.py rewrites the whole
# file every epoch (train.py:169) and its order is the record dict's, not ours.
# The CR strip below is not decorative: Python's csv writer emits CRLF, so the
# *last* header name arrives as "epoch_seconds\r" and a plain lookup silently
# falls back to $0 -- which reads as "seconds per epoch == epoch number".
set -u

ROOT=${ROOT:-/home/cs/jet_run}
cd "$ROOT" || exit 1

# arm:output dir:target epochs  -- keep in step with watchdog.sh ARMS
ARMS="jet_mambavision_cifar10:outputs/jet_mambavision_cifar10_200ep:200
jet_mambavision_in1k_64:outputs/jet_mambavision_in1k_64_50ep:50
jet_mambavision_in1k_32:outputs/jet_mambavision_in1k_32_50ep:50"

echo "box time: $(date '+%a %H:%M:%S %Z')"
if [ -s logs/campaign.queue ]; then
  echo "queue:    $(grep -v '^[[:space:]]*#' logs/campaign.queue | awk 'NF' | tr '\n' ' ')"
fi
echo

printf '%-24s %9s %10s %10s %13s %7s %7s\n' \
    arm epoch train_bpd val_bpd "best val" s/ep "ETA h"
printf -- '---------------------------------------------------------------------------------\n'
while IFS=: read -r arm dir target; do
  [ -n "$arm" ] || continue
  m="$dir/metrics.csv"
  if [ ! -f "$m" ]; then
    printf '%-24s %9s\n' "$arm" "(no csv yet)"
    continue
  fi
  awk -F, -v arm="$arm" -v tgt="$target" '
    { sub(/\r$/, "") }
    NR==1 { for (i = 1; i <= NF; i++) c[$i] = i;
            if (!("epoch_seconds" in c)) { print arm ": no epoch_seconds column"; exit } next }
    {
      ep = $c["epoch"]; n++; sum += $c["epoch_seconds"];
      last = ep; lasttr = $c["train_bpd"];
      if ($c["evaluated"] == 1) {
        lastv = $c["val_bpd"];
        if (best == "" || $c["val_bpd"] + 0 < best + 0) { best = $c["val_bpd"]; bestep = ep }
      }
    }
    END {
      if (!n) { printf "%-24s %9s\n", arm, "(empty)"; exit }
      rate = sum / n;
      eta = last >= tgt ? 0 : (tgt - last) * rate / 3600;
      printf "%-24s %5d/%-3d %10.4f %10.4f %7.4f@%-4d %7.1f %7.1f\n",
             arm, last, tgt, lasttr, (lastv == "" ? 0 : lastv), (best == "" ? 0 : best),
             bestep, rate, eta;
    }' "$m"
done <<EOF
$ARMS
EOF

echo
echo "scored points (last 4 per arm)"
while IFS=: read -r arm dir target; do
  [ -n "$arm" ] && [ -f "$dir/metrics.csv" ] || continue
  echo "  $arm"
  awk -F, '
    { sub(/\r$/, "") }
    NR==1 { for (i = 1; i <= NF; i++) c[$i] = i; next }
    $c["evaluated"] == 1 { line[++k] = sprintf("    ep %-4d train %.4f  val %.4f  mini %.4f  %.1f s/ep",
        $c["epoch"], $c["train_bpd"], $c["val_bpd"], $c["minitrain_bpd"], $c["epoch_seconds"]) }
    END { for (i = (k > 4 ? k - 3 : 1); i <= k; i++) print line[i] }' "$dir/metrics.csv"
done <<EOF
$ARMS
EOF

echo
echo "live (trainer leaders only -- dataloader workers are 12 per run and not processes to watch)"
# A leader is a train.py whose parent is not itself a train.py; the python-path test
# drops the SCREEN and bash -lc wrappers that merely name the script in their argv.
leaders=$(ps -eo pid,ppid,etime,args | awk '
  /train\.py --config/ && $4 ~ /python$/ { pid=$1; is[pid]=1; pp[pid]=$2; keep[pid]=$0; et[pid]=$3 }
  END { for (p in is) if (!(pp[p] in is)) printf "%s|%s|%s\n", p, et[p], keep[p] }' | sort -t'|' -k3)
n_leaders=$(printf '%s\n' "$leaders" | grep -c '.')
printf '%s\n' "$leaders" | while IFS='|' read -r pid et cmd; do
  [ -n "$pid" ] && printf '  pid %-8s up %-9s %s\n' "$pid" "$et" "$(echo "$cmd" | awk '{for(i=4;i<=NF;i++)printf "%s ",$i; print ""}' | cut -c1-96)"
done
if [ "$n_leaders" -gt 1 ]; then
  echo "  NOTE: $n_leaders trainers share one GPU -> s/epoch and img/s are contended."
  echo "        Read the throughput axis only from a window where one arm ran alone."
fi
screen -ls 2>/dev/null | grep -oE '[0-9]+\.(jetcampaign|jetin64|[a-z0-9_]+)' | sed 's/^/  screen: /'
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader | sed 's/^/  gpu: /'
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | sed 's/^/    /'
echo
echo "sequencer tail"
[ -f logs/campaign.log ] && tail -4 logs/campaign.log | sed 's/^/  /'
[ -f logs/watchdog_campaign.log ] && tail -2 logs/watchdog_campaign.log | sed 's/^/  wd: /'
[ -f logs/watchdog_campaign.log ] || echo "  wd: (no watchdog action yet -- it stands down silently while a trainer is alive)"
