#!/usr/bin/env bash
# Fetch the flwrlabs/celeba auto-parquet shards listed in celeba_manifest.tsv.
#
# The manifest is generated from the datasets-server API, so every byte count here
# is the server's own number and a mismatch is a truncated download, not a mystery:
#
#   curl -4 -s "https://datasets-server.huggingface.co/parquet?dataset=flwrlabs%2Fceleba" \
#     | python3 jet_mambavision_celeba32/write_manifest.py > jet_mambavision_celeba32/celeba_manifest.tsv
#
# Same resume discipline as datasets/_raw/fetch.sh: `curl -C -` continues a partial
# file, `--retry 8` rides out the proxy's occasional resets, and nothing is deleted
# on failure so a re-run picks up where it stopped.
set -uo pipefail
cd "$(dirname "$0")"
DEST=${DEST:-../datasets/_raw/celeba}
MAN=celeba_manifest.tsv
mkdir -p "$DEST"
LOG=$DEST/fetch.log
pick() { echo "[$(date '+%F %T')] $*"; }

[ -s "$MAN" ] || { pick "missing $MAN"; exit 1; }

while IFS=$'\t' read -r split name size url; do
  case "${split:-}" in ''|'#'*) continue ;; esac
  out="$DEST/$split/$name"
  mkdir -p "$DEST/$split"
  if [ -s "$out" ] && [ "$(stat -c%s "$out")" -eq "$size" ]; then
    pick "have $out"
    continue
  fi
  curl -4 -fL --retry 8 --retry-delay 3 -C - --connect-timeout 20 -o "$out" "$url" >>"$LOG" 2>&1
  got=$(stat -c%s "$out" 2>/dev/null || echo 0)
  if [ "$got" -eq "$size" ]; then
    pick "ok   $out $got B"
  else
    pick "FAIL $out got=$got want=$size"
  fi
done <"$MAN"

pick "sizes:"
du -sh "$DEST"/*/ | while read -r l; do pick "  $l"; done
pick "ALL_DONE"
