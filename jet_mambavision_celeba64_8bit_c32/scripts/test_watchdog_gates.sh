#!/usr/bin/env bash
# Gate tests for watchdog_celeba64_8bit_c32.sh. Run from a FILE: `pgrep -f` also matches the
# invoking shell's own command line, so an inline harness would fake its own results.
set -uo pipefail
WD=/home/cs/jet_run/jet_mambavision_celeba64_8bit_c32/scripts/watchdog_celeba64_8bit_c32.sh
pass=0
fail=0
count() { local n; n=$(grep -c -- "$1" "$2" 2>/dev/null); echo "${n:-0}"; }
chk() {
  if [ "$2" = "$3" ]; then
    echo "  PASS  $1"
    pass=$((pass + 1))
  else
    echo "  FAIL  $1: got [$2] want [$3]"
    fail=$((fail + 1))
  fi
}
mkroot() { # $1=root  -- a fake RUN_ROOT holding only what the guard reads
  rm -rf "$1"
  mkdir -p "$1/logs" "$1/bin" "$1/outputs/jet_mambavision_celeba64_8bit_c32_200ep" \
    "$1/jet_mambavision_celeba64_8bit_c32/configs"
  cp /home/cs/jet_run/jet_mambavision_celeba64_8bit_c32/configs/celeba64_8bit_c32_mambavision_200ep.json \
    "$1/jet_mambavision_celeba64_8bit_c32/configs/"
  printf '#!/usr/bin/env bash\necho "$@" >> %s/screen.calls\n' "$1" >"$1/bin/screen"
  chmod +x "$1/bin/screen"
}

echo "T1  live stand-down against the real RUN_ROOT (trainer is running)"
b_sock=$(screen -ls | grep -c 'celeba64_8bit_c32')
b_log=$(count relaunched /home/cs/jet_run/logs/watchdog_celeba64_8bit_c32.log)
bash "$WD"
chk "screen count unchanged" "$b_sock" "$(screen -ls | grep -c 'celeba64_8bit_c32')"
chk "no relaunch logged" "$b_log" "$(count relaunched /home/cs/jet_run/logs/watchdog_celeba64_8bit_c32.log)"

echo "T2  completed run is never resurrected"
R=/tmp/wdtest_done
mkroot "$R"
printf 'epoch,train_bpd\n199,3.1\n200,3.0\r\n' >"$R/outputs/jet_mambavision_celeba64_8bit_c32_200ep/metrics.csv"
RUN_ROOT=$R WD_SKIP_LIVE=1 bash "$WD"
chk "logged completion once" "$(count 'run complete' "$R/logs/watchdog_celeba64_8bit_c32.log")" "1"
chk "state marked done" "$(cat "$R/logs/watchdog_celeba64_8bit_c32.state")" "done"
RUN_ROOT=$R WD_SKIP_LIVE=1 bash "$WD"
chk "second tick stays silent" "$(count 'run complete' "$R/logs/watchdog_celeba64_8bit_c32.log")" "1"
chk "nothing launched" "$(count relaunched "$R/screen.calls" 2>/dev/null)" "0"

echo "T3  CRLF metrics row is read (epoch 45, not 0)"
R=/tmp/wdtest_crlf
mkroot "$R"
printf 'epoch,train_bpd\r\n45,3.4\r\n' >"$R/outputs/jet_mambavision_celeba64_8bit_c32_200ep/metrics.csv"
echo "44 0" >"$R/logs/watchdog_celeba64_8bit_c32.state"
PATH=$R/bin:$PATH RUN_ROOT=$R WD_SKIP_LIVE=1 bash "$WD"
chk "progress resets strikes" "$(cat "$R/logs/watchdog_celeba64_8bit_c32.state")" "45 0"

echo "T4  crash-loop brake after 3 fruitless ticks"
R=/tmp/wdtest_brake
mkroot "$R"
echo "0 2" >"$R/logs/watchdog_celeba64_8bit_c32.state"
PATH=$R/bin:$PATH RUN_ROOT=$R WD_SKIP_LIVE=1 bash "$WD"
chk "stood down loudly" "$(count 'STAND DOWN' "$R/logs/watchdog_celeba64_8bit_c32.log")" "1"
chk "no launch attempted" "$(count . "$R/screen.calls" 2>/dev/null)" "0"

echo "T5  relaunch command shape (screen stubbed, no GPU touched)"
R=/tmp/wdtest_launch
mkroot "$R"
echo "45 0" >"$R/logs/watchdog_celeba64_8bit_c32.state"
printf 'epoch,train_bpd\r\n46,3.4\r\n' >"$R/outputs/jet_mambavision_celeba64_8bit_c32_200ep/metrics.csv"
PATH=$R/bin:$PATH RUN_ROOT=$R WD_SKIP_LIVE=1 bash "$WD"
chk "exactly one launch" "$(wc -l <"$R/screen.calls")" "1"
chk "detached, right session" "$(count '-dmS celeba64_8bit_c32' "$R/screen.calls")" "1"
chk "200ep config" "$(count celeba64_8bit_c32_mambavision_200ep.json "$R/screen.calls")" "1"
chk "resume auto" "$(count '--resume auto' "$R/screen.calls")" "1"
chk "device cuda:0" "$(count '--device cuda:0' "$R/screen.calls")" "1"
chk "PYTHONUNBUFFERED" "$(count PYTHONUNBUFFERED=1 "$R/screen.calls")" "1"
chk "log appended not truncated" "$(count 'celeba64_8bit_c32.out 2>&1' "$R/screen.calls")" "1"
chk "strike recorded" "$(cat "$R/logs/watchdog_celeba64_8bit_c32.state")" "46 0"

echo "T6  operator stop file"
R=/tmp/wdtest_stop
mkroot "$R"
touch "$R/logs/celeba64_8bit_c32.stop"
PATH=$R/bin:$PATH RUN_ROOT=$R WD_SKIP_LIVE=1 bash "$WD"
chk "silent exit" "$(count . "$R/logs/watchdog_celeba64_8bit_c32.log" 2>/dev/null)" "0"
chk "no launch" "$(count . "$R/screen.calls" 2>/dev/null)" "0"

rm -rf /tmp/wdtest_done /tmp/wdtest_crlf /tmp/wdtest_brake /tmp/wdtest_launch /tmp/wdtest_stop
echo "pass=$pass fail=$fail"
exit "$fail"
