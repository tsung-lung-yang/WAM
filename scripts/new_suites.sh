#!/usr/bin/env bash
# LIBERO-Object and LIBERO-Spatial from the first episode to the verdicts. Resumable: start it again after an interruption.
#     nohup bash scripts/new_suites.sh > logs/new_suites.log 2>&1 &
# GPU: about 1 to 1.5 days per suite. While the second suite runs on the GPU, the first one is analysed on the CPU.
set -uo pipefail
cd "$(dirname "$0")/.."
O=logs/new_suites_outputs; mkdir -p "$O"
exec 9> "$O/lock"; flock -n 9 || { echo "already running"; exit 1; }

collect() {   # 0 = complete, 3 = dropped by rule, other = could not be finished
  local rc=1
  for try in 1 2 3; do
    python scripts/run_suite2.py --suite "$1"; rc=$?
    [ $rc -eq 0 ] || [ $rc -eq 3 ] || [ $rc -eq 4 ] && return $rc
    echo "$1: attempt $try ended with code $rc, trying again in 60 s"; sleep 60
  done
  return $rc
}
analyse() {
  echo "===== $1: clean comparison $(date '+%m-%d %H:%M')"; nice -n 10 python -u scripts/clean_analysis.py --set "$1" > "$O/$1_clean.txt" 2>&1 || echo "$1: clean comparison FAILED, see $O/$1_clean.txt"
  echo "===== $1: published detectors $(date '+%m-%d %H:%M')"; nice -n 10 python -u scripts/baselines.py --set "$1" > "$O/$1_baselines.txt" 2>&1 || echo "$1: published detectors FAILED, see $O/$1_baselines.txt"
  if [ "$1" = object ]; then for old in conf goal; do   # same numbers as before; writes the draws needed for the description over four suites
    nice -n 10 python -u scripts/baselines.py --set $old > "$O/${old}_baselines_again.txt" 2>&1 || echo "$old: draws FAILED, see $O/${old}_baselines_again.txt"; done; fi
  echo "===== $1: analysis done $(date '+%m-%d %H:%M')"
}
for s in object spatial; do
  collect $s; rc=$?
  case $rc in
    0) analyse $s & ;;
    3) echo "$s dropped by the automatic rule" ;;
    4) exit 4 ;;
    *) echo "STOP: $s is not complete (code $rc). Start this script again to continue."; wait; exit $rc ;;
  esac
done
wait
python scripts/new_suites_analysis.py 2>&1 | tee "$O/verdicts.txt"
