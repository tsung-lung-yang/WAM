#!/usr/bin/env bash
# All CPU analyses of the finished confirmation runs, in the registered order. Output is kept in logs/confirm_outputs/.
# Both analysis scripts refuse to run while a setting is incomplete.
set -euo pipefail
cd "$(dirname "$0")/.."
O=logs/confirm_outputs; mkdir -p "$O"
python scripts/run_confirm.py --status | tail -8
echo "===== 1/4 success and latency";            python scripts/run_summary.py | tee "$O/summary.txt"
echo "===== 2/4 registered analysis";            nice -n 10 python scripts/confirm_analysis.py 2>/dev/null | tee "$O/registered.txt"
echo "===== 3/4 clean comparison (main)";        nice -n 10 python scripts/clean_analysis.py --set conf 2>/dev/null | tee "$O/clean.txt"
echo "===== 4/4 clean comparison (200 episodes)"; nice -n 10 python scripts/clean_analysis.py --set conf --all200 2>/dev/null | tee "$O/clean_all200.txt"
echo "saved in $O"
