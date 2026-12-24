#!/usr/bin/env bash
# All CPU analyses of the finished second suite, once, in this order. Output is kept in logs/goal_outputs/.
# Every script refuses to run while a setting is incomplete or a rule file is not committed.
set -euo pipefail
cd "$(dirname "$0")/.."
O=logs/goal_outputs; mkdir -p "$O"
python scripts/run_suite2.py --status
echo "===== 1/3 registered analysis (a few minutes without output)"; nice -n 10 python scripts/suite2_analysis.py --no-v2 2>&1 | tee "$O/registered.txt"
echo "===== 2/3 clean comparison (main test: rules C1 to C3)";       nice -n 10 python -u scripts/clean_analysis.py --set goal 2>&1 | tee "$O/clean.txt"
echo "===== 3/3 published detectors (rules B1 and B2; 1 to 2 hours)"; nice -n 10 python -u scripts/baselines.py --set goal 2>&1 | tee "$O/baselines.txt"
echo "saved in $O"
