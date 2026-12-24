#!/usr/bin/env bash
# Stop everything WAM-Guard runs or has queued. Finished episodes stay; only the episode in progress is lost.
#     bash scripts/pause.sh
cd "$(dirname "$0")/.."
P='scripts/new_suites\.sh|scripts/robocasa_(trial|smoke|install)\.sh|scripts/run_suite2\.py|runner/rollout(_robocasa)?\.py|run_robocasa_eval|scripts/(clean_analysis|baselines|new_suites_analysis|make_robocasa_manifest)\.py'
# the outer loops first, otherwise they start the next attempt
for w in new_suites.sh robocasa_trial.sh robocasa_smoke.sh robocasa_install.sh; do pkill -f "scripts/$w"; done
sleep 1; pkill -f "$P"; sleep 8
if pgrep -af "$P"; then echo "STILL RUNNING, see above; run this script again"; exit 1; fi
echo "WAM-Guard: nothing is running"
for s in object spatial; do echo "== $s"; python scripts/run_suite2.py --suite $s --status; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null
