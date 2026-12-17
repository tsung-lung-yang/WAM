#!/usr/bin/env bash
# Calibration round 2 (2026-12-18): refine each perturbation separately.
# Round 1 showed camera falls from 76% (0.15 m) to 36% (0.20 m) and noise only reaches 80% at std 80.
# R1: camera 0.175 m, noise std 100.   R2: camera 0.165 m, noise std 120.   About 2 hours in total.
set -uo pipefail
WAM="$(cd "$(dirname "$0")/.." && pwd)"
LOG=~/wam-accel-work/calib_round2.log
cd ~/wam-accel-work/cosmos-policy
export HF_HUB_DISABLE_XET=1 MUJOCO_GL=egl
for L in "R1 0.175 100" "R2 0.165 120"; do
  set -- $L
  echo "=== calibration $1: camera shift $2 m, noise std $3  $(date +%H:%M) ===" | tee -a "$LOG"
  uv run --extra cu128 --group libero --python 3.10 python "$WAM/runner/rollout.py" --setting A0 \
      --manifest "$WAM/prereg/calibration_manifest.csv" --tag "calib_$1" \
      --camera-shift "$2" --noise-std "$3" --no-extra-sample 2>&1 \
    | tee -a "$LOG" | grep --line-buffered -E "^\[runner\]" || true
  python "$WAM/scripts/calib_summary.py" 2>&1 | tee -a "$LOG"
done
echo "=== calibration round 2 finished $(date -Is) ===" | tee -a "$LOG"
