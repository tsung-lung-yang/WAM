#!/usr/bin/env bash
# Overnight job (2026-12-18): stage 0 smoke test, then perturbation-strength calibration on A0.
# Keep this terminal window open. Full log: ~/wam-accel-work/overnight.log
# Safe to re-run: finished rollouts are skipped.
set -uo pipefail
WAM="$(cd "$(dirname "$0")/.." && pwd)"
LOG=~/wam-accel-work/overnight.log
cd ~/wam-accel-work/cosmos-policy
export HF_HUB_DISABLE_XET=1 MUJOCO_GL=egl
run() {  # run the rollout runner, keep everything in the log, show only progress lines
  uv run --extra cu128 --group libero --python 3.10 python "$WAM/runner/rollout.py" "$@" 2>&1 \
    | tee -a "$LOG" | grep --line-buffered -E "^\[runner\]" || true
}
echo "=== overnight job started $(date -Is) ===" | tee -a "$LOG"

for S in A0 A1 A2; do
  echo "=== stage 0 smoke: $S  $(date +%H:%M) ===" | tee -a "$LOG"
  run --setting "$S" --tag smoke --stride 50 --limit 3 --camera-shift 0.05 --noise-std 20
done
python "$WAM/scripts/status.py" --tag smoke 2>&1 | tee -a "$LOG"

# Gate: the calibration only makes sense if A0 produced at least one error-free rollout.
if ! python - <<'PY'
import json, os, sys
p = os.path.expanduser("~/wam-accel-work/runs/smoke/rollouts.jsonl")
rows = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
sys.exit(0 if any(r["setting"] == "A0" and not r["error"] for r in rows) else 1)
PY
then
  echo "=== STOPPED: stage 0 failed for A0, calibration not started. See $LOG ===" | tee -a "$LOG"
  exit 1
fi

# Calibration: A0 only, 50 held-out episodes per level; middle levels first.
for L in "L2 0.10 40" "L3 0.15 60" "L1 0.05 20" "L4 0.20 80"; do
  set -- $L
  echo "=== calibration $1: camera shift $2 m, noise std $3  $(date +%H:%M) ===" | tee -a "$LOG"
  run --setting A0 --manifest "$WAM/prereg/calibration_manifest.csv" --tag "calib_$1" \
      --camera-shift "$2" --noise-std "$3" --no-extra-sample
  python "$WAM/scripts/calib_summary.py" 2>&1 | tee -a "$LOG"
done
echo "=== overnight job finished $(date -Is) ===" | tee -a "$LOG"
