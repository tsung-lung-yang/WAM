#!/usr/bin/env bash
# Stage 0: pipeline smoke test. 3 rollouts per setting (tasks 0, 1, 3; both perturbation types),
# mild perturbations, results in ~/wam-accel-work/runs/smoke. Takes roughly 15-20 minutes.
set -euo pipefail
WAM="$(cd "$(dirname "$0")/.." && pwd)"
cd ~/wam-accel-work/cosmos-policy
export HF_HUB_DISABLE_XET=1 MUJOCO_GL=egl
for S in A0 A1 A2; do
  echo "=== stage 0: setting $S ==="
  uv run --extra cu128 --group libero --python 3.10 \
    python "$WAM/runner/rollout.py" --setting "$S" --tag smoke --stride 50 --limit 3 \
      --camera-shift 0.05 --noise-std 20 2>&1 | grep --line-buffered -E "^\[runner\]|Traceback|Error|error" || true
done
python "$WAM/scripts/status.py" --tag smoke
