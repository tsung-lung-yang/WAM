#!/usr/bin/env bash
# Prepares RoboCasa without deciding about it. Two parts:
#   1  now, CPU only: the episode list prereg/robocasa_manifest.csv (no model, no policy result involved)
#   2  after scripts/robocasa_trial.sh, GPU: 12 episodes with our own recorder, to check that it runs and how long an episode takes
#     nohup nice -n 15 bash scripts/robocasa_smoke.sh > logs/robocasa_smoke.log 2>&1 &
# These 12 episodes are a technical check. They are repeated from scratch if RoboCasa is run, and no monitor number is computed on them.
set -uo pipefail
cd "$(dirname "$0")/.."; REPO=$PWD
D="$HOME/wam-accel-work/cosmos-policy-robocasa"
say() { echo "[smoke $(date '+%m-%d %H:%M')] $*"; }
exec 9> "$REPO/logs/robocasa_smoke.lock"; flock -n 9 || { say "already running"; exit 1; }
[ -f "$D/.wam_steps/import_check" ] || { say "STOP: RoboCasa is not installed"; exit 1; }
export HF_HUB_DISABLE_XET=1; unset VIRTUAL_ENV CONDA_PREFIX 2>/dev/null || true
RUN=(uv run --extra cu128 --group robocasa --python 3.10 python)
cd "$D"
say "part 1: episode list"
CUDA_VISIBLE_DEVICES="" "${RUN[@]}" "$REPO/scripts/make_robocasa_manifest.py" --check 6 || { say "STOP: the episode list could not be completed; send this log"; exit 1; }
say "part 1 done; waiting for the trial"
until grep -q "TRIAL DONE" "$REPO/logs/robocasa_trial.log" 2>/dev/null; do sleep 300; done
say "part 2: our recorder"
export MUJOCO_GL=egl
"${RUN[@]}" "$REPO/runner/rollout_robocasa.py" --setting A0 --tag rc_smoke_A0 --stride 60 --limit 6; say "A0: exit code $?"
"${RUN[@]}" "$REPO/runner/rollout_robocasa.py" --setting A1 --steps 1 --tag rc_smoke_1step --stride 60 --limit 3; say "1 step: exit code $?"
"${RUN[@]}" "$REPO/runner/rollout_robocasa.py" --setting A7 --cache-blocks 21 --cache-steps 2,4 --tag rc_smoke_caching --stride 60 --limit 3; say "caching: exit code $?"
say "SMOKE DONE"
