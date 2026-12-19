#!/usr/bin/env bash
# Full 300-rollout run of one SteerQuant checkpoint under the main-run conditions (camera shift, same episodes as A0).
#   bash scripts/sq_full.sh w4a4        # uses ~/wam-accel-work/Steerquant/outputs/w4a4/steerquant_w4a4.pt
# Safe to interrupt and re-run: finished rollouts are kept. About one night with the reference backend.
set -uo pipefail
NAME="${1:?usage: sq_full.sh <output dir name, e.g. w4a4>}"
WAM="$(cd "$(dirname "$0")/.." && pwd)"
RUNS=~/wam-accel-work/runs
CK=(~/wam-accel-work/Steerquant/outputs/"$NAME"/steerquant_w4a*.pt)
[ -f "${CK[0]}" ] || { echo "checkpoint not found under ~/wam-accel-work/Steerquant/outputs/$NAME"; exit 1; }
TAG="$(python3 -c "import json;print(json.load(open('$WAM/prereg/config.json'))['tag'])")"
cd ~/wam-accel-work/cosmos-policy
export HF_HUB_DISABLE_XET=1 MUJOCO_GL=egl
echo "=== A6_$NAME full run  $(date '+%m-%d %H:%M') ==="
uv run --extra cu128 --group libero --python 3.10 python "$WAM/runner/rollout.py" --setting A6 --steerquant "${CK[0]}" \
  --manifest "$WAM/prereg/manifest.csv" --tag "${TAG}_A6_${NAME}" --camera-shift 0.165 --noise-std 100 2>&1 \
  | tee -a "$RUNS/${TAG}_A6_${NAME}.log" | grep --line-buffered -E "^\[runner\]|Traceback|Error|Killed|out of memory" || true
echo "=== finished $(date '+%m-%d %H:%M'). Summary: python scripts/overview.py --runs A6_$NAME ==="
