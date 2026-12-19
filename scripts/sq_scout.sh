#!/usr/bin/env bash
# First-query scout of every SteerQuant checkpoint found under ~/wam-accel-work/Steerquant/outputs/*/steerquant_w4a*.pt
#   bash scripts/sq_scout.sh 6     # quick: does it load, is it broken, is it identical to A0?  (about 2 min each)
#   bash scripts/sq_scout.sh 60    # the scout used for the go / no-go rule                      (about 10-15 min each)
# Two action samples per query are drawn, so the sampling-diversity column is filled.
# Needs the GPU: pause the main run first (Ctrl+C, then: pkill -f runner/rollout.py). Nothing of the main run is touched.
set -uo pipefail
N="${1:-6}"
WAM="$(cd "$(dirname "$0")/.." && pwd)"
RUNS=~/wam-accel-work/runs
SQ=~/wam-accel-work/Steerquant
TAG="$(python3 -c "import json;print(json.load(open('$WAM/prereg/config.json'))['tag'])")"
ROWS=$(($(wc -l < "$WAM/prereg/manifest.csv") - 1))
shopt -s nullglob
CKPTS=("$SQ"/outputs/*/steerquant_w4a*.pt)
[ ${#CKPTS[@]} -gt 0 ] || { echo "no SteerQuant checkpoint under $SQ/outputs (see docs/steerquant_setup.md)"; exit 1; }
cd ~/wam-accel-work/cosmos-policy
export HF_HUB_DISABLE_XET=1 MUJOCO_GL=egl
for CK in "${CKPTS[@]}"; do
  V="A6_$(basename "$(dirname "$CK")")"
  OUT="$RUNS/${TAG}_${V}_check/rollouts.jsonl"
  HAVE=0; [ -f "$OUT" ] && HAVE=$(grep -c . "$OUT")
  [ "$HAVE" -ge "$N" ] && { echo "=== $V: $HAVE/$N already done ==="; continue; }
  echo "=== scout $V ($((N - HAVE)) episodes)  $(date +%H:%M:%S) ==="
  uv run --extra cu128 --group libero --python 3.10 python "$WAM/runner/rollout.py" --setting A6 --steerquant "$CK" \
    --manifest "$WAM/prereg/manifest.csv" --tag "${TAG}_${V}_check" --camera-shift 0.165 --noise-std 100 \
    --first-chunk-only --no-video --stride $((ROWS / N)) --limit $((N - HAVE)) 2>&1 | tee -a "$RUNS/sq_scout.log" \
    | grep --line-buffered -E "^\[runner\] (SteerQuant|finished|setting)|Traceback|Error|error|Killed|out of memory" || true
done
echo; python3 "$WAM/scripts/scout_table.py" --only A6
echo "=== scout finished $(date +%H:%M:%S). If something failed, the full log is $RUNS/sq_scout.log ==="
