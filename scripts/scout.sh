#!/usr/bin/env bash
# Scout other kinds and strengths of acceleration on the 6 rehearsal episodes (first model query only).
# Pause the main run first (Ctrl+C in its window); this takes about 12-15 minutes; then restart the main run.
# Results: compare with A0 of the rehearsal (tag main_mini). Nothing here touches the main run's data.
set -uo pipefail
WAM="$(cd "$(dirname "$0")/.." && pwd)"
RUNS=~/wam-accel-work/runs
MAN="$RUNS/main_mini_manifest.csv"
[ -f "$MAN" ] || { echo "rehearsal manifest not found: $MAN"; exit 1; }
cd ~/wam-accel-work/cosmos-policy
export HF_HUB_DISABLE_XET=1 MUJOCO_GL=egl
run() {  # variant, setting, extra args...
  local variant="$1" setting="$2"; shift 2
  echo "=== scout $variant  $(date +%H:%M:%S) ==="
  uv run --extra cu128 --group libero --python 3.10 python "$WAM/runner/rollout.py" --setting "$setting" \
    --manifest "$MAN" --tag "main_mini_${variant}_check" --camera-shift 0.165 --noise-std 100 \
    --first-chunk-only --no-extra-sample --no-video "$@" 2>&1 | tee -a "$RUNS/scout.log" \
    | grep --line-buffered -E "^\[runner\] (quantized|bypassing|finished)|Traceback|Error" || true
}
run A2_6bit  A2 --quant-bits 6
run A2_5bit  A2 --quant-bits 5
run A4_skip2 A4 --skip-blocks 2
run A4_skip4 A4 --skip-blocks 4
run A4_skip6 A4 --skip-blocks 6
run A4_skip8 A4 --skip-blocks 8
echo; python "$WAM/scripts/compare_checks.py" --tag main_mini
echo; python "$WAM/scripts/compare_imagination.py" --tag main_mini
echo "=== scout finished $(date +%H:%M:%S): now restart the main run with: python scripts/run_main.py ==="
