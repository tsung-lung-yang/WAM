#!/usr/bin/env bash
# Day 1 on the 12 GB GPU machine: install Cosmos Policy, record provenance,
# run one LIBERO episode, measure latency and peak memory.
# Output goes to logs/day1_gpu_check.txt — commit that file.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$HERE/logs/day1_gpu_check.txt"
WORK="${WORK:-$HOME/wam-accel-work}"
mkdir -p "$WORK" && cd "$WORK"

{
  echo "date: $(date -Is)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

  [ -d cosmos-policy ] || git clone https://github.com/nvlabs/cosmos-policy
  echo "cosmos-policy commit: $(git -C cosmos-policy rev-parse HEAD)"

  # Follow cosmos-policy/SETUP.md for the environment (uv / docker), then:
  hf download nvidia/Cosmos-Policy-LIBERO-Predict2-2B --local-dir ckpt
  echo "checkpoint sha256:"
  find ckpt -type f \( -name '*.pt' -o -name '*.safetensors' -o -name '*.json' \) -exec sha256sum {} \;

  echo "--- official eval config (source of A0 parameters) ---"
  grep -n -iE "num_denois|num_steps|chunk|open_loop|seed|planning|value" \
    cosmos-policy/cosmos_policy/experiments/robot/libero/run_libero_eval.py | head -60 || true
} 2>&1 | tee "$LOG"

cat <<'EOF'

Next (manual, then append results to the log):
  1. Run ONE libero_10 episode with the official command from cosmos-policy's LIBERO docs,
     with bf16, in another terminal:   nvidia-smi --query-gpu=memory.used --format=csv -l 1
  2. Record: peak memory (GiB), seconds per action chunk, seconds per episode,
     whether value and future-state outputs are returned by the base checkpoint.
  3. Stop-loss: if it does not fit in 12 GB or no usable checkpoint -> ask the author
     about falling back to Fast-WAM.
EOF
