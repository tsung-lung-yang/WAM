#!/usr/bin/env bash
# RoboCasa for Cosmos Policy, following cosmos-policy/ROBOCASA.md. No GPU is used, so it can run while episodes run on the GPU.
# IMPORTANT: own copy of the code and own environment. The groups 'libero' and 'robocasa' of cosmos-policy exclude each other; installing into
# ~/wam-accel-work/cosmos-policy would replace the environment of the running LIBERO episodes.
#     nohup nice -n 15 bash scripts/robocasa_install.sh > logs/robocasa_install.log 2>&1 &
# Can be started again after a failure: finished steps are skipped.
set -euo pipefail
W="$HOME/wam-accel-work"; D="$W/cosmos-policy-robocasa"; OLD="$W/cosmos-policy"; MARK="$D/.wam_steps"
export HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=""
unset VIRTUAL_ENV CONDA_PREFIX 2>/dev/null || true
say() { echo "[robocasa $(date '+%m-%d %H:%M')] $*"; }
trap 'say "FAILED in line $LINENO. The LIBERO runs are not affected. Send this log."' ERR
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }

# The Linux disk is a file on C:. New data first reuses blocks freed inside that file, and only then makes the file grow on C:.
C=$(free_gb /mnt/c 2>/dev/null || echo 999); L=$(free_gb "$HOME"); USED=$(df -BG --output=used "$HOME" | tail -1 | tr -dc 0-9)
V=$(stat -c %s /mnt/c/Users/*/AppData/Local/wsl/*/ext4.vhdx /mnt/c/Users/*/AppData/Local/Packages/*/LocalState/ext4.vhdx 2>/dev/null | sort -n | tail -1 || true)
REUSE=$(( ${V:-0} / 1073741824 - USED )); [ "$REUSE" -gt 0 ] || REUSE=0
say "free space: Linux $L GB; C: $C GB; reusable inside the Linux disk file about $REUSE GB"
if [ "$L" -lt 50 ] || [ "$C" -lt 10 ] || [ $((C + REUSE)) -lt 70 ]; then say "STOP: not enough space (needed: Linux 50 GB, C: 10 GB, C: plus reusable 70 GB)"; exit 5; fi

step() { local n=$1; shift; if [ -f "$MARK/$n" ]; then say "$n: done before"; else say "$n: start"; "$@"; mkdir -p "$MARK"; touch "$MARK/$n"; say "$n: ok"; fi; }
RUN=(uv run --extra cu128 --group robocasa --python 3.10)
code()    { [ -d "$D/.git" ] || git clone https://github.com/nvlabs/cosmos-policy "$D"; git -C "$D" checkout -q "$(git -C "$OLD" rev-parse HEAD)"; }
env_()    { (cd "$D" && uv sync --extra cu128 --group robocasa --python 3.10); }
sim()     { (cd "$D" && { [ -d robocasa-cosmos-policy/.git ] || git clone https://github.com/moojink/robocasa-cosmos-policy.git; } && uv pip install -e robocasa-cosmos-policy); }
assets()  { (cd "$D" && printf 'y\ny\ny\n' | "${RUN[@]}" python robocasa-cosmos-policy/robocasa/scripts/download_kitchen_assets.py)
            local A="$D/robocasa-cosmos-policy/robocasa/models/assets"   # the download script does not report a failed file as an error
            for f in textures fixtures objects/objaverse generative_textures; do [ -n "$(ls -A "$A/$f" 2>/dev/null)" ] || { say "assets missing: $f"; return 1; }; done; }
macros()  { (cd "$D" && printf 'y\n' | "${RUN[@]}" python robocasa-cosmos-policy/robocasa/scripts/setup_macros.py); }
weights() { (cd "$D" && "${RUN[@]}" python -c "from huggingface_hub import snapshot_download as s; print(s('nvidia/Cosmos-Policy-RoboCasa-Predict2-2B'))"); }
check()   { (cd "$D" && "${RUN[@]}" python -c "
import robosuite, mujoco, robocasa
from robocasa.utils.dataset_registry import SINGLE_STAGE_TASK_DATASETS as T
print('robosuite', robosuite.__version__, 'mujoco', mujoco.__version__, 'tasks', len(T))"); }

step code code; step environment env_; step simulator sim; step assets assets; step macros macros; step weights weights; step import_check check
say "cosmos-policy $(git -C "$D" rev-parse --short HEAD), robocasa $(git -C "$D/robocasa-cosmos-policy" rev-parse --short HEAD), $(du -sh "$D" | cut -f1)"
say "INSTALLED"
