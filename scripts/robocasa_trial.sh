#!/usr/bin/env bash
# First RoboCasa episodes with the official evaluation script: does it run in 12 GB, how long does an episode take, how often does it succeed.
# Waits until RoboCasa is installed AND the LIBERO-Object/-Spatial queue has written its verdicts, because both need the GPU. Not part of any test.
#     nohup bash scripts/robocasa_trial.sh > logs/robocasa_trial.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."; REPO=$PWD
D="$HOME/wam-accel-work/cosmos-policy-robocasa"; HF=nvidia/Cosmos-Policy-RoboCasa-Predict2-2B
say() { echo "[trial $(date '+%m-%d %H:%M')] $*"; }
exec 9> "$REPO/logs/robocasa_trial.lock"; flock -n 9 || { say "already waiting or running"; exit 1; }
say "waiting for the installation and for logs/new_suites_outputs/verdicts.txt"
until [ -f "$D/.wam_steps/import_check" ] && grep -q "^Rules" "$REPO/logs/new_suites_outputs/verdicts.txt" 2>/dev/null; do sleep 300; done
export HF_HUB_DISABLE_XET=1 MUJOCO_GL=egl; unset VIRTUAL_ENV CONDA_PREFIX 2>/dev/null || true
cd "$D"
for t in OpenDrawer CoffeeServeMug PnPCounterToSink; do
  say "$t: 5 episodes"; s=$SECONDS
  uv run --extra cu128 --group robocasa --python 3.10 python -m cosmos_policy.experiments.robot.robocasa.run_robocasa_eval \
    --config cosmos_predict2_2b_480p_robocasa_50_demos_per_task__inference --ckpt_path $HF --config_file cosmos_policy/config/config.py \
    --use_wrist_image True --num_wrist_images 1 --use_proprio True --normalize_proprio True --unnormalize_actions True \
    --dataset_stats_path $HF/robocasa_dataset_statistics.json --t5_text_embeddings_path $HF/robocasa_t5_embeddings.pkl \
    --trained_with_image_aug True --chunk_size 32 --num_open_loop_steps 16 --task_name $t --num_trials_per_task 5 --run_id_note wam_trial \
    --local_log_dir "$REPO/logs/robocasa_trial/" --seed 195 --randomize_seed False --deterministic True --use_variance_scale False \
    --use_jpeg_compression True --flip_images True --num_denoising_steps_action 5 --num_denoising_steps_future_state 1 \
    --num_denoising_steps_value 1 --data_collection False &
  p=$!; peak=0
  while kill -0 $p 2>/dev/null; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${m:-0}" -gt "$peak" ] && peak=$m; sleep 5; done
  wait $p; say "$t: exit code $?, $((SECONDS - s)) s including loading, GPU memory up to $peak MiB"
done
say "TRIAL DONE"
