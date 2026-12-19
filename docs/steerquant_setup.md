# SteerQuant on our model: setup, calibration, scout

SteerQuant (arXiv 2609.39056, code github.com/CathyyW/Steerquant) is a published 4-bit weight + activation
quantizer. It supports the checkpoint we use (`nvidia/Cosmos-Policy-LIBERO-Predict2-2B`) and pins the same
cosmos-policy commit. We use the authors' code for calibration and their pure-PyTorch `reference` backend at
run time (same numbers as their compiled kernels, no speed-up, nothing to compile).

Status when this was written (2026-12-19): the repository was read, nothing was executed. Unknown: size of the
calibration dataset, calibration time, whether calibration fits in 12 GB. Each step below can fail; stop at the
first error and keep the message.

All commands run in WSL. The GPU must be free for steps 4-6 (pause the main run).

## 1. Get the code (1 min)

    cd ~/wam-accel-work
    git clone https://github.com/CathyyW/Steerquant.git
    cd Steerquant && git log -1 --format='%H %ad' && cd ..

Nothing is installed: the code is put on PYTHONPATH and run inside the existing cosmos-policy environment.

    export SQ=~/wam-accel-work/Steerquant
    sqrun() { (cd ~/wam-accel-work/cosmos-policy && PYTHONPATH="$SQ" HF_HUB_DISABLE_XET=1 MUJOCO_GL=egl \
              uv run --extra cu128 --group libero --python 3.10 "$@"); }
    sqrun python -c "import steerquant, h5py, cosmos_policy; print('imports ok')"

## 2. Model files in the layout SteerQuant expects (copies from the Hugging Face cache; a few GB of disk)

    sqrun hf download nvidia/Cosmos-Predict2-2B-Video2World tokenizer/tokenizer.pth --local-dir $SQ/checkpoints/video
    sqrun hf download nvidia/Cosmos-Policy-LIBERO-Predict2-2B Cosmos-Policy-LIBERO-Predict2-2B.pt \
          libero_dataset_statistics.json libero_t5_embeddings.pkl --local-dir $SQ/checkpoints/policy

## 3. Calibration data (size not known in advance: watch the first lines of the download)

    sqrun hf download nvidia/LIBERO-Cosmos-Policy --repo-type dataset \
          --include 'success_only/*_regen/*.hdf5' 'success_only/dataset_statistics*.json' \
          --local-dir $SQ/data/LIBERO-Cosmos-Policy
    sqrun python -m steerquant.prepare_calibration \
          --data-dir $SQ/data/LIBERO-Cosmos-Policy/success_only --output-dir $SQ/data/calibration
    ls -la $SQ/data/calibration/libero_calibration_320.pkl

The preparation needs all four LIBERO suites (40 tasks x 8 demonstrations = 320 samples), as in the paper.

## 4. Calibrate (GPU). W4A4 first: the more aggressive of the two published settings.

    sqrun python -m steerquant.calibrate --suite libero --check-only \
          --model-dir $SQ/checkpoints/policy --tokenizer $SQ/checkpoints/video/tokenizer/tokenizer.pth \
          --calibration $SQ/data/calibration/libero_calibration_320.pkl --activation-bits 4 --output-dir $SQ/outputs/w4a4
    time sqrun python -m steerquant.calibrate --suite libero \
          --model-dir $SQ/checkpoints/policy --tokenizer $SQ/checkpoints/video/tokenizer/tokenizer.pth \
          --calibration $SQ/data/calibration/libero_calibration_320.pkl --activation-bits 4 --output-dir $SQ/outputs/w4a4

Expected output: `$SQ/outputs/w4a4/steerquant_w4a4.pt`. Then the same with `--activation-bits 8 --output-dir $SQ/outputs/w4a8`.

If it runs out of GPU memory, in this order:
1. add `--sensitivity-memory cpu` (keeps the sensitivity buffers in main memory);
2. add `--cache-layers-per-group 8` (bounds the reconstruction cache);
3. close everything else using the GPU and add `--cuda-memory-fraction 0.95`;
4. rent a 24 GB GPU for the calibration only and copy the `.pt` file back (the authors used RTX 4090s).
Interrupted calibration: add `--resume` with the same arguments.
Do not reduce `--observations` or `--action-probes` unless nothing else works: that would no longer be the published setting
(if done, it must be written down).

## 5. Scout (first model query; decides whether a full run is worth a night)

    cd /mnt/c/Users/Michael/WAM
    bash scripts/sq_scout.sh 6      # quick: loads? broken? identical to A0?
    bash scripts/sq_scout.sh 60     # the scout the rule is applied to
    python scripts/scout_table.py --only A6

The rule is printed by `scout_table.py` and was fixed before any quantized model was looked at.

## 6. Full run (one night per checkpoint), then the summary

    bash scripts/sq_full.sh w4a4
    python scripts/overview.py --runs A6_w4a4
    python scripts/phase_analysis.py --runs A6_w4a4

## What is and is not the published method here

Same: model checkpoint, cosmos-policy commit, calibration data and procedure, 5 denoising steps, chunk 16,
parallel future/value generation (their LIBERO evaluation uses it too), quantized numbers (reference backend).
Different: our episodes use a 0.165 m camera shift (the paper reports unperturbed LIBERO only); a second action
sample is drawn per query for the diversity signal; block-14 features are recorded for the probe.
