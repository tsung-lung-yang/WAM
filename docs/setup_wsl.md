# Environment setup on WSL2 (verified 2026-12-17)

Machine: RTX 4080 Laptop GPU (12282 MiB), driver 592.82, Ubuntu 24.04 on WSL2.
Code: `nvlabs/cosmos-policy` @ `18a2accadf4e7a3531e56754102af5a24d2316da`, cloned to `~/wam-accel-work/cosmos-policy`.
The official route is Docker; the steps below run it directly in WSL instead.

1. System packages and uv
   ```bash
   sudo apt-get update && sudo apt-get install -y build-essential cmake ffmpeg libgl1 libegl1-mesa-dev libgl1-mesa-dri libglib2.0-0
   curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
   ```
2. Python dependencies (about 20 minutes)
   ```bash
   cd ~/wam-accel-work/cosmos-policy && uv sync --extra cu128 --group libero --python 3.10
   ```
3. Register the venv's NVIDIA libraries with the system loader. Without this,
   `transformer_engine` fails at import with `ldconfig -p | grep 'libnvrtc'` exit status 1.
   ```bash
   ls -d ~/wam-accel-work/cosmos-policy/.venv/lib/python3.10/site-packages/nvidia/*/lib | sudo tee /etc/ld.so.conf.d/cosmos-policy-nvidia.conf
   sudo ldconfig
   ```
4. Hugging Face access. `nvidia/Cosmos-Predict2-2B-Video2World` is gated: accept the
   licence on its model page with the same account as `hf auth whoami`, otherwise the
   config import fails with `GatedRepoError 403`.
5. Always set `HF_HUB_DISABLE_XET=1` for downloads (the default transfer stalled on this machine)
   and `MUJOCO_GL=egl` for rendering (works on this machine).

Downloads on first run, all cached under `~/.cache/huggingface`:
policy checkpoint 3.91 GB, base model 3.91 GB, ALOHA checkpoint 3.91 GB (pulled by the
config import, unused), tokenizer 508 MB.

Harmless noise: `EGLError ... eglDestroyContext` tracebacks at interpreter exit.
