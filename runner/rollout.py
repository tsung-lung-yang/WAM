"""Run manifest rollouts for one inference setting and record everything needed offline.

Run from inside the cosmos-policy checkout so its environment is used:

    cd ~/wam-accel-work/cosmos-policy
    HF_HUB_DISABLE_XET=1 MUJOCO_GL=egl uv run --extra cu128 --group libero --python 3.10 \
        python /mnt/c/Users/Michael/WAM/runner/rollout.py --setting A0 --limit 2

Settings
    A0  official defaults (5 denoising steps)
    A1  reduced denoising steps (default 1)
    A2  simulated weight quantization of the DiT (default 8-bit), 5 steps
    A3  A1 + A2
    A4  block skipping: N transformer blocks of the DiT are bypassed (default 4), 5 steps

Outputs in --out (default ~/wam-accel-work/runs/<tag>/):
    rollouts.jsonl                 one line per finished rollout (resume key: rollout_id + setting)
    arrays/<id>__<setting>.npz     per-chunk and per-step arrays
    videos/<id>__<setting>.mp4     third-person video (as seen by the policy, incl. perturbation)
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
HF = "nvidia/Cosmos-Policy-LIBERO-Predict2-2B"
DEFAULT_STEPS = {"A0": 5, "A1": 1, "A2": 5, "A3": 1, "A4": 5, "A5": 5, "A6": 5, "A7": 5}
QUANTIZED = {"A2", "A3"}
NUM_STEPS_WAIT = 10
# latent sequence: 0 blank, 1 proprio, 2 wrist, 3 primary, 4 action, 5 fut proprio, 6 fut wrist, 7 fut primary, 8 value
CUR_WRIST, CUR_PRIMARY, FUT_WRIST, FUT_PRIMARY = 2, 3, 6, 7


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=list(DEFAULT_STEPS))
    ap.add_argument("--manifest", default=str(REPO / "prereg" / "manifest.csv"))
    ap.add_argument("--tag", default="dev", help="run name; outputs go to <out-root>/<tag>")
    ap.add_argument("--out-root", default=os.path.expanduser("~/wam-accel-work/runs"))
    ap.add_argument("--steps", type=int, default=None, help="denoising steps (default by setting)")
    ap.add_argument("--quant-bits", type=int, default=8)
    ap.add_argument("--skip-blocks", type=int, default=None, help="number of DiT blocks to bypass (A4; default 4)")
    ap.add_argument("--camera-shift", type=float, default=0.0, help="agentview camera shift in metres")
    ap.add_argument("--noise-std", type=float, default=0.0, help="image Gaussian noise std on 0-255 scale")
    ap.add_argument("--limit", type=int, default=None, help="run at most N not-yet-done rollouts")
    ap.add_argument("--stride", type=int, default=1, help="take every k-th manifest row (spreads tasks)")
    ap.add_argument("--split", default=None, choices=["fit", "eval"])
    ap.add_argument("--no-extra-sample", action="store_true", help="skip the second action sample (M-A)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--image-res", type=int, default=None, help="A5: shrink both camera images to this many pixels per side")
    ap.add_argument("--cache-blocks", type=int, default=None, help="A7: number of transformer blocks that reuse their previous-step output")
    ap.add_argument("--cache-steps", default="1,3", help="A7: 0-based denoising steps on which cached blocks are not re-evaluated")
    ap.add_argument("--steerquant", default=None, help="A6: path to a SteerQuant calibration checkpoint (steerquant_w4a8.pt / _w4a4.pt)")
    ap.add_argument("--steerquant-repo", default="~/wam-accel-work/Steerquant", help="A6: clone of github.com/CathyyW/Steerquant")
    ap.add_argument("--sq-backend", default="reference", choices=["reference", "cutlass"],
                    help="A6: 'reference' = pure PyTorch fake-quant (same numbers, no speed-up, no compiled kernels needed)")
    ap.add_argument("--suite", default="libero_10", choices=["libero_10", "libero_goal", "libero_spatial", "libero_object"],
                    help="LIBERO task suite (the checkpoint is a single policy for all four)")
    ap.add_argument("--reset-fix", type=int, default=0, choices=[0, 1, 2],
                    help="0: as in the exploration runs (the first observation of an episode can depend on which episodes ran "
                         "before it in the same process). 1: re-seed the environment and the global generators before every "
                         "reset. 2: as 1, and build a new environment for every episode.")
    ap.add_argument("--noise-seed-offset", type=int, default=0,
                    help="added to every manifest noise seed (an A0 run with another offset measures run-to-run variation)")
    ap.add_argument("--first-chunk-only", action="store_true",
                    help="stop each rollout after its first model query (cheap treatment check)")
    return ap.parse_args()


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def perturbation_for(row, camera_shift, noise_std):
    """Each manifest row carries one perturbation type; the other one is off."""
    kind = row["perturbation"]
    return (camera_shift if kind == "camera" else 0.0, noise_std if kind == "sensor_noise" else 0.0)


def camera_delta(env_seed, magnitude):
    v = np.random.default_rng(int(env_seed)).normal(size=3)
    return magnitude * v / np.linalg.norm(v)


def low_res(img, res):
    """Simulated cheaper camera input: shrink the image to res x res, then scale it back to its original size."""
    if not res:
        return img
    img = np.asarray(img)
    h, w = img.shape[:2]
    try:
        from PIL import Image
        small = Image.fromarray(img).resize((res, res), Image.BILINEAR)
        return np.ascontiguousarray(np.asarray(small.resize((w, h), Image.BILINEAR), dtype=img.dtype))
    except Exception:
        ys, xs = (np.arange(res) * h / res).astype(int), (np.arange(res) * w / res).astype(int)
        small = img[ys][:, xs]
        return np.ascontiguousarray(small[(np.arange(h) * res / h).astype(int)][:, (np.arange(w) * res / w).astype(int)])


def add_noise(img, std, env_seed, t, cam):
    if std <= 0:
        return np.ascontiguousarray(img)
    rng = np.random.default_rng([int(env_seed), int(t), cam])
    out = img.astype(np.float32) + rng.normal(0.0, std, size=img.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def fake_quantize_weights_(net, bits):
    """Simulated post-training quantization: symmetric per-output-channel uniform
    quantization of every 2-D weight matrix in the DiT, written back in place."""
    import torch

    qmax = 2 ** (bits - 1) - 1
    n_layers, n_params = 0, 0
    with torch.no_grad():
        for _, m in net.named_modules():
            w = getattr(m, "weight", None)
            if isinstance(w, torch.nn.Parameter) and w.dim() == 2:
                wf = w.data.float()
                scale = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
                w.data.copy_((torch.round(wf / scale).clamp(-qmax - 1, qmax) * scale).to(w.dtype))
                n_layers += 1
                n_params += w.numel()
    return n_layers, n_params


def skip_blocks_(net, n):
    """Depth pruning without retraining: bypass n transformer blocks, evenly spread over the middle of the
    stack. The first and last three blocks and the probe block (middle) are never bypassed."""
    blocks = net.blocks
    L = len(blocks)
    cand = [i for i in range(3, L - 3) if i != L // 2]
    idx = sorted({cand[int(round(j))] for j in np.linspace(0, len(cand) - 1, n)}) if n > 0 else []
    for i in idx:
        blocks[i].forward = lambda x, *a, **k: x
    return idx


class StepCache:
    """Step-to-step block caching (training-free): on some denoising steps, selected transformer blocks are not
    evaluated; the change they produced on the previous evaluated step (output minus input) is added instead.
    A simplified form of the residual / block caching used for diffusion transformers and diffusion action heads.
    The same block positions as depth pruning are eligible (never the first/last three or the probe block).
    The step index is counted from network calls and reset by the runner before every policy query."""

    def __init__(self, net, n_blocks, reuse_steps):
        self.blocks = net.blocks
        L = len(self.blocks)
        cand = [i for i in range(3, L - 3) if i != L // 2]
        n_blocks = max(0, min(int(n_blocks), len(cand)))
        self.idx = sorted({cand[int(round(j))] for j in np.linspace(0, len(cand) - 1, n_blocks)}) if n_blocks else []
        self.reuse_steps = set(int(x) for x in reuse_steps)
        self.step, self.delta, self.reused, self.calls = -1, {}, 0, 0
        net.register_forward_pre_hook(self._next_step)
        for i in self.idx:
            self.blocks[i].forward = self._wrap(i, self.blocks[i].forward)

    def _next_step(self, module, inputs):
        self.step += 1
        self.calls += 1

    def reset(self):
        """Call before each policy query: caches never carry over between queries or between the two samples."""
        self.step, self.delta, self.reused, self.calls = -1, {}, 0, 0

    def _wrap(self, i, original):
        def forward(x, *a, **k):
            d = self.delta.get(i)
            if self.step in self.reuse_steps and d is not None and d.shape == x.shape:
                self.reused += 1
                return x + d
            out = original(x, *a, **k)
            self.delta[i] = (out - x).detach()
            return out
        return forward


class FeatureHook:
    """Mean-pooled output of the middle DiT block at the last denoising step of the main query."""

    def __init__(self, model):
        self.enabled, self.last, self.handle, self.where = False, None, None, None
        blocks = getattr(getattr(model, "net", None), "blocks", None)
        try:
            if blocks is not None and len(blocks) > 0:
                idx = len(blocks) // 2
                block = blocks[str(idx)] if hasattr(blocks, "keys") else blocks[idx]
                self.handle = block.register_forward_hook(self._hook)
                self.where = f"net.blocks[{idx}] of {len(blocks)}"
        except Exception as e:  # features are optional; never break a rollout for them
            print(f"[runner] feature hook not installed: {e}")

    def _hook(self, module, inputs, output):
        if not self.enabled:
            return
        try:
            out = output[0] if isinstance(output, (tuple, list)) else output
            x = out.detach().float()
            self.last = x.mean(dim=tuple(range(1, x.dim() - 1)))[0].cpu().numpy() if x.dim() > 2 else x[0].cpu().numpy()
        except Exception:
            self.last = None


def get_sim(env):
    inner = getattr(env, "env", env)
    return inner.sim


def apply_camera_shift(env, base_pos, delta):
    sim = get_sim(env)
    cam_id = sim.model.camera_name2id("agentview")
    if base_pos is None:
        base_pos = sim.model.cam_pos[cam_id].copy()
    sim.model.cam_pos[cam_id] = base_pos + delta
    sim.forward()
    return base_pos


def object_positions(obs):
    names = sorted(k for k in obs if k.endswith("_pos") and not k.startswith("robot0"))
    return names, np.stack([np.asarray(obs[k], dtype=np.float32) for k in names]) if names else np.zeros((0, 3), np.float32)


def goal_info(env):
    """Best-effort goal description and per-predicate truth values from the LIBERO env."""
    info = {}
    inner = getattr(env, "env", env)
    try:
        goal = inner.parsed_problem["goal_state"]
        info["goal_state"] = [list(map(str, g)) for g in goal]
        info["goal_satisfied"] = [bool(inner._eval_predicate(g)) for g in goal]
    except Exception as e:
        info["goal_error"] = str(e)
    try:
        info["obj_of_interest"] = list(map(str, inner.obj_of_interest))
    except Exception:
        pass
    return info


def main():
    args = parse_args()
    steps = args.steps if args.steps is not None else DEFAULT_STEPS[args.setting]
    out = Path(args.out_root) / args.tag
    (out / "arrays").mkdir(parents=True, exist_ok=True)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    jsonl = out / "rollouts.jsonl"

    done = set()
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["rollout_id"], r["setting"]))

    rows = list(csv.DictReader(open(args.manifest)))[:: args.stride]
    if args.split:
        rows = [r for r in rows if r["split"] == args.split]
    todo = [r for r in rows if (r["rollout_id"], args.setting) not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"[runner] setting={args.setting} steps={steps} todo={len(todo)} already_done={len(done)} out={out}")
    if not todo:
        return

    run_cfg = dict(setting=args.setting, steps=steps, quant_bits=args.quant_bits if args.setting in QUANTIZED else None,
                   camera_shift=args.camera_shift, noise_std=args.noise_std,
                   extra_sample=not args.no_extra_sample, checkpoint=HF)
    if args.steerquant:  # added only for A6 so that the hash of the other settings does not change
        run_cfg["steerquant"] = os.path.basename(args.steerquant)
    if args.reset_fix or args.noise_seed_offset:  # only when used, so hashes of the exploration runs do not change
        run_cfg["reset_fix"], run_cfg["noise_seed_offset"] = args.reset_fix, args.noise_seed_offset
    if args.suite != "libero_10":
        run_cfg["suite"] = args.suite
    cfg_hash = hashlib.sha256(json.dumps(run_cfg, sort_keys=True).encode()).hexdigest()[:16]
    commit = git_commit()

    # Heavy imports only after argument handling
    os.environ["DETERMINISTIC"] = "True"
    import imageio
    import torch
    from libero.libero import benchmark

    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_action, get_model, init_t5_text_embeddings_cache, load_dataset_stats)
    from cosmos_policy.experiments.robot.libero.libero_utils import (
        get_libero_dummy_action, get_libero_env, get_libero_image, get_libero_wrist_image)
    from cosmos_policy.experiments.robot.libero.run_libero_eval import TASK_MAX_STEPS, PolicyEvalConfig
    from cosmos_policy.utils.utils import set_seed_everywhere

    cfg = PolicyEvalConfig(
        config="cosmos_predict2_2b_480p_libero__inference_only", ckpt_path=HF,
        config_file="cosmos_policy/config/config.py", use_wrist_image=True, use_proprio=True,
        normalize_proprio=True, unnormalize_actions=True,
        dataset_stats_path=f"{HF}/libero_dataset_statistics.json",
        t5_text_embeddings_path=f"{HF}/libero_t5_embeddings.pkl",
        trained_with_image_aug=True, chunk_size=16, num_open_loop_steps=16, task_suite_name=args.suite,
        randomize_seed=False, data_collection=False, available_gpus="0", seed=195,
        use_variance_scale=False, deterministic=True, ar_future_prediction=False, ar_value_prediction=False,
        use_jpeg_compression=True, flip_images=True, num_denoising_steps_action=steps,
        num_denoising_steps_future_state=1, num_denoising_steps_value=1)
    set_seed_everywhere(cfg.seed)
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    dataset_stats = load_dataset_stats(cfg.dataset_stats_path)
    model, _ = get_model(cfg)

    if args.setting == "A6":
        # Published 4-bit weight + activation quantization (SteerQuant, arXiv 2609.39056), applied with the authors' code.
        if not args.steerquant:
            raise SystemExit("--setting A6 needs --steerquant PATH")
        import types
        sys.path.insert(0, os.path.expanduser(args.steerquant_repo))
        from steerquant.runtime import quantize_model_for_inference
        from steerquant.wam_pipeline import WAMCalibrationCheckpoint
        sq_path = os.path.abspath(os.path.expanduser(args.steerquant))
        sq = WAMCalibrationCheckpoint.load(sq_path)
        if int(sq.num_denoise_calls) != int(steps):
            raise SystemExit(f"SteerQuant checkpoint was calibrated for {sq.num_denoise_calls} denoising calls, this run uses {steps}")
        if args.sq_backend == "cutlass":
            from steerquant.integrations.fusions import install_fusions
            install_fusions(model.net)
        n_lin_before = sum(1 for m in model.net.modules() if type(m).__name__ == "Linear")
        model = quantize_model_for_inference(model, types.SimpleNamespace(
            quantization_enabled=True, quantization_calibration_path=sq_path,
            quantization_weight_bits=sq.weight_bits, quantization_activation_bits=sq.activation_bits,
            quantization_backend=args.sq_backend, dit_cuda_graph=False))
        n_lin_after = sum(1 for m in model.net.modules() if type(m).__name__ == "Linear")
        print(f"[runner] SteerQuant W{sq.weight_bits}A{sq.activation_bits} ({args.sq_backend} backend): "
              f"{n_lin_before - n_lin_after} of {n_lin_before} Linear layers replaced; checkpoint {sq_path}")
        if n_lin_before == n_lin_after:
            raise SystemExit("SteerQuant replaced no layers: the model would be unquantized")

    if args.setting in QUANTIZED:
        n_layers, n_params = fake_quantize_weights_(model.net, args.quant_bits)
        print(f"[runner] quantized {n_layers} weight matrices ({n_params / 1e6:.1f} M params) to {args.quant_bits} bits")
        run_cfg["quantized_layers"], run_cfg["quantized_params"] = n_layers, n_params
    img_res = (args.image_res or 96) if args.setting == "A5" else 0
    if img_res:
        print(f"[runner] camera images reduced to {img_res} x {img_res} px before the model (then scaled back)")
    if args.setting == "A4":
        n_skip = args.skip_blocks if args.skip_blocks is not None else 4
        skipped = skip_blocks_(model.net, n_skip)
        print(f"[runner] bypassing {len(skipped)} of {len(model.net.blocks)} DiT blocks: {skipped}")
        run_cfg["skipped_blocks"] = skipped
    cache = None
    if args.setting == "A7":
        reuse = [int(x) for x in str(args.cache_steps).split(",") if x.strip() != ""]
        if any(r <= 0 or r >= steps for r in reuse):
            raise SystemExit(f"--cache-steps must lie strictly between the first and last of {steps} denoising steps (0-based)")
        cache = StepCache(model.net, args.cache_blocks if args.cache_blocks is not None else 14, reuse)
        print(f"[runner] caching {len(cache.idx)} of {len(model.net.blocks)} DiT blocks on denoising steps {sorted(cache.reuse_steps)} "
              f"(0-based, of {steps}): {cache.idx}")
        run_cfg["cached_blocks"], run_cfg["cache_steps"] = cache.idx, sorted(cache.reuse_steps)
        if not cache.idx:
            raise SystemExit("no block selected for caching")
    cache_reported = False
    hook = FeatureHook(model)
    print(f"[runner] feature hook: {hook.where}")

    suite = benchmark.get_benchmark_dict()[args.suite]()
    max_steps = TASK_MAX_STEPS[cfg.task_suite_name]
    by_task = {}
    for r in todo:
        by_task.setdefault(int(r["task_id"]), []).append(r)

    n_done, n_succ, t_start = 0, 0, time.time()
    for task_id, task_rows in sorted(by_task.items()):
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
        cam_base = None
        for row in task_rows:
            rid = row["rollout_id"]
            env_seed, noise_seed = int(row["env_seed"]), (int(row["noise_seed"]) + args.noise_seed_offset) % (2 ** 31)
            cam_shift, noise_std = perturbation_for(row, args.camera_shift, args.noise_std)
            ep_t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            rec = dict(value=[], actions=[], action_pair_var=[], pred_latent=[], obs_latent=[], features=[],
                       query_time=[], query_t=[], eef_pos=[], gripper_qpos=[], gripper_cmd=[], obj_pos=[])
            obj_names, frames, success, error, camera_applied, warned = [], [], False, None, False, set()
            try:
                if args.reset_fix >= 2 and row is not task_rows[0]:
                    try:
                        env.close()
                    except Exception:
                        pass
                    env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
                    cam_base = None
                if args.reset_fix >= 1:
                    # same generator state at every reset, whatever ran before in this process
                    set_seed_everywhere(0)
                    try:
                        env.seed(0)
                    except Exception as e:
                        if "seed" not in warned:
                            warned.add("seed")
                            print(f"[runner] WARNING env.seed failed: {e}")
                env.reset()
                obs = env.set_init_state(init_states[int(row["init_state_id"])])
                try:
                    cam_base = apply_camera_shift(env, cam_base, camera_delta(env_seed, cam_shift))
                    camera_applied = True
                except Exception as e:
                    camera_applied = False
                    print(f"[runner] WARNING camera shift not applied: {e}")
                queue, t = deque(maxlen=cfg.num_open_loop_steps), 0
                while t < max_steps + NUM_STEPS_WAIT:
                    set_seed_everywhere(0)
                    if t < NUM_STEPS_WAIT:
                        obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
                        t += 1
                        continue
                    if len(queue) == 0:
                        observation = {
                            "primary_image": add_noise(low_res(get_libero_image(obs, cfg.flip_images), img_res), noise_std, env_seed, t, 0),
                            "wrist_image": add_noise(low_res(get_libero_wrist_image(obs, cfg.flip_images), img_res), noise_std, env_seed, t, 1),
                            "proprio": np.concatenate((obs["robot0_gripper_qpos"], obs["robot0_eef_pos"], obs["robot0_eef_quat"])),
                        }
                        hook.enabled, hook.last = True, None
                        q0 = time.time()
                        if cache is not None:
                            cache.reset()
                        ret = get_action(cfg, model, dataset_stats, observation, task_description, seed=noise_seed,
                                         randomize_seed=False, num_denoising_steps_action=steps,
                                         generate_future_state_and_value_in_parallel=True)
                        rec["query_time"].append(time.time() - q0)
                        hook.enabled = False
                        if cache is not None and not cache_reported:
                            cache_reported = True
                            want = len(cache.idx) * len(cache.reuse_steps)
                            print(f"[runner] cache self-check, first query: {cache.calls} network calls, "
                                  f"{cache.reused} block evaluations reused (expected {want} if the query makes {steps} calls)")
                            if cache.reused == 0:
                                raise SystemExit("cache reused nothing: the setting would be identical to A0")
                        rec["query_t"].append(t)
                        actions = np.asarray(ret["actions"], dtype=np.float32)
                        rec["actions"].append(actions)
                        rec["value"].append(float(ret["value_prediction"]))
                        try:
                            gen = ret["generated_latent"][0].float()
                            clean = ret["orig_clean_latent_frames"][0].float()
                            rec["pred_latent"].append(gen[:, [FUT_WRIST, FUT_PRIMARY]].cpu().numpy().astype(np.float16))
                            rec["obs_latent"].append(clean[:, [CUR_WRIST, CUR_PRIMARY]].cpu().numpy().astype(np.float16))
                        except Exception as e:
                            if "latent" not in warned:
                                warned.add("latent")
                                print(f"[runner] WARNING latents not recorded: {e}")
                        rec["features"].append(hook.last)
                        if not args.no_extra_sample:
                            if cache is not None:
                                cache.reset()
                            ret2 = get_action(cfg, model, dataset_stats, observation, task_description,
                                              seed=noise_seed + 1, randomize_seed=False,
                                              num_denoising_steps_action=steps,
                                              generate_future_state_and_value_in_parallel=False)
                            a2 = np.asarray(ret2["actions"], dtype=np.float32)
                            rec["action_pair_var"].append(float(np.mean((actions - a2) ** 2) / 2.0))
                        queue.extend(ret["actions"])
                        if args.first_chunk_only:
                            break
                    action = queue.popleft()
                    if t % 4 == 0 and not args.no_video:  # 5 fps video of what the policy camera sees (no noise overlay)
                        frames.append(np.ascontiguousarray(get_libero_image(obs, cfg.flip_images)))
                    rec["gripper_cmd"].append(float(np.asarray(action)[-1]))
                    try:
                        names, pos = object_positions(obs)
                        obj_names = names
                        rec["obj_pos"].append(pos)
                        rec["eef_pos"].append(np.asarray(obs["robot0_eef_pos"], dtype=np.float32))
                        rec["gripper_qpos"].append(np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32))
                    except Exception as e:
                        if "state" not in warned:
                            warned.add("state")
                            print(f"[runner] WARNING per-step state not recorded: {e}")
                    obs, _, done, _ = env.step(np.asarray(action).tolist())
                    if done:
                        success = True
                        break
                    t += 1
            except Exception as e:
                error = f"{e}\n{traceback.format_exc()}"
                print(f"[runner] episode error in {rid}: {error}")

            n_chunks = len(rec["value"])
            feats = [f for f in rec["features"] if f is not None]
            def arr(xs, dtype):
                try:
                    return np.asarray(xs, dtype)
                except Exception:
                    return np.zeros((0,), dtype)

            arrays = dict(
                value=np.asarray(rec["value"], np.float32),
                actions=arr(rec["actions"], np.float32),
                action_pair_var=np.asarray(rec["action_pair_var"], np.float32),
                pred_latent=arr(rec["pred_latent"], np.float16),
                obs_latent=arr(rec["obs_latent"], np.float16),
                features=np.asarray(feats, np.float32) if len(feats) == n_chunks and n_chunks else np.zeros((0,), np.float32),
                query_time=np.asarray(rec["query_time"], np.float32),
                query_t=np.asarray(rec["query_t"], np.int32),
                eef_pos=arr(rec["eef_pos"], np.float32),
                gripper_qpos=arr(rec["gripper_qpos"], np.float32),
                gripper_cmd=np.asarray(rec["gripper_cmd"], np.float32),
                obj_pos=arr(rec["obj_pos"], np.float32),
                obj_names=np.asarray(obj_names),
            )
            try:
                np.savez_compressed(out / "arrays" / f"{rid}__{args.setting}.npz", **arrays)
            except Exception as e:
                print(f"[runner] WARNING arrays not saved for {rid}: {e}")
            if frames and not args.no_video:
                try:
                    imageio.mimwrite(out / "videos" / f"{rid}__{args.setting}.mp4", frames, fps=5)
                except Exception as e:
                    print(f"[runner] video not saved: {e}")

            # imagined-vs-real distance: prediction made at chunk c against the observation at chunk c+1
            md = []
            for c in range(n_chunks - 1 if len(rec["pred_latent"]) == n_chunks == len(rec["obs_latent"]) else 0):
                d = arrays["pred_latent"][c].astype(np.float32) - arrays["obs_latent"][c + 1].astype(np.float32)
                md.append(float(np.sqrt(np.mean(d ** 2))))
            line = dict(
                rollout_id=rid, setting=args.setting, task_id=task_id, task=task_description,
                perturbation=row["perturbation"], init_state_id=int(row["init_state_id"]),
                env_seed=env_seed, noise_seed=noise_seed, split=row["split"],
                success=bool(success), error=error is not None, first_chunk_only=bool(args.first_chunk_only), n_steps=len(rec["gripper_cmd"]), n_chunks=n_chunks,
                chunk_value=[round(v, 5) for v in rec["value"]], chunk_md=[round(v, 5) for v in md],
                chunk_action_var=[round(v, 7) for v in rec["action_pair_var"]],
                has_features=bool(len(feats) == n_chunks and n_chunks),
                latency_s_per_query=float(np.mean(rec["query_time"])) if rec["query_time"] else None,
                episode_seconds=round(time.time() - ep_t0, 1),
                peak_mem_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                camera_shift=cam_shift, camera_applied=bool(camera_applied), noise_std=noise_std, steps=steps,
                quant_bits=run_cfg["quant_bits"], skipped_blocks=run_cfg.get("skipped_blocks"), goal=goal_info(env),
                reset_fix=args.reset_fix, noise_seed_offset=args.noise_seed_offset, suite=args.suite,
                git_commit=commit, config_sha256=cfg_hash, finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            )
            with open(jsonl, "a") as f:
                f.write(json.dumps(line) + "\n")
            n_done += 1
            n_succ += int(success)
            rate = (time.time() - t_start) / n_done
            print(f"[runner] {n_done}/{len(todo)} {rid} success={success} chunks={n_chunks} "
                  f"{line['episode_seconds']}s | so far {n_succ}/{n_done} | eta {rate * (len(todo) - n_done) / 60:.0f} min")
        try:
            env.close()
        except Exception:
            pass
    print(f"[runner] finished setting={args.setting}: {n_succ}/{n_done} successes")


if __name__ == "__main__":
    sys.exit(main())
