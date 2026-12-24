"""RoboCasa rollouts with the same recordings as runner/rollout.py (LIBERO), so that the same analysis reads them.

Run from inside the RoboCasa checkout (scripts/robocasa_install.sh):
    cd ~/wam-accel-work/cosmos-policy-robocasa
    HF_HUB_DISABLE_XET=1 MUJOCO_GL=egl uv run --extra cu128 --group robocasa --python 3.10 \
        python /mnt/c/Users/Michael/WAM/runner/rollout_robocasa.py --setting A0 --limit 2

The episode loop follows cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py: a new environment per episode, 10 idle steps, the task's own
step limit, 32 actions predicted and 16 executed per query, seven arm values plus a fixed value for the mobile base.
Differences: environment seed, scene and sampling seed come from the manifest, so every setting sees the same episodes.

Differences to the LIBERO recordings
    future_lag = 2   the imagined view lies 32 steps ahead but the model is queried every 16 steps: query c imagines what is seen at query c + 2
    three cameras    latents are stored in the order wrist, left, right (index 0 is the wrist camera as before)
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rollout import (  # noqa: E402
    DEFAULT_STEPS, QUANTIZED, REPO, FeatureHook, StepCache, add_noise, camera_delta, fake_quantize_weights_, git_commit, low_res, object_positions,
    perturbation_for, skip_blocks_)

HF = "nvidia/Cosmos-Policy-RoboCasa-Predict2-2B"
NUM_STEPS_WAIT, CHUNK, OPEN_LOOP = 10, 32, 16
CAMS = ("robot0_agentview_left", "robot0_agentview_right")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=[s for s in DEFAULT_STEPS if s != "A6"])
    ap.add_argument("--manifest", default=str(REPO / "prereg" / "robocasa_manifest.csv"))
    ap.add_argument("--tag", default="rc_dev")
    ap.add_argument("--out-root", default=os.path.expanduser("~/wam-accel-work/runs"))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--quant-bits", type=int, default=8)
    ap.add_argument("--skip-blocks", type=int, default=None)
    ap.add_argument("--image-res", type=int, default=None)
    ap.add_argument("--cache-blocks", type=int, default=None)
    ap.add_argument("--cache-steps", default="2,4")
    ap.add_argument("--camera-shift", type=float, default=0.0, help="only for manifest rows with perturbation = camera; both outer cameras")
    ap.add_argument("--noise-std", type=float, default=0.0)
    ap.add_argument("--noise-seed-offset", type=int, default=0)
    ap.add_argument("--extra-sample", action="store_true", help="second action sample per query (almost doubles the model time)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1)
    return ap.parse_args()


def shift_cameras(env, delta):
    if not np.any(delta):
        return
    m = env.sim.model
    for name in CAMS:
        i = m.camera_name2id(name)
        m.cam_pos[i] = m.cam_pos[i] + delta
    env.sim.forward()


def arr(xs, dtype):
    try:
        return np.asarray(xs, dtype)
    except Exception:
        return np.zeros((0,), dtype)


def main():
    args = parse_args()
    steps = args.steps if args.steps is not None else DEFAULT_STEPS[args.setting]
    out = Path(args.out_root) / args.tag
    for d in ("arrays", "videos"):
        (out / d).mkdir(parents=True, exist_ok=True)
    jsonl, done = out / "rollouts.jsonl", set()
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["rollout_id"], r["setting"]))
    todo = [r for r in list(csv.DictReader(open(args.manifest)))[:: args.stride] if (r["rollout_id"], args.setting) not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"[runner] robocasa setting={args.setting} steps={steps} todo={len(todo)} already_done={len(done)} out={out}", flush=True)
    if not todo:
        return
    run_cfg = dict(setting=args.setting, steps=steps, quant_bits=args.quant_bits if args.setting in QUANTIZED else None, camera_shift=args.camera_shift,
                   noise_std=args.noise_std, extra_sample=args.extra_sample, checkpoint=HF, suite="robocasa", noise_seed_offset=args.noise_seed_offset)
    commit = git_commit()

    os.environ["DETERMINISTIC"] = "True"
    if "libero" in " ".join(sys.argv).lower():  # cosmos_policy/constants.py picks the robot from the words of the command line
        raise SystemExit("the word 'libero' must not appear in the command line: the model code would use the wrong action format")
    import imageio
    import torch
    from cosmos_policy.constants import ACTION_DIM, NUM_ACTIONS_CHUNK
    from cosmos_policy.experiments.robot import cosmos_utils as CU
    from cosmos_policy.experiments.robot.robocasa.run_robocasa_eval import TASK_MAX_STEPS, PolicyEvalConfig, create_robocasa_env, prepare_observation
    from cosmos_policy.utils.utils import set_seed_everywhere
    if (NUM_ACTIONS_CHUNK, ACTION_DIM) != (CHUNK, 7):
        raise SystemExit(f"model code is set up for {NUM_ACTIONS_CHUNK} x {ACTION_DIM} actions, expected {CHUNK} x 7")

    cfg = PolicyEvalConfig(
        config="cosmos_predict2_2b_480p_robocasa_50_demos_per_task__inference", ckpt_path=HF, config_file="cosmos_policy/config/config.py",
        use_wrist_image=True, num_wrist_images=1, use_proprio=True, normalize_proprio=True, unnormalize_actions=True,
        dataset_stats_path=f"{HF}/robocasa_dataset_statistics.json", t5_text_embeddings_path=f"{HF}/robocasa_t5_embeddings.pkl",
        trained_with_image_aug=True, chunk_size=CHUNK, num_open_loop_steps=OPEN_LOOP, seed=195, randomize_seed=False, deterministic=True,
        use_variance_scale=False, use_jpeg_compression=True, flip_images=True, num_denoising_steps_action=steps,
        num_denoising_steps_future_state=1, num_denoising_steps_value=1, data_collection=False)
    set_seed_everywhere(cfg.seed)
    CU.init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    known = CU.t5_text_embeddings_cache
    if not known:
        raise SystemExit("the stored text embeddings could not be loaded")
    stats = CU.load_dataset_stats(cfg.dataset_stats_path)
    model, _ = CU.get_model(cfg)

    if args.setting in QUANTIZED:
        run_cfg["quantized_layers"], run_cfg["quantized_params"] = fake_quantize_weights_(model.net, args.quant_bits)
        print(f"[runner] quantized {run_cfg['quantized_layers']} weight matrices to {args.quant_bits} bits")
    img_res = (args.image_res or 96) if args.setting == "A5" else 0
    if img_res:
        run_cfg["image_res"] = img_res
        print(f"[runner] camera images reduced to {img_res} px before the model (then scaled back)")
    if args.setting == "A4":
        run_cfg["skipped_blocks"] = skip_blocks_(model.net, args.skip_blocks if args.skip_blocks is not None else 4)
    cache = None
    if args.setting == "A7":
        reuse = [int(x) for x in str(args.cache_steps).split(",") if x.strip()]
        if any(r <= 0 or r >= steps for r in reuse):
            raise SystemExit(f"--cache-steps must lie strictly between the first and last of {steps} denoising steps (0-based)")
        cache = StepCache(model.net, args.cache_blocks if args.cache_blocks is not None else 21, reuse)
        run_cfg["cached_blocks"], run_cfg["cache_steps"] = cache.idx, sorted(cache.reuse_steps)
        print(f"[runner] caching {len(cache.idx)} of {len(model.net.blocks)} blocks on denoising steps {sorted(cache.reuse_steps)}")
    cfg_hash = hashlib.sha256(json.dumps(run_cfg, sort_keys=True).encode()).hexdigest()[:16]
    hook, cache_reported, layout_reported = FeatureHook(model), False, False
    print(f"[runner] feature hook: {hook.where}", flush=True)
    gpu = torch.cuda.is_available()

    n_done, n_succ, t_start = 0, 0, time.time()
    for row in todo:
        rid, task = row["rollout_id"], row["task"]
        env_seed, noise_seed = int(row["env_seed"]), (int(row["noise_seed"]) + args.noise_seed_offset) % (2 ** 31)
        cam_shift, noise_std = perturbation_for(row, args.camera_shift, args.noise_std)
        ep_t0 = time.time()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        rec = {k: [] for k in ("value", "actions", "action_pair_var", "pred_latent", "obs_latent", "features", "query_time", "query_t", "eef_pos", "gripper_qpos",
                               "gripper_cmd", "obj_pos")}
        env, obj_names, frames, success, error, lang, at_start, warned = None, [], [], False, None, None, None, set()
        max_steps = TASK_MAX_STEPS[task]
        try:
            cfg.task_name = task
            set_seed_everywhere(env_seed % (2 ** 31))
            env, _ = create_robocasa_env(cfg, seed=env_seed, episode_idx=10 * int(row["scene"]))
            env.reset()   # exactly once: every reset draws a new scene
            lang = env.get_ep_meta()["lang"]
            if row.get("lang") and lang != row["lang"]:
                raise RuntimeError(f"not the episode of the manifest: '{lang}' instead of '{row['lang']}'")
            if lang not in known:
                raise RuntimeError(f"no stored text embedding for '{lang}'")
            shift_cameras(env, camera_delta(env_seed, cam_shift))
            for _ in range(NUM_STEPS_WAIT):
                obs, _, _, _ = env.step(np.zeros(env.action_spec[0].shape))
            at_start = bool(env._check_success())
            queue = deque()
            for t in range(max_steps):
                if not queue:
                    set_seed_everywhere(0)
                    observation = prepare_observation(obs, cfg.flip_images)
                    for i, k in enumerate(("primary_image", "secondary_image", "wrist_image")):
                        observation[k] = add_noise(low_res(observation[k], img_res), noise_std, env_seed, t, i)
                    if cache is not None:
                        cache.reset()
                    hook.enabled, hook.last, q0 = True, None, time.time()
                    ret = CU.get_action(cfg, model, stats, observation, lang, seed=noise_seed, randomize_seed=False, num_denoising_steps_action=steps,
                                        generate_future_state_and_value_in_parallel=True)
                    rec["query_time"].append(time.time() - q0)
                    hook.enabled = False
                    if cache is not None and not cache_reported:
                        cache_reported = True
                        print(f"[runner] cache self-check: {cache.calls} network calls, {cache.reused} block evaluations reused "
                              f"(expected {len(cache.idx) * len(cache.reuse_steps)})", flush=True)
                        if cache.reused == 0:
                            raise SystemExit("cache reused nothing: the setting would be identical to A0")
                    L = ret["latent_indices"]
                    fut = [L["future_wrist_image_latent_idx"], L["future_image_latent_idx"], L["future_image2_latent_idx"]]
                    cur = [i - 5 for i in fut]   # 1-4 current state, 5 action, 6-9 future state in the same order
                    gen, clean = ret["generated_latent"][0].float(), ret["orig_clean_latent_frames"][0].float()
                    if not layout_reported:
                        layout_reported = True
                        print(f"[runner] latent frames: current {cur}, future {fut}, sequence of {gen.shape[1]}", flush=True)
                        if fut != [7, 8, 9] or gen.shape[1] != 11:
                            raise SystemExit("unexpected order of the latent frames")
                    rec["pred_latent"].append(gen[:, fut].cpu().numpy().astype(np.float16))
                    rec["obs_latent"].append(clean[:, cur].cpu().numpy().astype(np.float16))
                    actions = np.asarray(ret["actions"], np.float32)
                    rec["query_t"].append(t), rec["actions"].append(actions), rec["value"].append(float(ret["value_prediction"])), rec["features"].append(hook.last)
                    if args.extra_sample:
                        if cache is not None:
                            cache.reset()
                        r2 = CU.get_action(cfg, model, stats, observation, lang, seed=noise_seed + 1, randomize_seed=False, num_denoising_steps_action=steps,
                                           generate_future_state_and_value_in_parallel=False)
                        rec["action_pair_var"].append(float(np.mean((actions - np.asarray(r2["actions"], np.float32)) ** 2) / 2.0))
                    queue.extend(ret["actions"][:OPEN_LOOP])
                a = np.asarray(queue.popleft())
                if t % 4 == 0 and not args.no_video:
                    frames.append(np.ascontiguousarray(np.flipud(obs[CAMS[0] + "_image"])))
                rec["gripper_cmd"].append(float(a[6]))
                try:
                    obj_names, pos = object_positions(obs)
                    rec["obj_pos"].append(pos)
                    rec["eef_pos"].append(np.asarray(obs["robot0_eef_pos"], np.float32)), rec["gripper_qpos"].append(np.asarray(obs["robot0_gripper_qpos"], np.float32))
                except Exception as e:
                    if "state" not in warned:
                        warned.add("state")
                        print(f"[runner] WARNING per-step state not recorded: {e}")
                if a.shape[-1] == 7 and env.action_dim == 12:
                    a = np.concatenate([a, [0.0, 0.0, 0.0, 0.0, -1.0]])
                obs, _, _, _ = env.step(a)
                if env._check_success():
                    success = True
                    break
        except Exception as e:
            error = f"{e}\n{traceback.format_exc()}"
            print(f"[runner] episode error in {rid}: {error}", flush=True)
        finally:
            try:
                env.close()
            except Exception:
                pass

        n, lag = len(rec["value"]), CHUNK // OPEN_LOOP
        if error is not None:   # never written as a failed episode: it is tried again at the next start
            print(f"[runner] {rid} NOT recorded because of the error above", flush=True)
            continue
        feats = [f for f in rec["features"] if f is not None]
        arrays = dict(value=arr(rec["value"], np.float32), actions=arr(rec["actions"], np.float32), action_pair_var=arr(rec["action_pair_var"], np.float32),
                      pred_latent=arr(rec["pred_latent"], np.float16), obs_latent=arr(rec["obs_latent"], np.float16),
                      features=arr(feats, np.float32) if len(feats) == n else np.zeros((0,), np.float32), query_time=arr(rec["query_time"], np.float32),
                      query_t=arr(rec["query_t"], np.int32), eef_pos=arr(rec["eef_pos"], np.float32), gripper_qpos=arr(rec["gripper_qpos"], np.float32),
                      gripper_cmd=arr(rec["gripper_cmd"], np.float32), obj_pos=arr(rec["obj_pos"], np.float32), obj_names=np.asarray(obj_names))
        np.savez_compressed(out / "arrays" / f"{rid}__{args.setting}.npz", **arrays)
        if frames:
            try:
                imageio.mimwrite(out / "videos" / f"{rid}__{args.setting}.mp4", frames, fps=5)
            except Exception as e:
                print(f"[runner] video not saved: {e}")
        P, O = arrays["pred_latent"].astype(np.float32), arrays["obs_latent"].astype(np.float32)
        md = [float(np.sqrt(np.mean((P[c] - O[c + lag]) ** 2))) for c in range(n - lag)]
        line = dict(
            rollout_id=rid, setting=args.setting, task_id=int(row["task_id"]), task=lang, task_name=task, scene=int(row["scene"]), perturbation=row["perturbation"],
            env_seed=env_seed, noise_seed=noise_seed, split=row["split"], success=bool(success), success_before_start=at_start, error=False, first_chunk_only=False,
            n_steps=len(rec["gripper_cmd"]), n_chunks=n, max_steps=max_steps, future_lag=lag, chunk_value=[round(v, 5) for v in rec["value"]],
            chunk_md=[round(v, 5) for v in md], chunk_action_var=[round(v, 7) for v in rec["action_pair_var"]], has_features=len(feats) == n and n > 0,
            latency_s_per_query=float(np.mean(rec["query_time"])), episode_seconds=round(time.time() - ep_t0, 1),
            peak_mem_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if gpu else None, camera_shift=cam_shift, noise_std=noise_std, steps=steps,
            quant_bits=run_cfg["quant_bits"], goal={}, noise_seed_offset=args.noise_seed_offset, suite="robocasa", git_commit=commit, config_sha256=cfg_hash,
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        with open(jsonl, "a") as f:
            f.write(json.dumps(line) + "\n")
        n_done, n_succ = n_done + 1, n_succ + int(success)
        print(f"[runner] {n_done}/{len(todo)} {rid} {task} success={success} chunks={n} {line['episode_seconds']}s | so far {n_succ}/{n_done} | "
              f"eta {(time.time() - t_start) / n_done * (len(todo) - n_done) / 60:.0f} min", flush=True)
    print(f"[runner] finished setting={args.setting}: {n_succ}/{n_done} successes")


if __name__ == "__main__":
    sys.exit(main())
