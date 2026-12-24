"""Episodes for RoboCasa: 24 tasks x 5 test scenes x 3 = 360 (one fit and two evaluation episodes per task and scene). CPU only, no model.

An episode is defined by its environment seed. Seeds are tried in a fixed order; a seed is passed over only if
  - the instruction has no stored text embedding (computing one needs an 11B text model), or
  - the task is already solved after the 10 idle steps, or
  - the scene cannot be built.
Neither the policy nor any success of it plays a role. Resumable: rows already in the output are kept.

    cd ~/wam-accel-work/cosmos-policy-robocasa && CUDA_VISIBLE_DEVICES="" uv run --extra cu128 --group robocasa --python 3.10 \
        python /mnt/c/Users/Michael/WAM/scripts/make_robocasa_manifest.py [--check 6]
--check N builds N accepted episodes a second time and compares instruction and simulator state.
"""
import argparse
import csv
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REPO / "prereg" / "robocasa_manifest.csv"))
ap.add_argument("--per-scene", type=int, default=3)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--check", type=int, default=0)
A = ap.parse_args()
sys.argv = [sys.argv[0].replace("libero", "")]
import robosuite  # noqa: E402
from cosmos_policy.experiments.robot.cosmos_utils import resolve_path  # noqa: E402
from cosmos_policy.experiments.robot.robocasa.run_robocasa_eval import CONTROLLER_CONFIGS_PATH, TASK_MAX_STEPS, PolicyEvalConfig  # noqa: E402

HF, SCENES, TRIES = "nvidia/Cosmos-Policy-RoboCasa-Predict2-2B", ((1, 1), (2, 2), (4, 4), (6, 9), (7, 10)), 20
if not Path(CONTROLLER_CONFIGS_PATH).exists():
    sys.exit("run this from inside the RoboCasa checkout of cosmos-policy")


class CpuUnpickler(pickle.Unpickler):
    """the stored embeddings may be GPU tensors; only their keys are needed"""
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            import io
            import torch
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


KNOWN = set(CpuUnpickler(open(resolve_path(f"{HF}/robocasa_t5_embeddings.pkl"), "rb")).load())
CTRL = pickle.load(open(CONTROLLER_CONFIGS_PATH, "rb"))
cfg = PolicyEvalConfig()
print(f"{len(KNOWN)} stored instructions, {len(TASK_MAX_STEPS)} tasks", flush=True)


def build(task, scene, seed):
    """same arguments as create_robocasa_env, without cameras"""
    random.seed(seed % 2 ** 31), np.random.seed(seed % 2 ** 31)
    env = robosuite.make(env_name=task, robots=cfg.robots, controller_configs=CTRL, has_renderer=False, has_offscreen_renderer=False, ignore_done=True,
                         use_object_obs=True, use_camera_obs=False, seed=seed, obj_instance_split=cfg.obj_instance_split, generative_textures=None,
                         randomize_cameras=False, layout_and_style_ids=(SCENES[scene],), translucent_robot=False)
    try:
        env.reset()
        lang, state = env.get_ep_meta()["lang"], np.array(env.sim.data.qpos)
        for _ in range(10):
            env.step(np.zeros(env.action_spec[0].shape))
        return lang, bool(env._check_success()), state
    finally:
        env.close()


FIELDS = ["rollout_id", "task_id", "task", "scene", "perturbation", "env_seed", "noise_seed", "split", "lang"]
out = Path(A.out)
rows = list(csv.DictReader(open(out))) if out.exists() else []
have, t0, new, skipped = {r["rollout_id"] for r in rows}, time.time(), 0, 0
slots = [(k, s, t, task) for k in range(A.per_scene) for s in range(len(SCENES)) for t, task in enumerate(TASK_MAX_STEPS)]
for k, s, t, task in slots[: A.limit]:
    rid = f"r{t:02d}_s{s}_{k}"
    if rid in have:
        continue
    for i in range(TRIES):
        seed = 3_000_000 + 10_000 * t + 1_000 * s + 100 * k + i
        try:
            lang, solved, _ = build(task, s, seed)
            why = "already solved" if solved else "" if lang in KNOWN else f"instruction not stored: {lang}"
        except Exception as e:
            why = f"scene not built: {type(e).__name__}: {str(e)[:120]}"
        if not why:
            break
        skipped += 1
        print(f"   {rid} {task}: seed {seed} passed over ({why})", flush=True)
    else:
        sys.exit(f"{rid} {task}: no usable seed in {TRIES} tries")
    row = dict(rollout_id=rid, task_id=t, task=task, scene=s, perturbation="none", env_seed=seed, noise_seed=60_000_000 + 10_000 * t + 1_000 * s + k,
               split="fit" if k == 0 else "eval", lang=lang)
    first = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if first:
            w.writeheader()
        w.writerow(row)
    rows.append(row)
    new += 1
    if new % 10 == 0 or new == 1:
        print(f"{len(rows)}/{len(slots)} episodes, {skipped} seeds passed over, {(time.time() - t0) / new:.0f} s each", flush=True)
bad = 0
for r in rows[:: max(1, len(rows) // A.check)][: A.check] if A.check else []:
    a, b = (build(r["task"], int(r["scene"]), int(r["env_seed"])) for _ in range(2))
    same = a[0] == b[0] == r["lang"] and a[2].shape == b[2].shape and np.allclose(a[2], b[2])
    bad += not same
    print(f"repeat {r['rollout_id']} {r['task']}: {'identical' if same else 'DIFFERENT'}", flush=True)
print(f"MANIFEST {'COMPLETE' if len(rows) == len(slots) else 'PARTIAL'}: {len(rows)} episodes, {skipped} seeds passed over in this run" + (f", {bad} repeats DIFFERENT" if bad else ""))
