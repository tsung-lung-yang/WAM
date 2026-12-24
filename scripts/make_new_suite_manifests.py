"""Manifests for LIBERO-Object and LIBERO-Spatial. Same design as scripts/make_suite2_manifest.py, own random seeds.

prereg/{object,spatial}_manifest.csv        300 episodes: 30 of the 50 initial states per task, 10 fit / 20 eval per task
prereg/{object,spatial}_calib_manifest.csv   60 episodes: 6 of the remaining 20 per task (choice of the camera shift only)

    python scripts/make_new_suite_manifests.py
"""
import csv
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
N_TASKS, N_INIT = 10, 50
for suite, letter, seed, base in (("object", "o", 20261224, 1), ("spatial", "s", 20261225, 2)):
    rng, main, calib = random.Random(seed), [], []
    env, noise = 1_000_000 * base, 20_000_000 * base
    for task in range(N_TASKS):
        order = rng.sample(range(N_INIT), N_INIT)
        states, rest = order[:30], order[30:]
        fit = set(rng.sample(states, 10))
        row = lambda s, pre, k, split: dict(rollout_id=f"{pre}{task:02d}_camera_s{s:02d}", task_id=task, perturbation="camera", init_state_id=s,
                                            env_seed=env + k * 100_000 + 100 * task + s, noise_seed=noise + k * 1_000_000 + 1000 * task + s, split=split)
        main += [row(s, letter, 0, "fit" if s in fit else "eval") for s in states]
        calib += [row(s, "c" + letter, 1, "calib") for s in sorted(rest[:6])]
    for name, rows in ((f"{suite}_manifest.csv", main), (f"{suite}_calib_manifest.csv", calib)):
        with open(REPO / "prereg" / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows), {k: sum(r["split"] == k for r in rows) for k in sorted({r["split"] for r in rows})})
