"""Manifests for the second task suite (LIBERO-Goal), camera perturbation only.

prereg/suite2_manifest.csv        300 episodes: 30 of the 50 initial states per task, 10 fit / 20 eval per task
prereg/suite2_calib_manifest.csv   60 episodes: 6 of the remaining 20 initial states per task (shift calibration only)

    python scripts/make_suite2_manifest.py
"""
import csv
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEED, N_TASKS, N_INIT = 20261221, 10, 50
rng = random.Random(SEED)
main, calib = [], []
for task in range(N_TASKS):
    order = rng.sample(range(N_INIT), N_INIT)
    states, rest = order[:30], order[30:]
    fit = set(rng.sample(states, 10))
    for s in states:
        main.append(dict(rollout_id=f"g{task:02d}_camera_s{s:02d}", task_id=task, perturbation="camera", init_state_id=s,
                         env_seed=400000 + 100 * task + s, noise_seed=11_000_000 + 1000 * task + s,
                         split="fit" if s in fit else "eval"))
    for s in sorted(rest[:6]):
        calib.append(dict(rollout_id=f"cg{task:02d}_camera_s{s:02d}", task_id=task, perturbation="camera", init_state_id=s,
                          env_seed=500000 + 100 * task + s, noise_seed=12_000_000 + 1000 * task + s, split="calib"))
for name, rows in (("suite2_manifest.csv", main), ("suite2_calib_manifest.csv", calib)):
    with open(REPO / "prereg" / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), {k: sum(r["split"] == k for r in rows) for k in sorted({r["split"] for r in rows})})
