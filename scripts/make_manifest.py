"""Deterministically generate prereg/manifest.csv (300 rollouts, fit/eval split).

10 LIBERO-10 tasks x 2 perturbations x 15 init states. The same manifest is
used for A0, A1 and A2 (paired comparison).
"""
import csv
import random
from pathlib import Path

SEED = 20261217
N_TASKS = 10
N_INIT_STATES = 50
PER_CELL = 15
PERTURBATIONS = ["camera", "sensor_noise"]


def build():
    rng = random.Random(SEED)
    rows = []
    for task in range(N_TASKS):
        states = rng.sample(range(N_INIT_STATES), PER_CELL * len(PERTURBATIONS))
        for p_idx, pert in enumerate(PERTURBATIONS):
            cell = states[p_idx * PER_CELL:(p_idx + 1) * PER_CELL]
            order = list(range(PER_CELL))
            rng.shuffle(order)
            # alternate 7/8 and 8/7 so that fit and eval both total 150
            n_fit = 7 if (task + p_idx) % 2 == 0 else 8
            fit_positions = set(order[:n_fit])
            for pos, init_state in enumerate(cell):
                rows.append({
                    "rollout_id": f"t{task:02d}_{pert}_s{init_state:02d}",
                    "task_id": task,
                    "perturbation": pert,
                    "init_state_id": init_state,
                    "env_seed": 100000 * (p_idx + 1) + 100 * task + init_state,
                    "noise_seed": 7_000_000 + 1000 * task + 100 * p_idx + init_state,
                    "split": "fit" if pos in fit_positions else "eval",
                })
    return rows


if __name__ == "__main__":
    rows = build()
    out = Path(__file__).resolve().parent.parent / "prereg" / "manifest.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_fit = sum(r["split"] == "fit" for r in rows)
    print(f"wrote {out} rows={len(rows)} fit={n_fit} eval={len(rows) - n_fit}")
