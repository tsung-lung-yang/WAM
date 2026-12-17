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


def build(only=None):
    """only=None: both perturbations (15 + 15 initial states per task).
    only="camera" or "sensor_noise": all 30 initial states per task get that perturbation."""
    rng = random.Random(SEED)
    rows = []
    for task in range(N_TASKS):
        states = rng.sample(range(N_INIT_STATES), PER_CELL * len(PERTURBATIONS))
        for p_idx, pert in enumerate(PERTURBATIONS if only is None else [only, only]):
            cell = states[p_idx * PER_CELL:(p_idx + 1) * PER_CELL]
            order = list(range(PER_CELL))
            rng.shuffle(order)
            n_fit = 5  # 5 fit / 10 eval per cell -> 100 fit, 200 eval (amended 2026-12-18)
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
    import sys
    only = sys.argv[1] if len(sys.argv) > 1 else None
    assert only in (None, "camera", "sensor_noise")
    rows = build(only)
    out = Path(__file__).resolve().parent.parent / "prereg" / "manifest.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_fit = sum(r["split"] == "fit" for r in rows)
    print(f"wrote {out} rows={len(rows)} fit={n_fit} eval={len(rows) - n_fit}")
