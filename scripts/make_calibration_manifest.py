"""Calibration manifest: 50 rollouts on initial states NOT used by prereg/manifest.csv.

5 per task (25 camera + 25 sensor_noise in total). The same 50 rows are reused at every
perturbation strength so that levels are compared on identical episodes.
"""
import csv
from pathlib import Path

import make_manifest as M

used = {}
for r in M.build():
    used.setdefault(r["task_id"], set()).add(r["init_state_id"])
rows = []
for task in range(M.N_TASKS):
    free = sorted(set(range(M.N_INIT_STATES)) - used[task])[:5]
    n_cam = 3 if task % 2 == 0 else 2
    for i, s in enumerate(free):
        pert = "camera" if i < n_cam else "sensor_noise"
        rows.append({"rollout_id": f"c_t{task:02d}_{pert}_s{s:02d}", "task_id": task, "perturbation": pert,
                     "init_state_id": s, "env_seed": 900000 + 100 * task + s,
                     "noise_seed": 8_000_000 + 100 * task + s, "split": "calib"})
out = Path(__file__).resolve().parent.parent / "prereg" / "calibration_manifest.csv"
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {out} rows={len(rows)} camera={sum(r['perturbation'] == 'camera' for r in rows)}")
