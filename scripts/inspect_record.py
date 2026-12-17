"""Show what the simulator recorded for a few rollouts (used to write the failure classifier).

    python scripts/inspect_record.py            # failures from calib_L4, one per task
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="calib_L4")
a = ap.parse_args()
root = Path(os.path.expanduser("~/wam-accel-work/runs")) / a.tag
rows = [json.loads(l) for l in (root / "rollouts.jsonl").read_text().splitlines() if l.strip()]
seen = set()
for r in rows:
    if r["success"] or r["task_id"] in seen:
        continue
    seen.add(r["task_id"])
    z = np.load(root / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")
    print(f"\n## {r['rollout_id']} task {r['task_id']}: {r['task']}")
    print(f"steps={r['n_steps']} chunks={r['n_chunks']} perturbation={r['perturbation']}")
    print("goal:", json.dumps(r["goal"]))
    print("shapes:", {k: tuple(z[k].shape) for k in z.files})
    names = [str(n) for n in z["obj_names"]]
    if len(names) and z["obj_pos"].ndim == 3:
        p = z["obj_pos"]
        disp = np.linalg.norm(p[-1] - p[0], axis=1)
        lift = p[:, :, 2].max(axis=0) - p[0, :, 2]
        print(f"{'object':<45}{'moved(m)':>9}{'max lift(m)':>12}")
        for n, d, l in zip(names, disp, lift):
            print(f"{n:<45}{d:>9.3f}{l:>12.3f}")
    g = z["gripper_cmd"]
    print(f"gripper cmd: closes={(np.diff((g > 0).astype(int)) == 1).sum()} "
          f"last100 eef path={np.linalg.norm(np.diff(z['eef_pos'][-100:], axis=0), axis=1).sum():.3f} m")
    print("value per chunk:", " ".join(f"{v:.2f}" for v in r["chunk_value"]))
print(f"\nfailures inspected: {len(seen)} tasks; successes in this run have value ending near 1.0")
