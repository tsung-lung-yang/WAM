"""How far is each object's centre from the end effector while it is being carried? CPU only.

    python scripts/grasp_distance.py --tag calib_L1 calib_L2 calib_L3 calib_L4

Uses successful rollouts only. The result sets the per-object "near" and "held" distances
in the failure classifier (a mug is carried about 0.1 m from its centre, a can much closer).
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tag", nargs="+", default=["calib_L1", "calib_L2", "calib_L3", "calib_L4"])
a = ap.parse_args()
base = Path(os.path.expanduser("~/wam-accel-work/runs"))
REL = "_to_robot0_eef_pos"
carry, close_d = defaultdict(list), defaultdict(list)
for tag in a.tag:
    f = base / tag / "rollouts.jsonl"
    if not f.exists():
        continue
    for l in f.read_text().splitlines():
        r = json.loads(l)
        if not r["success"]:
            continue
        z = np.load(base / tag / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")
        names = [str(n) for n in z["obj_names"]]
        pos, cmd = z["obj_pos"], z["gripper_cmd"]
        if pos.ndim != 3:
            continue
        closed = cmd > 0
        edges = np.flatnonzero(np.diff(closed.astype(np.int8)) == 1) + 1
        for p in r["goal"].get("goal_state", []):
            obj = p[1] if len(p) >= 2 else None
            if f"{obj}_pos" not in names or f"{obj}{REL}" not in names:
                continue
            i, j = names.index(f"{obj}_pos"), names.index(f"{obj}{REL}")
            lift = pos[:, i, 2] - pos[0, i, 2]
            dist = np.linalg.norm(pos[:, j], axis=1)
            m = (lift >= 0.03) & closed
            if m.sum() >= 10:
                carry[obj].append(np.median(dist[m]))
                first = np.flatnonzero(m)[0]
                before = edges[edges <= first]
                if len(before):
                    close_d[obj].append(dist[before[-1]])
print(f"{'object':<26}{'n':>4}{'carry dist median':>19}{'carry dist max':>16}{'dist at grasp closure (median, max)':>38}")
for obj in sorted(carry):
    c, g = np.array(carry[obj]), np.array(close_d[obj]) if close_d[obj] else np.array([np.nan])
    print(f"{obj:<26}{len(c):>4}{np.median(c):>19.3f}{c.max():>16.3f}{np.nanmedian(g):>24.3f}{np.nanmax(g):>14.3f}")
print("\nobjects never lifted in a success (drawers, stoves, doors) do not appear here.")
