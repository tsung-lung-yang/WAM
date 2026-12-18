"""Pairwise distance between the first action chunk of every setting variant (same episode,
same initial noise). CPU only.

    python scripts/compare_checks.py --tag main_mini
    python scripts/compare_checks.py --tag main

Answers: do 1 and 2 denoising steps really give different actions? how far is each
accelerated variant from A0, relative to A0's own spread between two noise seeds?
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="main_mini")
a = ap.parse_args()
base = Path(os.path.expanduser("~/wam-accel-work/runs"))
variants = ["A0"] + sorted(p.name[len(a.tag) + 1:] for p in base.glob(f"{a.tag}_*_check"))
first, lat, spread = {}, {}, {}
for v in variants:
    f = base / f"{a.tag}_{v}" / "rollouts.jsonl"
    if not f.exists():
        continue
    first[v], lat[v] = {}, []
    for l in f.read_text().splitlines():
        r = json.loads(l)
        z = np.load(base / f"{a.tag}_{v}" / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")
        if len(z["actions"]):
            first[v][r["rollout_id"]] = z["actions"][0].astype(np.float64)
            lat[v].append(float(z["query_time"][0]) if "query_time" in z.files and len(z["query_time"]) else float("nan"))
            if v == "A0" and r.get("chunk_action_var"):
                spread[r["rollout_id"]] = np.sqrt(2.0 * r["chunk_action_var"][0] * z["actions"][0].size)
names = list(first)
print(f"tag {a.tag}: mean L2 distance between first action chunks (16 steps x 7 dims), same episode and same initial noise\n")
print(f"{'':<16}" + "".join(f"{n:>16}" for n in names))
for x in names:
    row = []
    for y in names:
        ids = sorted(set(first[x]) & set(first[y]))
        row.append(np.mean([np.linalg.norm(first[x][i] - first[y][i]) for i in ids]) if ids else float("nan"))
    print(f"{x:<16}" + "".join(f"{d:>16.4f}" for d in row))
ids = sorted(set(spread) & set.intersection(*[set(first[n]) for n in names]))
print(f"\nA0's own spread between two noise seeds (same episodes, n = {len(ids)}): {np.mean([spread[i] for i in ids]):.4f}")
print("first-query time (s): " + "   ".join(f"{n} {np.mean(lat[n]):.2f}" for n in names))
