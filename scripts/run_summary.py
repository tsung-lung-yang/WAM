"""Success, paired outcome changes and median seconds per query of the confirmation runs. No monitor quantity is read.

    python scripts/run_summary.py
"""
import json
import os
from pathlib import Path

import numpy as np

R = Path(os.path.expanduser("~/wam-accel-work/runs"))
rng = np.random.default_rng(0)
D = {}
for n in ("A0", "A0n", "A1_1step", "A7_c21s24", "A2_5bit", "A5_res128", "A5_res48"):
    f = R / f"conf_{n}" / "rollouts.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    D[n] = {r["rollout_id"]: r for r in rows if not r.get("first_chunk_only")}
print(f"{'setting':<12}{'n':>5}{'success':>9}{'gap to A0 (points) [95% CI]':>32}{'lost':>6}{'gained':>8}{'flips':>8}{'s/query':>9}")
for n, d in D.items():
    if not d:
        print(f"{n:<12}{0:>5}")
        continue
    ids = [i for i in d if i in D["A0"]]
    a, b = (np.array([bool(q[i]["success"]) for i in ids]) for q in (D["A0"], d))
    k = rng.integers(0, len(ids), (4000, len(ids)))
    lo, hi = np.percentile(100 * (b[k].mean(1) - a[k].mean(1)), [2.5, 97.5])
    lat = [r["latency_s_per_query"] for r in d.values() if r.get("latency_s_per_query")]
    gap = "" if n == "A0" else f"{100 * (b.mean() - a.mean()):+.1f} [{lo:+.1f}, {hi:+.1f}]"
    print(f"{n:<12}{len(d):>5}{b.mean():>9.3f}{gap:>32}{int((a & ~b).sum()):>6}{int((~a & b).sum()):>8}{np.mean(a != b):>8.1%}{np.median(lat) if lat else float('nan'):>9.2f}")
