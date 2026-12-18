"""Do A0 and a treatment-check run see the same first observation in the same episode?

The paired design assumes they do. Reads saved arrays only (no GPU). Lists every episode whose first
observation latent differs, with when and under which commit the A0 rollout was produced.

  python scripts/check_obs_match.py            # tag from prereg/config.json
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default=json.loads((REPO / "prereg" / "config.json").read_text())["tag"])
ap.add_argument("--tol", type=float, default=0.02)
a = ap.parse_args()
base = Path(os.path.expanduser("~/wam-accel-work/runs"))


def load(variant):
    out = {}
    d = base / f"{a.tag}_{variant}"
    f = d / "rollouts.jsonl"
    if not f.exists():
        return out
    for l in f.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            try:
                z = np.load(d / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")
                out[r["rollout_id"]] = (z["obs_latent"][0].astype(np.float32), z["actions"][0].astype(np.float32), r)
            except Exception:
                pass
    return out


a0 = load("A0")
checks = sorted(p.name[len(a.tag) + 1:] for p in base.glob(f"{a.tag}_*_check"))
print(f"tag {a.tag}: A0 has {len(a0)} episodes; check runs: {', '.join(checks) or 'none'}\n")
bad_all = {}
for v in checks:
    b = load(v)
    ids = sorted(set(a0) & set(b))
    d = {i: float(np.abs(a0[i][0] - b[i][0]).max()) for i in ids}
    bad = [i for i in ids if d[i] >= a.tol]
    act = lambda sel: float(np.mean([np.linalg.norm(a0[i][1] - b[i][1]) for i in sel])) if sel else float("nan")
    good = [i for i in ids if i not in bad]
    print(f"{v:<18} episodes {len(ids):>3}   first observation differs in {len(bad):>3}   "
          f"action distance to A0: matching {act(good):.3f}, differing {act(bad):.3f}")
    for i in bad:
        bad_all.setdefault(i, []).append(d[i])
if bad_all:
    print("\nepisodes whose first observation differs from A0 (max abs latent difference per check run):")
    for i in sorted(bad_all):
        r = a0[i][2]
        print(f"  {i:<20} {' '.join(f'{x:6.3f}' for x in bad_all[i])}   A0 run {r.get('finished_at', '?')}  commit {str(r.get('git_commit', '?'))[:7]}"
              f"  shift {r.get('camera_shift')} applied {r.get('camera_applied')}  A0 success {r.get('success')}")
    ts = sorted(a0[i][2].get("finished_at", "") for i in bad_all)
    print(f"\nA0 rollouts involved were produced between {ts[0]} and {ts[-1]}")
    allr = [x[2] for x in a0.values()]
    print(f"A0 overall: {len(allr)} rollouts from {min(r.get('finished_at','') for r in allr)} to {max(r.get('finished_at','') for r in allr)}; "
          f"commits: {sorted({str(r.get('git_commit','?'))[:7] for r in allr})}")
else:
    print("\nall first observations match: the pairing holds")
