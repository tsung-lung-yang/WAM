"""Rules N1 to N4 of prereg/NEW_SUITES.md over LIBERO-Object and LIBERO-Spatial. CPU, seconds.
Reads runs/draws_<suite>.npz written by scripts/baselines.py. Suites share no episode, so their bootstrap draws are averaged as they are.

    python scripts/new_suites_analysis.py [--fake]
"""
import argparse
import os
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--fake", action="store_true")
A = ap.parse_args()
RUNS = Path(os.path.expanduser("~/wam-accel-work/runs"))
MARGIN = 0.05
SINGLE, PUB = ("M-V", "M-V2", "M-I", "M-P"), ("safe_mlp", "safe_lstm", "maha", "future")
NAME = {"M-V": "value", "M-V2": "value rise", "M-I": "imagined change", "M-P": "feature probe", "safe_mlp": "SAFE-MLP", "safe_lstm": "SAFE-LSTM",
        "maha": "Mahalanobis", "future": "Future match", "v1": "WAM-Guard"}
D = {}
for s in ("object", "spatial"):
    f = RUNS / f"draws_{s}{'_fake' * A.fake}.npz"
    if f.exists():
        z = np.load(f)
        D[s] = {m: (z["point"][:, i, 0].mean(), z["boot"][:, i, :, 0].mean(0)) for i, m in enumerate(z["monitors"].tolist())}
    else:
        print(f"{s}: no result (suite dropped or not finished)")
if not D:
    raise SystemExit("nothing to analyse")
print("mean AUROC over the settings of a suite\n   " + " " * 17 + "".join(f"{s:>10}" for s in D))
for m in ("v1", *SINGLE, *PUB):
    print(f"   {NAME[m]:<17}" + "".join(f"{D[s][m][0]:>10.3f}" for s in D))


def gain(suites, m):
    pt = np.mean([D[s]["v1"][0] - D[s][m][0] for s in suites])
    lo, hi = np.nanpercentile(np.mean([D[s]["v1"][1] - D[s][m][1] for s in suites], 0), [2.5, 97.5])
    return pt, lo, hi


verdict = {}
for title, group, a, b in (("single signals", SINGLE, "N1", "N2"), ("published detectors (our re-implementations)", PUB, "N3", "N4")):
    print(f"\nWAM-Guard minus {title}: AUROC difference [95% CI]")
    level, better = {}, {}
    for m in group:
        g = {s: gain([s], m) for s in D}
        p = gain(list(D), m)
        level[m], better[m] = all(x[1] > -MARGIN for x in g.values()), p[1] > 0
        print(f"   {NAME[m]:<17}" + "".join(f"{s} {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]   " for s, x in g.items()) + f"average {p[0]:+.3f} [{p[1]:+.3f}, {p[2]:+.3f}]")
    verdict[f"{a} on every new suite not worse than any of them by {MARGIN} or more"] = [NAME[m] for m in group if not level[m]]
    verdict[f"{b} better than every one of them on average over the new suites"] = [NAME[m] for m in group if not better[m]]
print("\nRules")
for k, bad in verdict.items():
    print(f"   {'fails' if bad else 'HOLDS':<6} {k}" + (f"   (because of: {', '.join(bad)})" if bad else ""))

ALL4 = {}
for s in ("conf", "goal", "object", "spatial"):
    f = RUNS / f"draws_{s}{'_fake' * A.fake}.npz"
    if f.exists():
        z = np.load(f)
        ALL4[s] = {m: (z["point"][:, i, 0].mean(), z["boot"][:, i, :, 0].mean(0)) for i, m in enumerate(z["monitors"].tolist())}
if len(ALL4) > len(D):
    D = ALL4
    print(f"\nDESCRIPTION, NOT A TEST: average over {len(D)} suites ({', '.join(D)}); conf = LIBERO-Long; conf and goal were seen before the rules")
    print("   " + " " * 17 + f"{'average':>8}{'lowest':>8}   WAM-Guard minus it")
    for m in ("v1", *SINGLE, *PUB):
        v = [D[s][m][0] for s in D]
        g = "" if m == "v1" else "{:+.3f} [{:+.3f}, {:+.3f}]".format(*gain(list(D), m))
        print(f"   {NAME[m]:<17}{np.mean(v):>8.3f}{min(v):>8.3f}   {g}")
