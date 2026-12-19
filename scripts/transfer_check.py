"""Can a label-free check tell, per monitor and per acceleration, whether the inherited threshold still applies?

For every finished run and every signal:
  shift      = (mean score here - mean score under A0) / sd under A0, over ALL shared episodes, outcomes not used.
               This is what one could compute after running a few dozen accelerated episodes with no success labels.
  truth      = what actually happened to the inherited 0.90 threshold, using outcomes:
               change in coverage (successes below threshold) and in detection (failures above it), here minus A0.
  broke      = |coverage change| >= 0.10 or detection drop >= 0.10 (descriptive cut, not the registered 0.15).
Then: how well does |shift| rank the cells, and how does the simple rule "|shift| >= 0.5 -> do not trust" do?
Also repeated on random subsets of 30 and 60 episodes, to see how few unlabeled episodes suffice.

Caveat built into the design: when an acceleration makes more episodes fail, scores rise for that reason alone, so a
shift can also flag "the success rate changed" rather than "the scale moved". Both are reasons not to reuse a threshold
blindly, but they call for different remedies; this script does not tell them apart.

    python scripts/transfer_check.py
    python scripts/transfer_check.py --runs A1_1step A2_5bit A5_res48 A4_skip4
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="*", default=None)
ap.add_argument("--min-rollouts", type=int, default=30)
ap.add_argument("--cut", type=float, default=0.5)
ap.add_argument("--alarm-cut", type=float, default=0.07)
ap.add_argument("--fake", action="store_true")
A = ap.parse_args()
sys.argv = [sys.argv[0]] + (["--fake"] if A.fake else [])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_main as RM  # noqa: E402
from wamaudit import metrics as M  # noqa: E402

SIG = ["M-V", "M-V2", "M-I", "M-P", "M-A", "M-R"]
NAME = {"M-V": "value", "M-V2": "value rise", "M-I": "imagined", "M-P": "probe", "M-A": "disagreement", "M-R": "real change"}
RNG = np.random.default_rng(7)
runs = A.runs
if runs is None:
    runs = sorted(p.name[len(RM.TAG) + 1:] for p in RM.RUNS.glob(f"{RM.TAG}_A*")
                  if not p.name.endswith("_check") and p.name != f"{RM.TAG}_A0")
cells = []
print(f"tag {RM.TAG}. EXPLORATORY. shift = label-free; coverage/detection change = what really happened to the inherited threshold.\n")
print(f"{'run':<11}{'signal':<13}{'n':>4}{'shift':>7}{'cov A0':>8}{'here':>6}{'det A0':>8}{'here':>6}  broke  flagged   shift on 30 / 60 random episodes (median |.|, share flagged)")
for run in runs:
    if len(RM.load(run)) < A.min_rollouts:
        continue
    name = run[:2]
    rows, info = RM.scored({"A0": "A0", name: run})
    a0 = {r["rollout_id"]: r for r in rows if r["setting"] == "A0"}
    b = {r["rollout_id"]: r for r in rows if r["setting"] == name and not r.get("first_chunk_only")}
    ids = sorted(set(a0) & set(b))
    fit_ok = [r for r in rows if r["setting"] == "A0" and r["split"] == "fit" and r["success"]]
    ok0 = np.array([a0[i]["success"] for i in ids])
    ok1 = np.array([b[i]["success"] for i in ids])
    for s in SIG:
        x0 = np.array([a0[i]["scores"].get(s, np.nan) for i in ids], float)
        x1 = np.array([b[i]["scores"].get(s, np.nan) for i in ids], float)
        cal = [r["scores"][s] for r in fit_ok if np.isfinite(r["scores"].get(s, np.nan))]
        if len(cal) < 10 or not (np.isfinite(x0).all() and np.isfinite(x1).all()) or ok1.sum() < 5 or (~ok1).sum() < 5:
            continue
        tau = M.conformal_threshold(cal, 0.90)
        sh = float((x1.mean() - x0.mean()) / (x0.std() + 1e-12))
        c0, c1 = float(np.mean(x0[ok0] <= tau)), float(np.mean(x1[ok1] <= tau))
        d0, d1 = float(np.mean(x0[~ok0] > tau)), float(np.mean(x1[~ok1] > tau))
        broke = abs(c1 - c0) >= 0.10 or (d0 - d1) >= 0.10
        sub = {}
        for m in (30, 60):
            if len(ids) >= m:
                v = []
                for _ in range(300):
                    k = RNG.choice(len(ids), m, replace=False)
                    v.append((x1[k].mean() - x0[k].mean()) / (x0[k].std() + 1e-12))
                sub[m] = (float(np.median(np.abs(v))), float(np.mean(np.abs(v) >= A.cut)))
        al0, al1 = float(np.mean(x0 > tau)), float(np.mean(x1 > tau))   # share of ALL episodes that raise an alarm: needs no labels
        cells.append((run, s, sh, broke, c1 - c0, d1 - d0, al1 - al0))
        tail = "   ".join(f"{sub[m][0]:.2f}, {sub[m][1]:.2f}" for m in (30, 60) if m in sub)
        print(f"{run:<11}{NAME[s]:<13}{len(ids):>4}{sh:>+7.2f}{c0:>8.3f}{c1:>6.3f}{d0:>8.3f}{d1:>6.3f}  {'YES' if broke else ' . ':<5}  {'FLAG' if abs(sh) >= A.cut else ' .  ':<7}   {tail}   | alarm rate {al0:.3f} -> {al1:.3f} {'FLAG2' if abs(al1 - al0) >= A.alarm_cut else ''}")
    print()
if cells:
    S = np.array([abs(c[2]) for c in cells])
    Bk = np.array([c[3] for c in cells])
    fl = S >= A.cut
    print(f"{len(cells)} cells (run x signal): {int(Bk.sum())} broke, {int(fl.sum())} flagged by |shift| >= {A.cut}")
    print(f"  flagged and broke {int((fl & Bk).sum())} | flagged, held {int((fl & ~Bk).sum())} | not flagged, broke {int((~fl & Bk).sum())} | not flagged, held {int((~fl & ~Bk).sum())}")
    if 0 < Bk.sum() < len(Bk):
        print(f"  AUROC of |shift| for 'broke' = {M.auroc(S, Bk):.3f}   (1 = perfect ranking; cells are not independent: same runs, related signals)")
    Al = np.array([abs(c[6]) for c in cells])
    f2 = Al >= A.alarm_cut
    print(f"second label-free statistic, change in the overall alarm rate under the inherited threshold (|change| >= {A.alarm_cut}): {int(f2.sum())} flagged")
    print(f"  flagged and broke {int((f2 & Bk).sum())} | flagged, held {int((f2 & ~Bk).sum())} | not flagged, broke {int((~f2 & Bk).sum())} | not flagged, held {int((~f2 & ~Bk).sum())}"
          + (f" | AUROC {M.auroc(Al, Bk):.3f}" if 0 < Bk.sum() < len(Bk) else ""))
    print("  (unlike the mean shift it is not swamped by heavy-tailed scores; like it, it also moves when more episodes fail)")
    miss = [f"{c[0]} {NAME[c[1]]} (shift {c[2]:+.2f}, cov {c[4]:+.2f}, det {c[5]:+.2f})" for c, f_, k in zip(cells, fl, Bk) if k and not f_]
    false = [f"{c[0]} {NAME[c[1]]} (shift {c[2]:+.2f}, cov {c[4]:+.2f}, det {c[5]:+.2f})" for c, f_, k in zip(cells, fl, Bk) if f_ and not k]
    if miss:
        print("  missed:      " + "; ".join(miss))
    if false:
        print("  false flags: " + "; ".join(false))
