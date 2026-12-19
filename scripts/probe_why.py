"""Why does the feature probe lose its threshold under some accelerations and not others?  (exploratory, CPU only)

For each finished run, on episodes shared with A0, using the mean block-14 feature over the first T queries
(the quantity the probe is fitted on) and the probe fitted exactly as in the pipeline (A0 fit-split episodes):

  size        how far the features moved, in the probe's own coordinates (16 standardised principal components):
              RMS over components of the shift of the mean, in A0 sd
  along probe the part of that movement that lies along the probe's weight vector = shift of the probe score, in A0 sd
  cosine      alignment between the movement and the probe's weight vector (-1 .. 1)
  same-outcome the probe-score shift restricted to episodes that SUCCEED under both A0 and the run: a change in what the
              features look like for the same kind of episode, not a change in how many episodes fail
  coverage    share of successful episodes below the inherited 0.90 threshold (A0, here)

Reading: a large size with a cosine near 0 = the features moved but not in a direction the probe uses (threshold holds);
a clear same-outcome shift = the probe's scale moved for reasons unrelated to outcome (threshold breaks).

    python scripts/probe_why.py
    python scripts/probe_why.py --runs A1_1step A2_5bit A5_res48 A4_skip4
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="*", default=None)
ap.add_argument("--min-rollouts", type=int, default=30)
ap.add_argument("--fake", action="store_true")
A = ap.parse_args()
sys.argv = [sys.argv[0]] + (["--fake"] if A.fake else [])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_main as RM  # noqa: E402
from wamaudit import metrics as M  # noqa: E402
from wamaudit.monitors import Probe  # noqa: E402


def feats(variant, rows, T):
    out = {}
    for r in rows:
        z = RM.arrays(variant, r)
        try:
            f = np.asarray(z["features"], np.float32)
            if f.ndim == 2 and len(f):
                out[r["rollout_id"]] = f[:T].mean(0)
        except Exception:
            pass
    return out


runs = A.runs
if runs is None:
    runs = sorted(p.name[len(RM.TAG) + 1:] for p in RM.RUNS.glob(f"{RM.TAG}_A*")
                  if not p.name.endswith("_check") and p.name != f"{RM.TAG}_A0")
a0_rows = [r for r in RM.load("A0") if not r.get("error")]
fit_s = [r for r in a0_rows if r["split"] == "fit" and r["success"]]
T = int(np.median([r["n_chunks"] for r in fit_s])) if fit_s and "n_chunks" in fit_s[0] else 16
F0 = feats("A0", a0_rows, T)
a0 = {r["rollout_id"]: r for r in a0_rows if r["rollout_id"] in F0}
fit_ids = [i for i, r in a0.items() if r["split"] == "fit"]
probe = Probe(16).fit(np.stack([F0[i] for i in fit_ids]), np.array([not a0[i]["success"] for i in fit_ids], float))
tau = M.conformal_threshold(probe.score(np.stack([F0[i] for i in fit_ids if a0[i]["success"]])), 0.90)
w = probe.w[:-1]
pcs = lambda X: (((np.asarray(X, float) - probe.mu) / probe.sd) @ probe.vt.T) / probe.s
print(f"tag {RM.TAG}: probe fitted on {len(fit_ids)} A0 fit-split episodes, window T = {T} queries, {len(w)} components. EXPLORATORY.\n")
print(f"{'run':<12}{'n':>5}{'success A0':>11}{'here':>6} |{'size':>6}{'along probe':>12}{'cosine':>8} |{'same-outcome shift':>19}{'(n)':>6} |{'coverage A0':>12}{'here':>6}")
for run in runs:
    rows = [r for r in RM.load(run) if not r.get("error") and not r.get("first_chunk_only")]
    if len(rows) < A.min_rollouts:
        continue
    F1 = feats(run, rows, T)
    b = {r["rollout_id"]: r for r in rows if r["rollout_id"] in F1}
    ids = sorted(set(a0) & set(b))
    if len(ids) < A.min_rollouts:
        continue
    Z0, Z1 = pcs(np.stack([F0[i] for i in ids])), pcs(np.stack([F1[i] for i in ids]))
    d = (Z1.mean(0) - Z0.mean(0)) / (Z0.std(0) + 1e-9)
    s0, s1 = Z0 @ w, Z1 @ w
    ok0 = np.array([a0[i]["success"] for i in ids])
    ok1 = np.array([b[i]["success"] for i in ids])
    both = ok0 & ok1
    sh = lambda x, y: float((y.mean() - x.mean()) / (x.std() + 1e-9)) if len(x) > 4 else float("nan")
    dm = Z1.mean(0) - Z0.mean(0)
    cos = float(dm @ w / (np.linalg.norm(dm) * np.linalg.norm(w) + 1e-12))
    c0 = float(np.mean(probe.score(np.stack([F0[i] for i in ids]))[ok0] <= tau)) if ok0.any() else float("nan")
    c1 = float(np.mean(probe.score(np.stack([F1[i] for i in ids]))[ok1] <= tau)) if ok1.any() else float("nan")
    print(f"{run:<12}{len(ids):>5}{ok0.mean():>11.3f}{ok1.mean():>6.3f} |{np.sqrt(np.mean(d ** 2)):>6.2f}{sh(s0, s1):>+12.2f}{cos:>+8.2f} |"
          f"{sh(s0[both], s1[both]):>+19.2f}{int(both.sum()):>6} |{c0:>12.3f}{c1:>6.3f}")
    top = np.argsort(-np.abs(d))[:3]
    print(f"{'':12}largest component shifts: " + ", ".join(f"PC{k + 1} {d[k]:+.2f} (probe weight {w[k]:+.2f})" for k in top))
print("\nshifts in A0 sd. Coverage here uses all shared episodes (fit and eval), so it differs slightly from the eval-only numbers elsewhere.")
