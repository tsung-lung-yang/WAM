"""Two follow-up questions on finished runs (exploratory, CPU only, read-only).

A. Are the failures an acceleration ADDS harder to detect than the failures that were there anyway?
   Failures of the accelerated run are split by what the same episode did under A0:
     persistent = fails under both;  new = succeeds under A0, fails here.
   For comparison, A0's own failures are split the same way (persistent / recovered = fails under A0, succeeds here).
   Episodes that flip are marginal by construction, in either direction, so 'new' should be read against 'recovered':
   if both are equally hard to tell from successes, the accelerated run simply contains more marginal failures.

B. Can a threshold that moved be repaired without labels?
   Quantile alignment (registered P3): accelerated scores of the fit-split episodes (outcomes not used) are mapped
   onto the A0 fit-split score distribution; the inherited threshold is then applied to the eval-split episodes.
   Works when the ranking is kept and only the scale moved; cannot help when the ranking itself got worse.
   Biased when the success rate differs a lot between the two settings (the mapping assumes the same mix).

    python scripts/deeper.py                     # all finished runs
    python scripts/deeper.py --runs A2_5bit A5_res48

Note on numbers: the registered analysis (run_main.py --peek) computes an accelerated setting's AUROC, coverage and
detection on all of its rollouts; overview.py and part B here use only eval-split episodes. Small differences
between the two are sampling variation, not a different method.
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

SIG = ["M-V", "M-V2", "M-I", "M-P", "M-A", "M-R"]
LABEL = {"M-V": "value at T", "M-V2": "value rise", "M-I": "imagined change", "M-P": "probe",
         "M-A": "sample disagreement", "M-R": "real change (control)"}


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) < 5 or len(neg) < 5:
        return float("nan")
    return M.auroc(np.concatenate([pos, neg]), np.concatenate([np.ones(len(pos), bool), np.zeros(len(neg), bool)]))


def f(x, w=7):
    return f"{x:>{w}.3f}" if np.isfinite(x) else f"{'-':>{w}}"


runs = A.runs
if runs is None:
    runs = sorted(p.name[len(RM.TAG) + 1:] for p in RM.RUNS.glob(f"{RM.TAG}_A*")
                  if not p.name.endswith("_check") and p.name != f"{RM.TAG}_A0")
print(f"tag {RM.TAG}. EXPLORATORY.\n")
for run in runs:
    if len(RM.load(run)) < A.min_rollouts:
        print(f"=== {run}: fewer than {A.min_rollouts} rollouts, skipped ===\n")
        continue
    name = run[:2]
    rows, info = RM.scored({"A0": "A0", name: run})
    a0 = {r["rollout_id"]: r for r in rows if r["setting"] == "A0"}
    b = {r["rollout_id"]: r for r in rows if r["setting"] == name}
    ids = sorted(set(a0) & set(b))
    ok0 = np.array([a0[i]["success"] for i in ids])
    ok1 = np.array([b[i]["success"] for i in ids])
    print(f"=== {run}: {len(ids)} episodes | A0 success {ok0.mean():.3f}, here {ok1.mean():.3f} ===")
    print(f"\nA. which failures are hard to tell from successes?  (AUROC of each failure group against the successes of the same run)")
    print(f"   groups: here persistent {int((~ok0 & ~ok1).sum())}, here NEW {int((ok0 & ~ok1).sum())} | A0 persistent {int((~ok0 & ~ok1).sum())}, A0 recovered {int((~ok0 & ok1).sum())}")
    print(f"   {'signal':<6}{'':<23}|{'A0: all':>8}{'persist.':>9}{'recovered':>10} |{'here: all':>10}{'persist.':>9}{'NEW':>7} | caught at inherited threshold: {'persist.':>8}{'NEW':>6}")
    fit_ok = [r for r in rows if r["setting"] == "A0" and r["split"] == "fit" and r["success"]]
    for s in SIG:
        x0 = np.array([a0[i]["scores"].get(s, np.nan) for i in ids], float)
        x1 = np.array([b[i]["scores"].get(s, np.nan) for i in ids], float)
        if not (np.isfinite(x0).all() and np.isfinite(x1).all()):
            continue
        cal = [r["scores"][s] for r in fit_ok if np.isfinite(r["scores"].get(s, np.nan))]
        tau = M.conformal_threshold(cal, 0.90) if len(cal) >= 10 else np.nan
        det = lambda m: float(np.mean(x1[m] > tau)) if m.sum() >= 5 and np.isfinite(tau) else float("nan")
        print(f"   {s:<6}{LABEL[s]:<23}|{f(auc(x0[~ok0], x0[ok0]), 8)}{f(auc(x0[~ok0 & ~ok1], x0[ok0]), 9)}{f(auc(x0[~ok0 & ok1], x0[ok0]), 10)} |"
              f"{f(auc(x1[~ok1], x1[ok1]), 10)}{f(auc(x1[~ok0 & ~ok1], x1[ok1]), 9)}{f(auc(x1[ok0 & ~ok1], x1[ok1]), 7)} | {'':31}{f(det(~ok0 & ~ok1), 8)}{f(det(ok0 & ~ok1), 6)}")
    print("   reading: NEW well below persistent = the added failures are the quiet kind. NEW about equal to A0's 'recovered' = flipped episodes are\n"
          "   marginal either way, and the accelerated run just has more of them. '-' = fewer than 5 episodes in the group.")

    print(f"\nB. label-free repair of the inherited threshold (aligned on fit-split episodes, evaluated on eval-split episodes)")
    fit_ids = [i for i in ids if a0[i]["split"] == "fit"]
    ev_ids = [i for i in ids if a0[i]["split"] == "eval"]
    e0 = np.array([a0[i]["success"] for i in ev_ids])
    e1 = np.array([b[i]["success"] for i in ev_ids])
    if len(fit_ids) < 10 or e1.sum() < 5 or (~e1).sum() < 5:
        print(f"   too few episodes yet (fit-split {len(fit_ids)}, eval successes {int(e1.sum())}, eval failures {int((~e1).sum())})\n")
        continue
    print(f"   fit-split {len(fit_ids)} episodes for alignment; eval: {int(e1.sum())} successes, {int((~e1).sum())} failures here ({int((~e0).sum())} failures under A0)")
    print(f"   {'signal':<6}{'':<23}|{'A0 cov':>7}{'det':>6} |{'here cov':>9}{'det':>6} |{'after repair cov':>17}{'det':>6} | repaired?")
    for s in SIG:
        cal = [r["scores"][s] for r in fit_ok if np.isfinite(r["scores"].get(s, np.nan))]
        xs0 = np.array([a0[i]["scores"].get(s, np.nan) for i in ev_ids], float)
        xs1 = np.array([b[i]["scores"].get(s, np.nan) for i in ev_ids], float)
        ref_t = np.array([b[i]["scores"].get(s, np.nan) for i in fit_ids], float)
        ref_s = np.array([a0[i]["scores"].get(s, np.nan) for i in fit_ids], float)
        if len(cal) < 10 or not all(np.isfinite(v).all() for v in (xs0, xs1, ref_t, ref_s)):
            continue
        tau = M.conformal_threshold(cal, 0.90)
        g = M.quantile_align(ref_t, ref_s)
        cov = lambda x, ok: M.coverage(x[ok], tau)
        dt = lambda x, ok: float(np.mean(x[~ok] > tau))
        c0, d0, c1, d1, c2, d2 = cov(xs0, e0), dt(xs0, e0), cov(xs1, e1), dt(xs1, e1), cov(g(xs1), e1), dt(g(xs1), e1)
        moved = abs(c1 - c0) >= 0.10 or (d0 - d1) >= 0.10
        if not moved:
            verdict = "nothing to repair" if abs(c2 - c0) <= 0.10 and (d0 - d2) <= 0.10 else "nothing to repair; alignment would make it WORSE"
        elif abs(c2 - c0) <= 0.05 and (d0 - d2) <= 0.05:
            verdict = "yes"
        elif abs(c2 - c0) < abs(c1 - c0) or (d0 - d2) < (d0 - d1):
            verdict = "partly"
        else:
            verdict = "no"
        print(f"   {s:<6}{LABEL[s]:<23}|{c0:>7.3f}{d0:>6.3f} |{c1:>9.3f}{d1:>6.3f} |{c2:>17.3f}{d2:>6.3f} | {verdict}")
    print("   cov = share of successful episodes that raise no alarm (target 0.90); det = share of failures that raise one.\n")
