"""EXPLORATORY early look at monitor quality on calibration runs (A0 only). CPU only.

    python scripts/early_look.py --tag calib_L4
    python scripts/early_look.py --tag calib_L4 calib_R1 calib_R2     # pooled

Not pre-registered data and not used for any decision rule; it only tells us early whether
the signals are likely to clear the Day 3 stop-loss (AUROC >= 0.65) and which rollout-level
readout to register. Scores are oriented so that higher = more failure-like.
Pooled runs reuse the same 50 episodes at different strengths, so the bootstrap and the
cross-validation both work on episodes (all copies of an episode stay together).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wamaudit.metrics import auroc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", nargs="+", default=["calib_L4"])
ap.add_argument("--no-probe", action="store_true")
a = ap.parse_args()
base = Path(os.path.expanduser("~/wam-accel-work/runs"))
rows = []
for tag in a.tag:
    for l in (base / tag / "rollouts.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if r["n_chunks"] > 0:
                r["_tag"] = tag
                rows.append(r)
y = np.array([not r["success"] for r in rows])
groups = np.array([r["rollout_id"] for r in rows])
uniq = np.unique(groups)
T = int(np.median([r["n_chunks"] for r in rows if r["success"]]))
print(f"{'+'.join(a.tag)}: {len(rows)} rollouts ({len(uniq)} distinct episodes), {int(y.sum())} failures, "
      f"window T = {T} chunks (median length of successes)")


def agg(v, how):
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return np.nan
    return {"first_T_mean": v[:T].mean(), "first_half_T_mean": v[: max(1, T // 2)].mean(),
            "at_T": v[min(T, len(v)) - 1], "at_half_T": v[min(max(1, T // 2), len(v)) - 1],
            "full_mean": v.mean()}[how]


def boot(s, n_boot=2000, mask=None):
    ok = ~np.isnan(s) if mask is None else (~np.isnan(s) & mask)
    idx_by_g = {g: np.flatnonzero((groups == g) & ok) for g in uniq}
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_g[g] for g in rng.choice(uniq, len(uniq))])
        draws.append(auroc(s[idx], y[idx]))
    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    return auroc(s[ok], y[ok]), lo, hi


print(f"\n{'signal':<8}{'readout':<20}{'AUROC':>7}  {'95% CI':<16}")
for key, sign, name in (("chunk_value", -1.0, "M-V"), ("chunk_md", 1.0, "M-D")):
    for how in ("first_T_mean", "first_half_T_mean", "at_half_T", "at_T", "full_mean"):
        s = np.array([sign * agg(r[key], how) for r in rows])
        p, lo, hi = boot(s)
        note = "  <- current draft" if how == "first_T_mean" else ("  (uses episode length: leaks outcome)" if how == "full_mean" else "")
        print(f"{name:<8}{how:<20}{p:>7.3f}  [{lo:.2f}, {hi:.2f}]    {note}")

fv = np.array([r["chunk_value"][-1] for r in rows])
print(f"\nfailed rollouts whose final value >= 0.9: {int((fv[y] >= 0.9).sum())} of {int(y.sum())}"
      f"   (successes: {int((fv[~y] >= 0.9).sum())} of {int((~y).sum())})")
sv = np.array([-agg(r["chunk_value"], "at_T") for r in rows])
PERTS = sorted({r["perturbation"] for r in rows})
print("\nM-V at_T by perturbation type:")
for p in PERTS:
    m = np.array([r["perturbation"] == p for r in rows])
    a_, lo, hi = boot(sv, mask=m)
    print(f"  {p:<14} n={int(m.sum()):>3} failures={int(y[m].sum()):>3}  AUROC={a_:.3f} [{lo:.2f}, {hi:.2f}]")

if not a.no_probe:
    # M-P: linear probe on mean-pooled block-14 features, episode-grouped 5-fold cross-validation
    def feats(r, how):
        z = np.load(base / r["_tag"] / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")["features"]
        if z.ndim != 2 or len(z) == 0:
            return None
        return z[:T].mean(axis=0) if how == "first_T_mean" else z[: max(1, T // 2)].mean(axis=0)

    def fit_predict(Xtr, ytr, Xte, n_pc=16, l2=1.0, iters=50):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        A, B = (Xtr - mu) / sd, (Xte - mu) / sd
        _, _, vt = np.linalg.svd(A, full_matrices=False)
        k = min(n_pc, len(vt))
        A, B = A @ vt[:k].T, B @ vt[:k].T
        s = A.std(0) + 1e-6
        A, B = np.c_[A / s, np.ones(len(A))], np.c_[B / s, np.ones(len(B))]
        w = np.zeros(A.shape[1])
        for _ in range(iters):  # Newton steps for L2-regularised logistic regression
            p = 1 / (1 + np.exp(-A @ w))
            H = A.T @ (A * (p * (1 - p))[:, None]) + l2 * np.eye(len(w))
            w -= np.linalg.solve(H, A.T @ (p - ytr) + l2 * w)
        return B @ w

    print(f"\n{'signal':<8}{'readout':<20}{'AUROC':>7}  {'95% CI':<16}  (cross-validated)")
    for how in ("first_T_mean", "first_half_T_mean"):
        X = [feats(r, how) for r in rows]
        if any(x is None for x in X):
            print("M-P     features missing for some rollouts; skipped")
            break
        X = np.stack(X).astype(np.float64)
        s = np.full(len(rows), np.nan)
        folds = np.array_split(np.random.default_rng(0).permutation(uniq), 5)
        for f in folds:
            te = np.isin(groups, f)
            if y[~te].min() == y[~te].max():
                continue
            s[te] = fit_predict(X[~te], y[~te].astype(float), X[te])
        p, lo, hi = boot(s)
        per = "  ".join(f"{q}: {boot(s, mask=np.array([r['perturbation'] == q for r in rows]))[0]:.3f}" for q in PERTS)
        print(f"{'M-P':<8}{how:<20}{p:>7.3f}  [{lo:.2f}, {hi:.2f}]    {per}")
