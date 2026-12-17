"""EXPLORATORY early look at monitor quality on a calibration run (A0 only). CPU only.

    python scripts/early_look.py --tag calib_L4

Not pre-registered data and not used for any decision rule; it only tells us early whether
the built-in signals are likely to clear the Day 3 stop-loss (AUROC >= 0.65).
Scores are oriented so that higher = more failure-like.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wamaudit.metrics import auroc, bootstrap_ci  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="calib_L4")
a = ap.parse_args()
root = Path(os.path.expanduser("~/wam-accel-work/runs")) / a.tag
rows = [json.loads(l) for l in (root / "rollouts.jsonl").read_text().splitlines() if l.strip()]
rows = [r for r in rows if r["n_chunks"] > 0]
y = np.array([not r["success"] for r in rows])
T = int(np.median([r["n_chunks"] for r in rows if r["success"]])) if (~y).any() else 16
print(f"{a.tag}: {len(rows)} rollouts, {int(y.sum())} failures, window T = {T} chunks (median length of successes)")


def agg(r, key, how):
    v = np.asarray(r[key], dtype=float)
    if len(v) == 0:
        return np.nan
    if how == "first_T_mean":
        return v[:T].mean()
    if how == "first_half_T_mean":
        return v[: max(1, T // 2)].mean()
    if how == "full_mean":
        return v.mean()
    if how == "at_T":
        return v[min(T, len(v)) - 1]
    raise ValueError(how)


print(f"\n{'signal':<8}{'aggregation':<20}{'AUROC':>7}  {'95% CI':<16}{'mean(S)':>9}{'mean(F)':>9}")
for key, sign, name in (("chunk_value", -1.0, "M-V"), ("chunk_md", 1.0, "M-D")):
    for how in ("first_T_mean", "first_half_T_mean", "at_T", "full_mean"):
        s = np.array([sign * agg(r, key, how) for r in rows])
        ok = ~np.isnan(s)
        p, lo, hi = bootstrap_ci(lambda i: auroc(s[ok][i], y[ok][i]), int(ok.sum()), 2000, 0)
        note = "  <- pre-registered" if how == "first_T_mean" else ("  (uses length: leaks outcome)" if how == "full_mean" else "")
        print(f"{name:<8}{how:<20}{p:>7.3f}  [{lo:.2f}, {hi:.2f}]    {sign * s[ok][~y[ok]].mean():>9.3f}{sign * s[ok][y[ok]].mean():>9.3f}{note}")

fv = np.array([r["chunk_value"][-1] for r in rows])
print(f"\nfailed rollouts whose final value >= 0.9: {int((fv[y] >= 0.9).sum())} of {int(y.sum())}"
      f"   (successes: {int((fv[~y] >= 0.9).sum())} of {int((~y).sum())})")
print("by perturbation:")
for p in sorted({r["perturbation"] for r in rows}):
    m = np.array([r["perturbation"] == p for r in rows])
    s = np.array([-agg(r, "chunk_value", "first_T_mean") for r in rows])
    print(f"  {p:<14} n={int(m.sum()):>3} failures={int(y[m].sum()):>3}  M-V AUROC={auroc(s[m], y[m]):.3f}")
