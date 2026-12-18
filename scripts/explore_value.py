"""EXPLORATORY: can the value head be read in a way that separates failures? CPU only, seconds.

    python scripts/explore_value.py

Calibration data only (A0, held-out episodes). Variants are ranked on calib_L4 + calib_R1 and
checked on calib_R2 (same episodes at another strength: a weak hold-out). AUROC is stratified by
perturbation type. Higher score = more failure-like; below 0.5 means the reading points the other way.
All readings use only the first W chunks (W = T or T/2, T = median length of successful rollouts).
"""
import json
import os
from pathlib import Path

import numpy as np

BASE = Path(os.path.expanduser("~/wam-accel-work/runs"))
SELECT, HOLDOUT = ["calib_L4", "calib_R1"], ["calib_R2"]


def load(tags):
    rows = []
    for tag in tags:
        for l in (BASE / tag / "rollouts.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r["n_chunks"] > 1:
                    rows.append(r)
    return rows


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2.0) / (y.sum() * (~y).sum())


def first_reach(v, level):
    hit = np.flatnonzero(v >= level)
    return float(hit[0]) if len(hit) else float(len(v) + 1)


READINGS = {
    "level_last":      lambda v, tpl: -v[-1],                                  # value at the end of the window
    "level_mean":      lambda v, tpl: -v.mean(),
    "level_max":       lambda v, tpl: -v.max(),
    "slope":           lambda v, tpl: -np.polyfit(np.arange(len(v)), v, 1)[0] if len(v) > 1 else np.nan,
    "total_rise":      lambda v, tpl: -(v[-1] - v[0]),
    "drawdown":        lambda v, tpl: float(np.max(np.maximum.accumulate(v) - v)),   # largest fall from a previous peak
    "sum_decreases":   lambda v, tpl: float(-np.minimum(np.diff(v), 0).sum()),
    "volatility":      lambda v, tpl: float(np.std(np.diff(v))),
    "plateau_chunks":  lambda v, tpl: float(np.sum(np.abs(np.diff(v)) < 0.02)),
    "late_to_0.5":     lambda v, tpl: first_reach(v, 0.5),
    "late_to_0.9":     lambda v, tpl: first_reach(v, 0.9),
    "behind_template": lambda v, tpl: float(np.mean(tpl[: len(v)] - v)),         # behind the average successful trajectory
}


def stratified(rows, W, name, tpl):
    tot, w, per = 0.0, 0, {}
    for pert in ("camera", "sensor_noise"):
        sub = [r for r in rows if r["perturbation"] == pert]
        y = [not r["success"] for r in sub]
        a = auroc([READINGS[name](np.asarray(r["chunk_value"][:W], float), tpl) for r in sub], y)
        per[pert] = a
        if not np.isnan(a):
            tot, w = tot + a * sum(y), w + sum(y)
    return (tot / w if w else np.nan), per


sel, hold = load(SELECT), load(HOLDOUT)
T = int(np.median([r["n_chunks"] for r in sel if r["success"]]))
# average value trajectory of successful selection rollouts (padded with their last value)
tpl = np.mean([np.pad(np.asarray(r["chunk_value"][:T], float), (0, max(0, T - len(r["chunk_value"][:T]))), mode="edge")
               for r in sel if r["success"]], axis=0)
print(f"selection: {'+'.join(SELECT)} ({len(sel)} rollouts, {sum(not r['success'] for r in sel)} failures)   "
      f"hold-out: {'+'.join(HOLDOUT)} ({len(hold)} rollouts, {sum(not r['success'] for r in hold)} failures)   T = {T}")
res = []
for name in READINGS:
    for wname, W in (("T", T), ("T/2", max(2, T // 2))):
        a, _ = stratified(sel, W, name, tpl)
        h, hper = stratified(hold, W, name, tpl)
        res.append((a, h, name, wname, hper))
res.sort(key=lambda x: -abs(x[0] - 0.5))
print(f"\n{len(res)} readings tried; by chance alone the best would reach about 0.60 on the selection data.\n")
print(f"{'reading':<18}{'window':<8}{'select':>8}{'HOLD-OUT':>10}   hold-out camera / noise")
for a, h, name, wname, hper in res:
    print(f"{name:<18}{wname:<8}{a:>8.3f}{h:>10.3f}   {hper['camera']:.3f} / {hper['sensor_noise']:.3f}")
print("\nA reading is worth registering only if select and hold-out agree in direction, the hold-out is beyond 0.65")
print("(or below 0.35), and it holds in BOTH perturbation columns.")
