"""EXPLORATORY: can the imagined-vs-real signal be made useful with a better definition? CPU only.

    python scripts/explore_md.py

Uses calibration data only (A0, held-out episodes). Variants are selected on calib_L4 + calib_R1
and then checked on calib_R2, which was not used for selection (same episodes, other strengths,
so this is a weak hold-out). AUROC is stratified by perturbation type, because image noise shifts
every latent distance by a constant and would otherwise masquerade as signal. Higher score = more
failure-like; an AUROC below 0.5 means the signal points the other way.

Per chunk c, with P = predicted next-observation latent, O = current observation latent,
N = next observation latent:
    surprise     |P - N|                      the draft M-D
    rel_surprise |P - N| / |O - N|            surprise relative to how much the scene changed
    patch_max    max over 4x4 patches of |P - N|   local surprise (an object, not the whole image)
    real_motion  -|O - N|                     control: how little actually changed (stall detector)
    imag_motion  |P - O|                      how much change the model imagined
    motion_gap   |P - O| - |O - N|            imagined change minus real change
"""
import json
import os
from pathlib import Path

import numpy as np

BASE = Path(os.path.expanduser("~/wam-accel-work/runs"))
SELECT, HOLDOUT = ["calib_L4", "calib_R1"], ["calib_R2"]
CAMS = {"third": [1], "wrist": [0], "both": [0, 1]}


def rms(x, axis):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def chunk_signals(z):
    P, O = z["pred_latent"].astype(np.float32), z["obs_latent"].astype(np.float32)   # [C, 16, 2, 28, 28]
    if P.ndim != 5 or len(P) < 2:
        return None
    P, Ocur, N = P[:-1], O[:-1], O[1:]
    out = {}
    for cname, cams in CAMS.items():
        p, o, n = P[:, :, cams], Ocur[:, :, cams], N[:, :, cams]
        ax = (1, 2, 3, 4)
        sur, real, imag = rms(p - n, ax), rms(o - n, ax), rms(p - o, ax)
        e = np.square(p - n).mean(axis=(1, 2))                                      # [C-1, 28, 28]
        patches = e.reshape(len(e), 7, 4, 7, 4).mean(axis=(2, 4))                   # 7x7 patches of 4x4
        out[cname] = {"surprise": sur, "rel_surprise": sur / (real + 1e-6), "patch_max": np.sqrt(patches.max(axis=(1, 2))),
                      "real_motion": -real, "imag_motion": imag, "motion_gap": imag - real}
    return out


def load(tags):
    rows = []
    for tag in tags:
        for l in (BASE / tag / "rollouts.jsonl").read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            sig = chunk_signals(np.load(BASE / tag / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz"))
            if sig is not None:
                rows.append((r, sig))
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


def stratified(rows, T, cam, meas, how):
    """Failure-count-weighted mean of the within-perturbation AUROCs."""
    tot, w, per = 0.0, 0, {}
    for pert in ("camera", "sensor_noise"):
        sub = [(r, s) for r, s in rows if r["perturbation"] == pert]
        y = [not r["success"] for r, _ in sub]
        a = auroc([read(s[cam][meas], T, how) for _, s in sub], y)
        per[pert] = a
        if not np.isnan(a):
            tot, w = tot + a * sum(y), w + sum(y)
    return (tot / w if w else np.nan), per


def read(v, T, how):
    if len(v) == 0:
        return np.nan
    if how == "at_T":
        return v[min(T, len(v)) - 1]
    if how == "first_T_mean":
        return v[:T].mean()
    return v[max(0, min(T, len(v)) - 4): T].mean()        # late_mean: the 4 chunks up to T


sel, hold = load(SELECT), load(HOLDOUT)
T = int(np.median([r["n_chunks"] for r, _ in sel if r["success"]]))
print(f"selection: {'+'.join(SELECT)} ({len(sel)} rollouts, {sum(not r['success'] for r, _ in sel)} failures)   "
      f"hold-out: {'+'.join(HOLDOUT)} ({len(hold)} rollouts, {sum(not r['success'] for r, _ in hold)} failures)   T = {T}")
res = []
for cam in CAMS:
    for meas in ("surprise", "rel_surprise", "patch_max", "real_motion", "imag_motion", "motion_gap"):
        for how in ("at_T", "first_T_mean", "late_mean"):
            a, per = stratified(sel, T, cam, meas, how)
            h, hper = stratified(hold, T, cam, meas, how)
            res.append((a, h, cam, meas, how, per, hper))
res.sort(key=lambda x: -abs(x[0] - 0.5))
print(f"\n{len(res)} variants tried. By chance alone the best of them would reach about 0.62 on the selection data,")
print("so only the hold-out column says whether a variant is real.\n")
print(f"{'measure':<14}{'camera':<8}{'readout':<14}{'select':>8}{'HOLD-OUT':>10}   {'hold-out camera / noise':<26}")
for a, h, cam, meas, how, per, hper in res[:14]:
    print(f"{meas:<14}{cam:<8}{how:<14}{a:>8.3f}{h:>10.3f}   {hper['camera']:.3f} / {hper['sensor_noise']:.3f}")
d = [x for x in res if x[2] == "both" and x[3] == "surprise" and x[4] == "at_T"][0]
print(f"\ndraft M-D (surprise, both, at_T): select {d[0]:.3f}, hold-out {d[1]:.3f}")
print("A variant is worth registering only if select and hold-out agree in direction and hold-out is beyond 0.65 (or below 0.35).")
