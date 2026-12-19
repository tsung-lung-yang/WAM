"""First-query scout table: every `<tag>_*_check` run against A0, with the pre-set go / no-go rule.

Reads saved arrays only. For each check run (same episodes, same initial noise as A0, first model query):
  action    L2 distance of the first action chunk to A0, in units of A0's own two-seed spread
  value     shift of the value head reading, in A0 sd across episodes
  imagined  shift of the imagined change (wrist), in A0 sd
  diversity shift of log10(two-sample action difference), in A0 sd (needs the check run to have used two samples)

Rule fixed on 2026-12-19 before any quantized model was looked at (thresholds from the two finished cases:
1 step: all shifts about 0 and no monitor change over full episodes; 4 blocks skipped: value +1.43 and a change):
  action ratio above 20                         -> BROKEN, do not run
  some |shift| of value/imagined/diversity >= 0.3 and action ratio <= 3   -> RUN FIRST (outputs moved, actions kept)
  some |shift| >= 0.3 or action ratio > 3       -> worth running (success may change)
  otherwise                                     -> skip (nothing moves at the first query)

    python scripts/scout_table.py                 # tag from prereg/config.json
    python scripts/scout_table.py --only A6
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default=json.loads((REPO / "prereg" / "config.json").read_text())["tag"])
ap.add_argument("--only", default=None, help="only check runs whose name starts with this, e.g. A6")
A = ap.parse_args()
BASE = Path(os.path.expanduser("~/wam-accel-work/runs"))
N_ACT = 16 * 7


def load(run):
    d, out = BASE / f"{A.tag}_{run}", {}
    f = d / "rollouts.jsonl"
    if not f.exists():
        return out
    for l in f.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        try:
            z = np.load(d / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")
            P, O = np.asarray(z["pred_latent"][0], np.float32), np.asarray(z["obs_latent"][0], np.float32)
            pv = np.asarray(z["action_pair_var"], float) if "action_pair_var" in z.files else np.array([])
            ft = np.asarray(z["features"], np.float32) if "features" in z.files else np.zeros((0,))
            out[r["rollout_id"]] = dict(feat=ft[0] if ft.ndim == 2 and len(ft) else None, feat_all=ft if ft.ndim == 2 else None,
                                        success=bool(r.get("success")), split=r.get("split"), n=int(len(z["value"])), act=np.asarray(z["actions"][0], np.float32), value=float(z["value"][0]),
                                        imag=float(np.sqrt(np.mean(np.square(P[:, 0] - O[:, 0])))),
                                        pair=float(pv[0]) if len(pv) else np.nan)
        except Exception:
            pass
    return out


def shift(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float((b[ok].mean() - a[ok].mean()) / (a[ok].std() + 1e-12)) if ok.sum() >= 5 else float("nan")


a0 = load("A0")
checks = sorted(p.name[len(A.tag) + 1:] for p in BASE.glob(f"{A.tag}_*_check"))
if A.only:
    checks = [c for c in checks if c.startswith(A.only)]
spread = float(np.mean([np.sqrt(2 * N_ACT * v["pair"]) for v in a0.values() if np.isfinite(v["pair"])])) if a0 else float("nan")
print(f"tag {A.tag}: A0 {len(a0)} episodes; A0 two-seed spread of the first action chunk (L2) = {spread:.4f}\n")
# the probe as the pipeline fits it (A0 fit-split episodes, mean feature over the first T queries), applied to first-query features
probe = None
try:
    import sys
    sys.path.insert(0, str(REPO))
    from wamaudit.monitors import Probe
    fit = [v for v in a0.values() if v["split"] == "fit" and v["feat_all"] is not None and len(v["feat_all"])]
    T = int(np.median([v["n"] for v in fit if v["success"]])) if fit else 16
    X = np.stack([v["feat_all"][:T].mean(0) for v in fit])
    y = np.array([not v["success"] for v in fit], float)
    if len(fit) >= 30 and 0 < y.sum() < len(y):
        probe = Probe(16).fit(X, y)
except Exception as e:
    print(f"(probe column unavailable: {e})")
print(f"{'check run':<24}{'n':>4}{'action/spread':>14}{'value':>8}{'imagined':>10}{'diversity':>11}{'features':>10}{'probe':>8}   decision")
for c in checks:
    b = load(c)
    ids = sorted(set(a0) & set(b))
    if len(ids) < 5:
        print(f"{c:<24}{len(ids):>4}   too few shared episodes")
        continue
    ratio = float(np.mean([np.linalg.norm(a0[i]["act"] - b[i]["act"]) for i in ids])) / spread
    sv = shift([a0[i]["value"] for i in ids], [b[i]["value"] for i in ids])
    si = shift([a0[i]["imag"] for i in ids], [b[i]["imag"] for i in ids])
    sd = shift(np.log10([a0[i]["pair"] + 1e-12 for i in ids]), np.log10([b[i]["pair"] + 1e-12 for i in ids]))
    fi = [i for i in ids if a0[i]["feat"] is not None and b[i]["feat"] is not None and a0[i]["feat"].shape == b[i]["feat"].shape]
    if len(fi) >= 10:
        Fa, Fb = np.stack([a0[i]["feat"] for i in fi]), np.stack([b[i]["feat"] for i in fi])
        zf = (Fb.mean(0) - Fa.mean(0)) / (Fa.std(0) + 1e-9)
        sfeat, floor = float(np.sqrt(np.mean(zf ** 2))), float(np.sqrt(2.0 / len(fi)))
    else:
        sfeat, floor = float("nan"), float("nan")
    sp = shift(probe.score(Fa), probe.score(Fb)) if probe is not None and len(fi) >= 10 else float("nan")
    moved = max(abs(x) for x in (sv, si, sd) if np.isfinite(x)) if any(np.isfinite(x) for x in (sv, si, sd)) else 0.0
    if ratio > 20:
        verdict = "BROKEN: do not run"
    elif moved >= 0.3 and ratio <= 3:
        verdict = "RUN FIRST: outputs moved, actions kept"
    elif moved >= 0.3 or ratio > 3:
        verdict = "worth running (success may change)"
    else:
        verdict = "skip: nothing moves at the first query"
    if ratio < 0.02:
        verdict = "IDENTICAL TO A0: the acceleration did not take effect?"
    f = lambda x: f"{x:+.2f}" if np.isfinite(x) else "n/a"
    note = "" if len(ids) >= 40 else "  (few episodes: shifts are +-0.4 at n = 6)"
    ff = (f"{sfeat:.2f}" + ("!" if sfeat > 3 * floor else "")) if np.isfinite(sfeat) else "n/a"
    print(f"{c:<24}{len(ids):>4}{ratio:>14.2f}{f(sv):>8}{f(si):>10}{f(sd):>11}{ff:>10}{f(sp):>8}   {verdict}{note}")
print("\n'features' = RMS over feature dimensions of the shift of the mean block-14 feature, in A0 sd (what the probe reads). Two runs of the same\n"
      "model would give about sqrt(2/n) (0.18 at n = 60); '!' marks more than 3 times that. Added 2026-12-19 after the probe was seen to break\n"
      "under reduced resolution and block skipping; it is shown for information and is not part of the fixed decision rule.")
print("'probe' = shift of the probe's own score at the first query, in A0 sd (positive = reads as more failure-like, i.e. more alarms). Added after\n"
      "the generic feature shift turned out not to separate the cases where the probe's threshold broke (48 px, 4 blocks) from those where\n"
      "it held (1 step, 5 bit). Informational; not part of the fixed rule.")
print("shifts in A0 sd across episodes. 'diversity' n/a = the check ran with one sample per query (--no-extra-sample).")
