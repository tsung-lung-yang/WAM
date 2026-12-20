"""Repair, second pass (exploratory, CPU only). Three additions to scripts/repair.py:

 1. Tolerance from measured run-to-run variation instead of a fixed 0.05: the 3-step run changes nothing that anyone
    expects to matter, so the largest coverage difference and the largest detection shortfall it shows against A0
    (inherited thresholds, six signals) are the bands. Floors of 0.03 so a lucky reference run cannot make them zero.
 2. Value-anchored alignment ('anchor'): the value head's scale has transferred in every run so far. Keep only episodes
    whose value score is at or below the A0 fit-split median (the confident half, mostly successes) in BOTH the A0 and the
    accelerated unlabeled sets, and quantile-align the other signals on those subsets. Meant to stop a change in success
    rate from being 'repaired' away. Not applied to the two value signals (circular). 'g-anchor' = only when the alarm-rate
    gate (0.07) fires.
 3. Cost in labels: re-fit the 0.90 conformal threshold on n labeled accelerated episodes (n = 10, 20, 30, 50, all),
    200 random draws from the fit split; mean coverage/detection and the share of draws inside the bands.

'ok'   = |coverage - A0's| <= band_c and detection not more than band_d below A0's.
'harm' = further from A0 than doing nothing by more than the band (coverage error, or detection shortfall).

    python scripts/repair2.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="*", default=None)
ap.add_argument("--noise-run", default="A1_3step")
ap.add_argument("--min-rollouts", type=int, default=60)
ap.add_argument("--gate", type=float, default=0.07)
ap.add_argument("--draws", type=int, default=200)
ap.add_argument("--fake", action="store_true")
A = ap.parse_args()
sys.argv = [sys.argv[0]] + (["--fake"] if A.fake else [])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_main as RM  # noqa: E402
from wamaudit import metrics as M  # noqa: E402

SIG = ["M-V", "M-V2", "M-I", "M-P", "M-A", "M-R"]
NAME = {"M-V": "value", "M-V2": "value rise", "M-I": "imagined", "M-P": "probe", "M-A": "disagreement", "M-R": "real change"}
NS = [10, 20, 30, 50]
QS = np.arange(5, 55, 5)
rng = np.random.default_rng(0)


def lower_map(rt, rs):
    qt, qs = np.percentile(rt, QS), np.percentile(rs, QS)
    if np.ptp(qt) < 1e-12:
        return lambda x: np.asarray(x, float) + (np.median(rs) - np.median(rt))
    a = float(np.clip(np.polyfit(qt, qs, 1)[0], 0.5, 2.0))
    b = float(np.mean(qs - a * qt))
    return lambda x: a * np.asarray(x, float) + b


def cd(x, ok, tau):
    return float(np.mean(x[ok] <= tau)), float(np.mean(x[~ok] > tau))


def load(run):
    """per signal: everything needed, or None if the run is not usable yet"""
    name = run[:2]
    rows, _ = RM.scored({"A0": "A0", name: run})
    a0 = {r["rollout_id"]: r for r in rows if r["setting"] == "A0"}
    b = {r["rollout_id"]: r for r in rows if r["setting"] == name and not r.get("first_chunk_only")}
    ids = sorted(set(a0) & set(b))
    fit = [i for i in ids if a0[i]["split"] == "fit"]
    ev = [i for i in ids if a0[i]["split"] == "eval"]
    e0 = np.array([a0[i]["success"] for i in ev]); e1 = np.array([b[i]["success"] for i in ev])
    if len(fit) < 20 or e1.sum() < 10 or (~e1).sum() < 10 or (~e0).sum() < 10:
        return None
    fit_ok = [r for r in rows if r["setting"] == "A0" and r["split"] == "fit" and r["success"]]
    a0fit = [r for r in rows if r["setting"] == "A0" and r["split"] == "fit"]
    g = lambda d, idx, s: np.array([d[i]["scores"].get(s, np.nan) for i in idx], float)
    out = dict(n_fit=len(fit), n_ev=len(ev), s0=float(e0.mean()), s1=float(e1.mean()), e0=e0, e1=e1, sig={},
               lab=np.array([b[i]["success"] for i in fit]))
    vmed = float(np.median([r["scores"]["M-V"] for r in a0fit]))
    out["anc_t"], out["anc_s"] = g(b, fit, "M-V") <= vmed, g(a0, fit, "M-V") <= vmed
    for s in SIG:
        cal = [r["scores"][s] for r in fit_ok if np.isfinite(r["scores"].get(s, np.nan))]
        v = dict(x0=g(a0, ev, s), x1=g(b, ev, s), rt=g(b, fit, s), rs=g(a0, fit, s))
        if len(cal) < 10 or not all(np.isfinite(q).all() for q in v.values()):
            continue
        v["tau"] = M.conformal_threshold(cal, 0.90)
        out["sig"][s] = v
    return out


runs = A.runs
if runs is None:
    runs = sorted(p.name[len(RM.TAG) + 1:] for p in RM.RUNS.glob(f"{RM.TAG}_A*")
                  if not p.name.endswith("_check") and p.name != f"{RM.TAG}_A0")
runs = [r for r in runs if len(RM.load(r)) >= A.min_rollouts]

# 1. bands from the reference run
band_c = band_d = 0.05
ref = load(A.noise_run) if A.noise_run in runs else None
if ref:
    dc, dd = [], []
    for s, v in ref["sig"].items():
        c0, d0 = cd(v["x0"], ref["e0"], v["tau"]); c1, d1 = cd(v["x1"], ref["e1"], v["tau"])
        dc.append(abs(c1 - c0)); dd.append(max(0.0, d0 - d1))
    band_c, band_d = max(0.03, max(dc)), max(0.03, max(dd))
    print(f"bands from {A.noise_run} (inherited thresholds, {len(dc)} signals): coverage +-{band_c:.3f}, detection shortfall {band_d:.3f}")
else:
    print(f"{A.noise_run} not available: bands fall back to 0.05 / 0.05")
print(f"tag {RM.TAG}. EXPLORATORY. cells = coverage/detection; '+' ok, '!' harm (see header of this file).\n")

STR = ["none", "rule", "anchor", "g-anchor"]
tally = {k: dict(ok=0, harm=0, n=0) for k in STR + [f"n={n}" for n in NS] + ["n=all"]}
for run in runs:
    if run == A.noise_run:
        continue
    D = load(run)
    if D is None:
        print(f"=== {run}: too few episodes yet ===\n"); continue
    print(f"=== {run}: {D['n_fit']} unlabeled/labelable episodes; eval {D['n_ev']} (success A0 {D['s0']:.3f}, here {D['s1']:.3f}); "
          f"anchor subsets {int(D['anc_s'].sum())} (A0) / {int(D['anc_t'].sum())} ===")
    print(f"   {'signal':<13}{'A0':>10} |" + "".join(f"{k:>12}" for k in STR) + " |" + "".join(f"{'n=' + str(n):>17}" for n in NS) + f"{'n=all':>12}  gate")
    e0, e1, lab = D["e0"], D["e1"], D["lab"]
    for s, v in D["sig"].items():
        tau, x1 = v["tau"], v["x1"]
        gate = abs(float(np.mean(v["rt"] > tau)) - float(np.mean(v["rs"] > tau))) >= A.gate
        ident = lambda x: x
        full = M.quantile_align(v["rt"], v["rs"])
        rule = ident if not gate else (lower_map(v["rt"], v["rs"]) if s == "M-P" else full)
        if s in ("M-V", "M-V2") or D["anc_t"].sum() < 15 or D["anc_s"].sum() < 15:
            anchor = ident
        else:
            anchor = M.quantile_align(v["rt"][D["anc_t"]], v["rs"][D["anc_s"]])
        maps = {"none": ident, "rule": rule, "anchor": anchor, "g-anchor": anchor if gate else ident}
        c0, d0 = cd(v["x0"], e0, tau)
        cn, dn = cd(x1, e1, tau)

        def marks(key, c, d):
            ok = abs(c - c0) <= band_c and (d0 - d) <= band_d
            harm = key != "none" and ((abs(c - c0) - abs(cn - c0)) > band_c or (max(0.0, d0 - d) - max(0.0, d0 - dn)) > band_d)
            t = tally[key]; t["ok"] += ok; t["harm"] += harm; t["n"] += 1
            return ("+" if ok else " ") + ("!" if harm else " ")

        line = ""
        for k in STR:
            c, d = cd(np.asarray(maps[k](x1), float), e1, tau)
            line += f"  {c:.2f}/{d:.2f}{marks(k, c, d)}"
        lab_line = ""
        for n in NS + [len(lab)]:
            res = []
            for _ in range(1 if n >= len(lab) else A.draws):
                idx = np.arange(len(lab)) if n >= len(lab) else rng.choice(len(lab), n, replace=False)
                okv = v["rt"][idx][lab[idx]]
                if len(okv) < 3:
                    continue
                res.append(cd(x1, e1, M.conformal_threshold(okv, 0.90)))
            if not res:
                lab_line += f"{'-':>17}"; continue
            r = np.array(res); c, d = r[:, 0].mean(), r[:, 1].mean()
            inside = float(np.mean((np.abs(r[:, 0] - c0) <= band_c) & ((d0 - r[:, 1]) <= band_d)))
            key = "n=all" if n >= len(lab) else f"n={n}"
            m = marks(key, c, d)
            lab_line += (f"  {c:.2f}/{d:.2f}{m}" if n >= len(lab) else f"  {c:.2f}/{d:.2f}{m}{inside:4.0%}")
        print(f"   {NAME[s]:<13} {c0:.2f}/{d0:.2f} |{line} |{lab_line}  {'ON' if gate else 'off'}")
    print()

print(f"bands: coverage +-{band_c:.3f}, detection shortfall {band_d:.3f}.  '+' ok;  '!' further from A0 than doing nothing.")
print("label columns: mean over random draws of n labeled episodes; the percentage is the share of single draws that land inside the bands.")
print(f"{'strategy':<10}{'cells':>6}{'ok':>5}{'harmed':>8}")
for k, t in tally.items():
    if t["n"]:
        print(f"{k:<10}{t['n']:>6}{t['ok']:>5}{t['harm']:>8}")
