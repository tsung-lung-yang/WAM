"""Label-free repair of inherited thresholds: which strategy helps where, and which one does harm?  (exploratory, CPU only)

All strategies use only UNLABELED accelerated episodes (the fit-split ids; outcomes are never read for the repair) and are
scored on the eval-split ids. Reference = what A0 itself gets on the same eval ids with its own threshold.

  none       inherited threshold, nothing done
  full       quantile alignment of the whole score distribution onto A0's (the registered P3)
  gated      'full', but only for signals whose overall alarm rate changed by >= 0.07 on the unlabeled episodes
  lower      affine map fitted on the 5th..50th percentiles only. Failures sit in the upper tail, so a change in how many
             episodes fail moves the upper quantiles; the lower half is dominated by successes in both settings.
  g-lower    'lower', gated like 'gated'
  recentre   probe only: re-standardise the block-14 features with the accelerated run's own mean and sd before the probe
             is applied (targets a feature shift directly instead of the score)

Per cell: coverage (successes below threshold, target = A0's) and detection (failures above it).
'ok' = |coverage - A0's| <= 0.05 and detection not more than 0.05 below A0's.  'harm' = worse than doing nothing by more
than 0.05 on either. Summary: for each strategy, how many cells are ok / harmed, and the mean absolute coverage error.

    python scripts/repair.py
    python scripts/repair.py --runs A1_1step A2_5bit A5_res48 A5_res128
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="*", default=None)
ap.add_argument("--min-rollouts", type=int, default=60)
ap.add_argument("--gate", type=float, default=0.07)
ap.add_argument("--fake", action="store_true")
A = ap.parse_args()
sys.argv = [sys.argv[0]] + (["--fake"] if A.fake else [])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_main as RM  # noqa: E402
from wamaudit import metrics as M  # noqa: E402
from wamaudit.monitors import Probe  # noqa: E402

SIG = ["M-V", "M-V2", "M-I", "M-P", "M-A", "M-R"]
NAME = {"M-V": "value", "M-V2": "value rise", "M-I": "imagined", "M-P": "probe", "M-A": "disagreement", "M-R": "real change"}
STRATS = ["none", "full", "gated", "lower", "g-lower", "rule"]
QS = np.arange(5, 55, 5)


def lower_map(ref_t, ref_s):
    """Affine map from the accelerated scale to A0's, fitted on the lower half of both unlabeled distributions."""
    qt, qs = np.percentile(ref_t, QS), np.percentile(ref_s, QS)
    if np.ptp(qt) < 1e-12:
        return lambda x: np.asarray(x, float) + (np.median(ref_s) - np.median(ref_t))
    a, b = np.polyfit(qt, qs, 1)
    a = float(np.clip(a, 0.5, 2.0))
    b = float(np.mean(qs - a * qt))
    return lambda x: a * np.asarray(x, float) + b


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
tally = {s: dict(ok=0, harm=0, harm2=0, err=[], n=0) for s in STRATS + ["recentre"]}
print(f"tag {RM.TAG}. EXPLORATORY. cells show coverage/detection; reference = A0 on the same eval episodes.\n")
for run in runs:
    if len(RM.load(run)) < A.min_rollouts:
        continue
    name = run[:2]
    rows, info = RM.scored({"A0": "A0", name: run})
    T = info["T"]
    a0 = {r["rollout_id"]: r for r in rows if r["setting"] == "A0"}
    b = {r["rollout_id"]: r for r in rows if r["setting"] == name and not r.get("first_chunk_only")}
    ids = sorted(set(a0) & set(b))
    fit_ids = [i for i in ids if a0[i]["split"] == "fit"]
    ev = [i for i in ids if a0[i]["split"] == "eval"]
    e0 = np.array([a0[i]["success"] for i in ev])
    e1 = np.array([b[i]["success"] for i in ev])
    if len(fit_ids) < 20 or e1.sum() < 10 or (~e1).sum() < 10 or (~e0).sum() < 10:
        print(f"=== {run}: too few episodes yet (fit-split {len(fit_ids)}, eval failures A0 {int((~e0).sum())}, here {int((~e1).sum())}) ===\n")
        continue
    fit_ok = [r for r in rows if r["setting"] == "A0" and r["split"] == "fit" and r["success"]]
    print(f"=== {run}: {len(fit_ids)} unlabeled episodes for the repair; eval {len(ev)} (success A0 {e0.mean():.3f}, here {e1.mean():.3f}) ===")
    print(f"   {'signal':<13}{'A0':>12} |" + "".join(f"{s:>13}" for s in STRATS) + " | alarm rate (unlabeled)  gate")

    def judge(strat, c, d, c0, d0, cn, dn):
        ok = abs(c - c0) <= 0.05 and (d0 - d) <= 0.05
        harm = strat != "none" and ((abs(c - c0) - abs(cn - c0)) > 0.05 or (dn - d) > 0.05)
        t = tally[strat]
        # harm2 (added 12/20 after the first real run): measured against A0, not against the inherited threshold's detection,
        # which is inflated whenever that threshold has become too low.
        harm2 = strat != "none" and ((abs(c - c0) - abs(cn - c0)) > 0.05 or (max(0.0, d0 - d) - max(0.0, d0 - dn)) > 0.05)
        t["ok"] += ok; t["harm"] += harm; t["harm2"] += harm2; t["err"].append(abs(c - c0)); t["n"] += 1
        return ("+" if ok else " ") + ("!" if harm2 else " ")

    for s in SIG:
        cal = [r["scores"][s] for r in fit_ok if np.isfinite(r["scores"].get(s, np.nan))]
        x0 = np.array([a0[i]["scores"].get(s, np.nan) for i in ev], float)
        x1 = np.array([b[i]["scores"].get(s, np.nan) for i in ev], float)
        rt = np.array([b[i]["scores"].get(s, np.nan) for i in fit_ids], float)
        rs = np.array([a0[i]["scores"].get(s, np.nan) for i in fit_ids], float)
        if len(cal) < 10 or not all(np.isfinite(v).all() for v in (x0, x1, rt, rs)):
            continue
        tau = M.conformal_threshold(cal, 0.90)
        al0, al1 = float(np.mean(rs > tau)), float(np.mean(rt > tau))
        gate = abs(al1 - al0) >= A.gate
        maps = {"none": lambda x: x, "full": M.quantile_align(rt, rs), "lower": lower_map(rt, rs)}
        maps["gated"] = maps["full"] if gate else maps["none"]
        maps["g-lower"] = maps["lower"] if gate else maps["none"]
        # rule frozen 12/20 17:40: untouched unless flagged; flagged probe -> lower-half; any other flagged signal -> full
        maps["rule"] = maps["none"] if not gate else (maps["lower"] if s == "M-P" else maps["full"])
        c0, d0 = float(np.mean(x0[e0] <= tau)), float(np.mean(x0[~e0] > tau))
        res = {k: (float(np.mean(np.asarray(g(x1))[e1] <= tau)), float(np.mean(np.asarray(g(x1))[~e1] > tau))) for k, g in maps.items()}
        cn, dn = res["none"]
        cells = "".join(f"  {res[k][0]:.2f}/{res[k][1]:.2f}{judge(k, res[k][0], res[k][1], c0, d0, cn, dn)}" for k in STRATS)
        print(f"   {NAME[s]:<13}   {c0:.2f}/{d0:.2f}  |{cells} | {al0:.3f} -> {al1:.3f}        {'ON' if gate else 'off'}")

    # probe-specific: re-centre the features
    try:
        F0 = feats("A0", [a0[i] for i in ids], T)
        F1 = feats(run, [b[i] for i in ids], T)
        a0_all = [r for r in RM.load("A0") if not r.get("error")]
        Ffit = feats("A0", [r for r in a0_all if r["split"] == "fit"], T)
        fr = [r for r in a0_all if r["split"] == "fit" and r["rollout_id"] in Ffit]
        probe = Probe(16).fit(np.stack([Ffit[r["rollout_id"]] for r in fr]), np.array([not r["success"] for r in fr], float))
        tau = M.conformal_threshold(probe.score(np.stack([Ffit[r["rollout_id"]] for r in fr if r["success"]])), 0.90)
        use = [i for i in ev if i in F0 and i in F1]
        u0 = np.array([a0[i]["success"] for i in use]); u1 = np.array([b[i]["success"] for i in use])
        X0, X1 = np.stack([F0[i] for i in use]), np.stack([F1[i] for i in use])
        R = np.stack([F1[i] for i in fit_ids if i in F1])
        R0 = np.stack([F0[i] for i in fit_ids if i in F0])
        Xr = (X1 - R.mean(0)) / (R.std(0) + 1e-6) * (R0.std(0) + 1e-6) + R0.mean(0)
        s0, s1, sr = probe.score(X0), probe.score(X1), probe.score(Xr)
        c0, d0 = float(np.mean(s0[u0] <= tau)), float(np.mean(s0[~u0] > tau))
        cn, dn = float(np.mean(s1[u1] <= tau)), float(np.mean(s1[~u1] > tau))
        cr, dr = float(np.mean(sr[u1] <= tau)), float(np.mean(sr[~u1] > tau))
        mark = judge("recentre", cr, dr, c0, d0, cn, dn)
        print(f"   probe, features re-centred on unlabeled episodes: A0 {c0:.2f}/{d0:.2f} | none {cn:.2f}/{dn:.2f} | recentre {cr:.2f}/{dr:.2f}{mark}"
              f"   (AUROC none {M.auroc(s1, ~u1):.3f}, recentred {M.auroc(sr, ~u1):.3f})")
    except Exception as e:
        print(f"   (feature re-centring not available: {e})")
    print()

print("'+' = within 0.05 of A0's coverage and detection not more than 0.05 below A0's;  '!' = further from A0 than doing nothing, by more than 0.05 (coverage error, or detection shortfall below A0).")
print(f"{'strategy':<10}{'cells':>6}{'ok':>5}{'harmed(vs A0)':>15}{'harmed(old rule)':>18}{'mean |coverage error|':>24}")
for s in STRATS + ["recentre"]:
    t = tally[s]
    if t["n"]:
        print(f"{s:<10}{t['n']:>6}{t['ok']:>5}{t['harm2']:>15}{t['harm']:>18}{np.mean(t['err']):>24.3f}")
print("coverage error alone flatters strategies that buy coverage by giving up detection: read it together with 'harmed'.")
