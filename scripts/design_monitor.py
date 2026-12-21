"""Design a combined failure monitor on the EXPLORATION runs only, pick one candidate by a fixed rule, and freeze it.
Nothing here reads a confirmation or second-suite episode (tags conf_*, goal_*).

Why these candidates (each follows from a diagnosis in logs/deviations.md):
  - the built-in signals (value, value rise, imagined change) kept their scale under every acceleration tried;
  - the probe adds information (higher detection than the value head at 128 px once its threshold is repaired) but its
    score shifts under reduced resolution; lower-half alignment brought it back;
  - sample disagreement loses its information under 1 step: never used;
  - the observation-based real-change signal shifts under reduced resolution and over-corrects when success drops.
A component marked * goes through the frozen check-then-repair rule before it is combined (alarm-rate change >= 0.07 on
unlabeled episodes -> probe: lower-half alignment; other signals: full quantile alignment; otherwise untouched).

Candidates (z = standardised with mean and sd of the A0 fit split; higher = more failure-like):
  V        M-V                      reference
  V2       M-V2                     reference (the stronger value readout on A0)
  B2       mean z(M-V2, M-I)
  B3       mean z(M-V, M-V2, M-I)
  B2P      mean z(M-V2, M-I, M-P*)
  B2PR     mean z(M-V2, M-I, M-P*, M-R*)
  L4       L2 logistic on z(M-V2, M-I, M-P*, M-R*), fitted on the A0 fit split
Threshold: 0.90 conformal on the A0 fit-split successes of the combined score. Evaluation: eval split.

Selection rule (fixed before this script first ran on real data):
  eligible  = in every success-preserving run (3 steps, caching, 128 px, 1 step) the coverage of the combined score
              under the inherited threshold is within 0.06 of its A0 coverage;
  score     = mean over A0 and all runs with >= 250 episodes of (AUROC - AUROC of V2);
  chosen    = eligible non-reference candidate with the highest score, fewer components on ties within 0.002;
  if its score is below +0.010: no combined monitor is put forward; the frozen file says so.

    python scripts/design_monitor.py            # prints the table, writes prereg/monitor_v1.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

FAKE = "--fake" in sys.argv
sys.argv = [sys.argv[0]] + (["--fake"] if FAKE else [])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_main as RM  # noqa: E402
from wamaudit import metrics as M  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COMP = {"V": ["M-V"], "V2": ["M-V2"], "B2": ["M-V2", "M-I"], "B3": ["M-V", "M-V2", "M-I"],
        "B2P": ["M-V2", "M-I", "M-P"], "B2PR": ["M-V2", "M-I", "M-P", "M-R"], "L4": ["M-V2", "M-I", "M-P", "M-R"]}
REPAIRED = {"M-P", "M-R"}
REFS, KEEP = ("V", "V2"), ("A1_3step", "A7_c21s24", "A5_res128", "A1_1step")
GATE, COV_BAND, MIN_GAIN, QS = 0.07, 0.06, 0.010, np.arange(5, 55, 5)
ALL = sorted({s for v in COMP.values() for s in v})


def lower_map(rt, rs):
    qt, qs = np.percentile(rt, QS), np.percentile(rs, QS)
    if np.ptp(qt) < 1e-12:
        return lambda x: np.asarray(x, float) + (np.median(rs) - np.median(rt))
    a = float(np.clip(np.polyfit(qt, qs, 1)[0], 0.5, 2.0))
    b = float(np.mean(qs - a * qt))
    return lambda x: a * np.asarray(x, float) + b


def logistic(X, y, l2=1.0, it=200):
    X1 = np.c_[X, np.ones(len(X))]
    w = np.zeros(X1.shape[1])
    R = np.eye(len(w)) * l2
    R[-1, -1] = 0.0
    for _ in range(it):
        p = 1 / (1 + np.exp(-X1 @ w))
        H = X1.T @ (X1 * (p * (1 - p))[:, None]) + R
        step = np.linalg.solve(H, X1.T @ (p - y) + R @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def table(rows_a0, rows_b, sig):
    g = lambda d, ids: np.array([d[i]["scores"].get(sig, np.nan) for i in ids], float)
    return g


runs = sorted(p.name[len(RM.TAG) + 1:] for p in RM.RUNS.glob(f"{RM.TAG}_A*")
              if not p.name.endswith("_check") and p.name != f"{RM.TAG}_A0")
runs = [r for r in runs if len(RM.load(r)) >= 250]
if not runs:
    sys.exit("no accelerated exploration run with >= 250 episodes")

# --- fit on A0 (fit split) -------------------------------------------------------------------------------------------
rows0, _ = RM.scored({"A0": "A0"})
a0_all = {r["rollout_id"]: r for r in rows0}
fit0 = [r for r in rows0 if r["split"] == "fit"]
ev0 = [r for r in rows0 if r["split"] == "eval"]
col = lambda rs, s: np.array([r["scores"].get(s, np.nan) for r in rs], float)
mu = {s: float(np.nanmean(col(fit0, s))) for s in ALL}
sd = {s: float(np.nanstd(col(fit0, s)) + 1e-9) for s in ALL}
tau_c = {s: M.conformal_threshold(col([r for r in fit0 if r["success"]], s), 0.90) for s in ALL}
yfit = np.array([not r["success"] for r in fit0], float)
Zfit = np.stack([(col(fit0, s) - mu[s]) / sd[s] for s in COMP["L4"]], 1)
wL = logistic(Zfit, yfit)


def combine(name, cols):
    """cols: {signal: raw score array}"""
    Z = np.stack([(cols[s] - mu[s]) / sd[s] for s in COMP[name]], 1)
    return Z @ wL[:-1] + wL[-1] if name == "L4" else Z.mean(1)


tau = {n: M.conformal_threshold(combine(n, {s: col(fit0, s) for s in ALL})[yfit == 0], 0.90) for n in COMP}
res = {n: {} for n in COMP}   # res[name][setting] = (auroc, coverage, detection)
y0 = np.array([not r["success"] for r in ev0])
for n in COMP:
    x = combine(n, {s: col(ev0, s) for s in ALL})
    res[n]["A0"] = (M.auroc(x, y0), float(np.mean(x[~y0] <= tau[n])), float(np.mean(x[y0] > tau[n])))

# --- accelerated runs: per-component check-then-repair on the unlabeled fit-split episodes, then combine --------------
gates = {}
for run in runs:
    name = run[:2]
    rows, _ = RM.scored({"A0": "A0", name: run})
    a0 = {r["rollout_id"]: r for r in rows if r["setting"] == "A0"}
    b = {r["rollout_id"]: r for r in rows if r["setting"] == name and not r.get("first_chunk_only")}
    ids = sorted(set(a0) & set(b))
    fit = [i for i in ids if a0[i]["split"] == "fit"]
    ev = [i for i in ids if a0[i]["split"] == "eval"]
    g = lambda d, idx, s: np.array([d[i]["scores"].get(s, np.nan) for i in idx], float)
    cols = {}
    for s in ALL:
        x, rt, rs = g(b, ev, s), g(b, fit, s), g(a0, fit, s)
        if s in REPAIRED:
            flagged = abs(float(np.mean(rt > tau_c[s])) - float(np.mean(rs > tau_c[s]))) >= GATE
            gates[(run, s)] = flagged
            if flagged:
                x = np.asarray((lower_map(rt, rs) if s == "M-P" else M.quantile_align(rt, rs))(x), float)
        cols[s] = x
    y = np.array([not b[i]["success"] for i in ev])
    for n in COMP:
        x = combine(n, cols)
        res[n][run] = (M.auroc(x, y), float(np.mean(x[~y] <= tau[n])), float(np.mean(x[y] > tau[n])))

# --- report and select -----------------------------------------------------------------------------------------------
sets = ["A0"] + runs
print(f"tag {RM.TAG}. EXPLORATION ONLY. cells: AUROC  coverage/detection under the threshold inherited from A0 (eval split).")
print(f"{'':8}" + "".join(f"{s:>22}" for s in sets) + f"{'mean AUROC - V2':>18}{'eligible':>10}")
score, elig = {}, {}
for n in COMP:
    score[n] = float(np.mean([res[n][s][0] - res["V2"][s][0] for s in sets]))
    elig[n] = all(abs(res[n][s][1] - res[n]["A0"][1]) <= COV_BAND for s in KEEP if s in res[n])
    print(f"{n:<8}" + "".join(f"   {res[n][s][0]:.3f}  {res[n][s][1]:.2f}/{res[n][s][2]:.2f}  " for s in sets)
          + f"{score[n]:>+18.3f}{'yes' if elig[n] else 'NO':>10}")
print("repair applied to components: " + (", ".join(f"{r}:{s}" for (r, s), f in gates.items() if f) or "none"))
missing = [s for s in KEEP if s not in runs]
if missing:
    print(f"WARNING: success-preserving runs not available for the eligibility test: {missing}")
cands = sorted((n for n in COMP if n not in REFS and elig[n]), key=lambda n: (-round(score[n] / 0.002), len(COMP[n])))
chosen = cands[0] if cands and score[cands[0]] >= MIN_GAIN else None
spec = dict(version="monitor_v1", frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), tag=RM.TAG, runs=runs, chosen=chosen,
            components=COMP.get(chosen), repaired_components=sorted(REPAIRED & set(COMP.get(chosen) or [])),
            mean=mu, sd=sd, logistic_weights=wL.tolist() if chosen == "L4" else None,
            threshold=tau.get(chosen), component_thresholds=tau_c, gate=GATE, lower_half_percentiles=[5, 50],
            reference="V2", reference_threshold=tau["V2"], exploration_score=score, eligible=elig,
            exploration_results={n: {s: [round(float(v), 4) for v in res[n][s]] for s in sets} for n in COMP})
print()
if chosen:
    print(f"CHOSEN: {chosen} = {COMP[chosen]}  (mean AUROC gain over V2 on exploration {score[chosen]:+.3f})")
else:
    why = "no candidate is eligible" if not cands else f"best eligible candidate {cands[0]} gains only {score[cands[0]]:+.3f} (< {MIN_GAIN})"
    print(f"NO COMBINED MONITOR IS PUT FORWARD: {why}. The value readout V2 stays the recommended monitor.")
if not FAKE:
    out = REPO / "prereg" / "monitor_v1.json"
    if out.exists():
        print(f"{out} already exists and is NOT overwritten (the frozen version stands).")
    else:
        out.write_text(json.dumps(spec, indent=1))
        print(f"frozen specification written to {out}. Commit it before any confirmation episode is analysed.")
