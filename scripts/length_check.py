"""Does episode length leak into the monitors? EXPLORATION runs only (tag cam), CPU only, exploratory.

The registered readout is taken at query T = 16, or at an episode's LAST query if it ended earlier. Failures always run to
the step limit, so 'ended before query 16' already means 'succeeded', and a readout at the last query of a finished episode
looks like task completion. Part of every AUROC reported so far may come from that, not from predicting failure.

Clean version: at query H, use only episodes that are still running (n_chunks >= H) and only their first H queries, in the
fit split (standardisation, probe, threshold) and in the eval split. This is the decision a monitor really faces.
Reported per run: number of successes / failures at risk, AUROC of value (V), value rise (V2), imagined change (I), probe (P),
built-in pair (B2 = V2+I) and WAM-Guard's sum without repair (B2P = V2+I+P); difference B2P - V2
with 95% paired bootstrap; coverage/detection of V2 and B2P at 0.90 thresholds from the A0 fit split.
'length only' = AUROC of a rule that knows nothing but whether the episode is still running at query 16.

    python scripts/length_check.py
"""
import sys
from pathlib import Path

import numpy as np

FAKE = "--fake" in sys.argv
sys.argv = [sys.argv[0]] + (["--fake"] if FAKE else [])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_main as RM  # noqa: E402
from wamaudit import metrics as M  # noqa: E402
from wamaudit.monitors import Probe, motion_chunks  # noqa: E402

HS, BOOT = [4, 6, 8, 10, 12, 14, 16], 1000
rng = np.random.default_rng(0)
runs = ["A0"] + sorted(p.name[len(RM.TAG) + 1:] for p in RM.RUNS.glob(f"{RM.TAG}_A*")
                       if not p.name.endswith("_check") and p.name != f"{RM.TAG}_A0" and len(RM.load(p.name[len(RM.TAG) + 1:])) >= 250)
data = {}
for run in runs:
    rows = []
    for r in RM.load(run):
        z = RM.arrays(run, r)
        if z is None or r.get("first_chunk_only"):
            continue
        im, _ = motion_chunks(z, cam=RM.CFG.get("motion_camera", 0))
        rows.append(dict(id=r["rollout_id"], split=r["split"], ok=bool(r["success"]), n=int(r["n_chunks"]),
                         v=np.asarray(r["chunk_value"], float), im=np.asarray(im, float), f=np.asarray(z["features"], float)))
    data[run] = rows
    print(f"loaded {run}: {len(rows)}", file=sys.stderr, flush=True)

print("EXPLORATION ONLY.\n1. How many successes are already over at query 16?")
print(f"   {'run':<12}{'successes':>10}{'over before 16':>16}{'length only: AUROC':>20}")
for run in runs:
    e = [r for r in data[run] if r["split"] == "eval"]
    ok, n = np.array([r["ok"] for r in e]), np.array([r["n"] for r in e])
    print(f"   {run:<12}{ok.sum():>10}{np.mean(n[ok] < 16):>15.0%}{M.auroc((n >= 16).astype(float), ~ok):>18.3f}")

print("\n2. Clean comparison: only episodes still running at query H, only their first H queries")
NAMES = ["V", "V2", "I", "P", "B2", "B2P"]


def raw(rs, H, probe):
    d = dict(V=np.array([-r["v"][H - 1] for r in rs]), V2=np.array([-(r["v"][H - 1] - r["v"][0]) for r in rs]),
             I=np.array([-r["im"][:H].mean() for r in rs]))
    d["P"] = probe.score(np.stack([r["f"][:H].mean(0) for r in rs]))
    return d


for H in HS:
    use = lambda rs, sp: [r for r in rs if r["split"] == sp and r["n"] >= H and min(len(r["v"]), len(r["im"]), len(r["f"])) >= H]
    fit = use(data["A0"], "fit")
    kf = np.array([r["ok"] for r in fit])
    if kf.sum() < 10 or (~kf).sum() < 10:
        print(f"   H = {H}: too few fit episodes ({kf.sum()} successes, {(~kf).sum()} failures)")
        continue
    probe = Probe(16).fit(np.stack([r["f"][:H].mean(0) for r in fit]), (~kf).astype(float))
    F = raw(fit, H, probe)
    mu, sd = {k: F[k].mean() for k in F}, {k: F[k].std() + 1e-9 for k in F}
    comb = lambda d, ks: np.mean([(d[k] - mu[k]) / sd[k] for k in ks], 0)
    add = lambda d: dict(d, B2=comb(d, ("V2", "I")), B2P=comb(d, ("V2", "I", "P")))
    F = add(F)
    tau = {k: M.conformal_threshold(F[k][kf], 0.90) for k in F}
    print(f"\n   H = {H} (fit split: {kf.sum()} successes, {(~kf).sum()} failures at risk)")
    print(f"   {'run':<12}{'succ/fail':>10}" + "".join(f"{k:>7}" for k in NAMES) + f"{'B2P - V2 [95% CI]':>26}{'V2 cov/det':>13}{'B2P cov/det':>13}")
    for run in runs:
        e = use(data[run], "eval")
        k = np.array([r["ok"] for r in e])
        if k.sum() < 8 or (~k).sum() < 8:
            continue
        S = add(raw(e, H, probe))
        d = []
        for _ in range(BOOT):
            b = rng.integers(0, len(k), len(k))
            if 0 < k[b].sum() < len(b):
                d.append(M.auroc(S["B2P"][b], ~k[b]) - M.auroc(S["V2"][b], ~k[b]))
        au = {q: M.auroc(S[q], ~k) for q in NAMES}
        cd = lambda q: f"{np.mean(S[q][k] <= tau[q]):.2f}/{np.mean(S[q][~k] > tau[q]):.2f}"
        print(f"   {run:<12}{f'{k.sum()}/{(~k).sum()}':>10}" + "".join(f"{au[q]:>7.3f}" for q in NAMES)
              + f"   {au['B2P'] - au['V2']:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]{cd('V2'):>13}{cd('B2P'):>13}")
print("\nNo repair is applied, so B2P is not WAM-Guard under reduced resolution. Read efficient methods and A0 first.")
