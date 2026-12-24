"""Clean comparison and explanation of the combined monitor. CPU only.

Clean = at query H only episodes that are still running (n_chunks >= H) and only their first H queries, for the fit
(standardisation, probe, thresholds), for the label-free steps and for every reported number. Whether an episode is still
running is known in use, so no outcome is needed for it. Reason: logs/deviations.md, 2026-12-22 16:00 and 17:15.

H = T (median length of successful A0 fit episodes) is the main result; 3T/4 and T/2 are reported next to it.
Monitors: value V, value rise V2, imagined change I, probe P, alone and without repair; WAM-Guard v1 (V2 + I + P, probe
realigned when the label-free check flags it) and v2 (probe left out when flagged).

Rules, fixed 2026-12-22 17:15 for --set conf and --set goal (neither had been looked at in this form):
  C1  mean over settings of AUROC(monitor) - AUROC(s) has a 95% paired interval above 0 for EVERY single signal s in
      {V, V2, I, P}. So the reference is the strongest single signal, whichever it is.
  C2  the same for detection at the inherited thresholds, and mean coverage is not more than 0.05 below that of any s.
  Both are given over all settings and over the efficient methods only (1 step, 3 steps, caching, 5 bit).
Section 3 explains why combining helps; it is descriptive.
Added 2026-12-22 17:21, after the exploration output of this script and before --set conf or --set goal:
  C3  detection at MATCHED false alarms: every monitor's threshold is put where 10% of the running successes of that
      setting raise an alarm (needs outcomes, so it measures ranking quality at a useful operating point, not deployment).
      Same rule as C1: 95% paired interval above 0 against every single signal. C1 and C2 are unchanged.
  M1-M4  predictions about why combining helps, read from the exploration output (section 5).

    python scripts/clean_analysis.py --set explore    # exploration runs (tag cam)
    python scripts/clean_analysis.py --set conf       # after scripts/confirm_analysis.py; refuses while runs are incomplete
    python scripts/clean_analysis.py --set conf --all200    # secondary, added 2026-12-22 17:42, before any clean number of this set
    python scripts/clean_analysis.py --set conf --peek      # early look, added 2026-12-22 20:00: label-free half only
    python scripts/clean_analysis.py --set goal       # after scripts/suite2_analysis.py; also needs the committed version 2
"""
import argparse
import csv
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--set", choices=("explore", "conf", "goal", "object", "spatial", "robocasa"), required=True)
ap.add_argument("--fake", action="store_true")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--all200", action="store_true", help="--set conf only: evaluate on all 200 episodes")
ap.add_argument("--peek", action="store_true", help="--set conf only: early look at the label-free half and at finished settings only; never touches the evaluation half")
A = ap.parse_args()
sys.argv = [sys.argv[0]] + (["--fake"] if A.fake else [])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_main as RM  # noqa: E402
from wamaudit import metrics as M  # noqa: E402
from wamaudit.combine import BUILTIN, FULL, Combined  # noqa: E402
from wamaudit.failures import classify_failure, extract_features  # noqa: E402
from wamaudit.monitors import Probe, motion_chunks, window_T  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
F_ = "_fake" if A.fake else ""
LABEL = {"A0": "A0", "A1_1step": "1 step", "A1_3step": "3 steps", "A7_c21s24": "caching", "A2_5bit": "5 bit",
         "A5_res128": "128 px", "A5_res48": "48 px", "A0n": "A0 noise 2"}
EFF = ("A1_1step", "A1_3step", "A7_c21s24", "A2_5bit")
NEW = ("goal", "object", "spatial", "robocasa")  # suites after the first: everything is re-fitted on their own A0 fit split
SETS = {"explore": ["A0", "A1_1step", "A1_3step", "A7_c21s24", "A2_5bit", "A5_res128", "A5_res48"],
        "conf": ["A0", "A0n", "A1_1step", "A7_c21s24", "A2_5bit", "A5_res128", "A5_res48"],
        **{k: ["A0", "A1_1step", "A7_c21s24", "A5_res128", "A5_res48"] for k in NEW}}[A.set]
SINGLE, WG = ("M-V", "M-V2", "M-I", "M-P"), ("v1", "v2")
SHOW = {"M-V": "V", "M-V2": "V2", "M-I": "I", "M-P": "P", "v1": "WG1", "v2": "WG2"}
rng, CFG = np.random.default_rng(0), RM.CFG
read = lambda f: list(csv.DictReader(open(REPO / "prereg" / f)))


def load(tag, name):
    d = RM.RUNS / f"{tag}_{name}"
    f = d / "rollouts.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    return d, [r for r in rows if not r.get("first_chunk_only")]


def slim(d, rows):
    """rollout_id -> only what is needed (arrays are large)."""
    out = {}
    for r in rows:
        try:
            z = np.load(d / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")
        except Exception:
            continue
        im, _ = motion_chunks(z, cam=CFG.get("motion_camera", 0))
        kind = None
        if not r["success"]:
            try:
                kind = classify_failure(extract_features(r["goal"], z))
            except Exception:
                kind = "other"
        q = dict(ok=bool(r["success"]), n=int(r["n_chunks"]), v=np.asarray(r["chunk_value"], float), im=np.asarray(im, float),
                 f=np.asarray(z["features"], float), kind=kind)
        if min(len(q["v"]), len(q["im"]), len(q["f"])) >= q["n"]:
            out[r["rollout_id"]] = q
    return out


# ------------------------------------------------------------------------------------------------- data and refusals
tag = {"explore": RM.TAG, "conf": "conf" + F_, **{k: k + F_ for k in NEW}}[A.set]
man = read("manifest.csv" if A.set == "explore" or A.fake else {"conf": "confirm_manifest.csv", "goal": "suite2_manifest.csv", "object": "object_manifest.csv", "spatial": "spatial_manifest.csv", "robocasa": "robocasa_manifest.csv"}[A.set])
if A.set == "conf":
    if A.fake:
        man = man[:200]
    half, seen, U, E = len(man) // len({m["task_id"] for m in man}) // 2, {}, [], []
    for m in man:
        seen[m["task_id"]] = seen.get(m["task_id"], 0) + 1
        (U if seen[m["task_id"]] <= half else E).append(m["rollout_id"])
    if A.all200:
        E = U + E
    if A.peek:
        E = list(U)
else:
    U, E = ([m["rollout_id"] for m in man if m["split"] == s] for s in ("fit", "eval"))
raw = {n: load(tag, n) for n in SETS}
if A.fake:  # rehearse with whatever synthetic runs exist
    SETS = [n for n in SETS if len(raw[n][1]) >= len(man)]
if A.peek:
    if A.set != "conf" or A.all200:
        sys.exit("--peek is only for --set conf, without --all200")
    keep = {m["rollout_id"] for m in man} & set(E)
    SETS = [n for n in SETS if len(raw[n][1]) >= len(man)]
    raw = {n: (raw[n][0], [r for r in raw[n][1] if r["rollout_id"] in keep]) for n in SETS}  # the evaluation half is not even loaded
if not A.peek and any(len(raw[n][1]) < len(man) for n in SETS):
    sys.exit("incomplete: " + ", ".join(f"{LABEL[n]} {len(raw[n][1])}/{len(man)}" for n in SETS))
if A.set in NEW and not A.fake:
    g = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    ok_ = [f for f in ("prereg/monitor_v2.json", "prereg/no_monitor_v2.md") if g("log", "-1", "--format=%h", "--", f) and not g("status", "--porcelain", "--", f)]
    if not ok_:
        sys.exit("version 2 (or its absence) is not committed yet: no monitor number of this suite may be computed.")
D = {}
for n in SETS:
    D[n] = slim(*raw[n])
    print(f"loaded {LABEL[n]}: {len(D[n])}/{len(man)}", file=sys.stderr, flush=True)
if A.set == "conf":  # nothing is fitted on confirmation episodes: the fit episodes are those of the exploration A0
    fd, fr = load(RM.TAG, "A0")
    ids = {m["rollout_id"] for m in read("manifest.csv") if m["split"] == "fit"}
    FIT = slim(fd, [r for r in fr if r["rollout_id"] in ids])
else:
    FIT = {i: D["A0"][i] for i in U if i in D["A0"]}
T = window_T([dict(success=q["ok"], n_chunks=q["n"]) for q in FIT.values()])
E = np.array(E)
print({"explore": "EXPLORATION RUNS: the signals were chosen here, so these numbers are optimistic.",
       "conf": "CONFIRMATION RUNS, clean comparison (added 12/22, not part of the 12/21 registration).",
       "goal": "SECOND SUITE, clean comparison (rules fixed 12/22, before any episode of it).",
       "object": "LIBERO-OBJECT, clean comparison.", "spatial": "LIBERO-SPATIAL, clean comparison.",
       "robocasa": "ROBOCASA, clean comparison."}[A.set])
if A.peek:
    print("EARLY LOOK on the 100 label-free episodes, finished settings only. The 100 evaluation episodes were not loaded. NOT a test.")
if A.all200:
    print("SECONDARY: evaluated on all 200 episodes; the label-free steps still use only the first 10 per task, without outcomes.")
print(f"T = {T}; fit episodes {len(FIT)}, label-free episodes {len(U)}, evaluation episodes {len(E)}")


def raw_signals(qs, H, probe):
    x = {"M-V": np.array([-q["v"][H - 1] for q in qs]), "M-V2": np.array([-(q["v"][H - 1] - q["v"][0]) for q in qs]),
         "M-I": np.array([-q["im"][:H].mean() for q in qs]),
         "M-P": probe.score(np.stack([q["f"][:H].mean(0) for q in qs])) if qs else np.zeros(0)}
    return x


def study(H):
    """Scores at query H. Returns {setting: {monitor: scores over E, nan = not running}}, thresholds, flags."""
    run = lambda src, ids: [src[i] for i in ids if i in src and src[i]["n"] >= H]
    fit = run(FIT, FIT)
    ok = np.array([q["ok"] for q in fit])
    if min(ok.sum(), (~ok).sum()) < 10:
        return None
    probe = Probe(CFG.get("probe_pcs", 16)).fit(np.stack([q["f"][:H].mean(0) for q in fit]), (~ok).astype(float))
    xf = raw_signals(fit, H, probe)
    if A.fake:  # synthetic scores separate perfectly
        nz = {s: 1.5 * xf[s].std() for s in SINGLE}
        base = raw_signals
        sig = lambda qs: {s: v + rng.normal(0, nz[s], len(v)) for s, v in base(qs, H, probe).items()}
        xf = {s: v + rng.normal(0, nz[s], len(v)) for s, v in xf.items()}
    else:
        sig = lambda qs: raw_signals(qs, H, probe)
    C = Combined(xf, ok)
    tau = {s: M.conformal_threshold(xf[s][ok], 0.90) for s in SINGLE}
    u0 = sig(run(D["A0"], U))
    S, TH, flag = {}, {}, {}
    for n in SETS:
        on = np.array([i in D[n] and D[n][i]["n"] >= H for i in E])
        x = sig([D[n][i] for i in E[on]])
        un = (sig(run(D[n], U)), u0) if n != "A0" else (None, None)
        res = {s: x[s] for s in SINGLE}
        TH[n] = dict(tau)
        for m in WG:
            res[m], TH[n][m], flag[n] = getattr(C, m)(x, *un)
        S[n] = {}
        for k, v in res.items():
            S[n][k] = np.full(len(E), np.nan)
            S[n][k][on] = v
        S[n]["on"] = on
        S[n]["ok"] = np.array([D[n][i]["ok"] if i in D[n] else False for i in E])
        S[n]["z"] = {s: (x[s] - C.mu[s]) / C.sd[s] for s in FULL}
    return dict(H=H, S=S, TH=TH, flag=flag, n_fit=(int(ok.sum()), int((~ok).sum())))


def stat(R, n, m, k):
    s = R["S"][n]
    k = k[s["on"][k]]
    v, ok = s[m][k], s["ok"][k]
    if ok.sum() < 5 or (~ok).sum() < 5:
        return (np.nan,) * 4
    t = R["TH"][n][m]
    return M.auroc(v, ~ok), float(np.mean(v[~ok] > t)), float(np.mean(v[ok] <= t)), float(np.mean(v[~ok] > np.quantile(v[ok], 0.90)))


ALL, verdict = np.arange(len(E)), {}


def compare(R, main):
    H = R["H"]
    print(f"\n   H = {H}{' (main)' if main else ''}; fit: {R['n_fit'][0]} successes, {R['n_fit'][1]} failures still running")
    print(f"   {'AUROC, coverage/detection':<12}\n   {'':<11}{'succ/fail':>10}" + "".join(f"{SHOW[m]:>17}" for m in SINGLE + WG) + "  probe flagged")
    P = {(n, m): stat(R, n, m, ALL) for n in SETS for m in SINGLE + WG}
    for n in SETS:
        s = R["S"][n]
        a, b = int((s["on"] & s["ok"]).sum()), int((s["on"] & ~s["ok"]).sum())
        print(f"   {LABEL[n]:<11}{f'{a}/{b}':>10}" + "".join(f"{P[(n, m)][0]:>7.3f} {P[(n, m)][2]:.2f}/{P[(n, m)][1]:.2f}" for m in SINGLE + WG) + f"  {'yes' if R['flag'][n] else 'no'}")
    print("   detection when every monitor is set to 10% false alarms in that setting")
    for n in SETS:
        print(f"   {LABEL[n]:<21}" + "".join(f"{P[(n, m)][3]:>17.2f}" for m in SINGLE + WG))
    B = [rng.integers(0, len(E), len(E)) for _ in range(A.boot if main else min(A.boot, 1000))]
    Q = {(n, m): np.array([stat(R, n, m, k) for k in B]) for n in SETS for m in SINGLE + WG}
    for name, ss in (("all settings", SETS), ("efficient methods", [n for n in SETS if n in EFF])):
        print(f"   mean over {name}: WAM-Guard minus each single signal [95% CI]")
        for m in WG:
            au, de, co, ma = [], [], [], []
            for s in SINGLE:
                pt = np.mean([np.subtract(P[(n, m)], P[(n, s)]) for n in ss], 0)
                bs = np.mean([Q[(n, m)] - Q[(n, s)] for n in ss], 0)
                lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
                au.append(lo[0] > 0), de.append(lo[1] > 0), co.append(pt[2] >= -0.05), ma.append(lo[3] > 0)
                print(f"      {SHOW[m]} - {SHOW[s]:<3} AUROC {pt[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]   detection {pt[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]   coverage {pt[2]:+.3f} [{lo[2]:+.3f}, {hi[2]:+.3f}]   matched detection {pt[3]:+.3f} [{lo[3]:+.3f}, {hi[3]:+.3f}]")
            if main:
                verdict[f"{SHOW[m]} C1 AUROC above every single signal, {name}"] = all(au)
                verdict[f"{SHOW[m]} C2 detection above every single signal, coverage at most 0.05 lower, {name}"] = all(de) and all(co)
                verdict[f"{SHOW[m]} C3 detection at 10% false alarms above every single signal, {name}"] = all(ma)


HS = [T] + [h for h in (round(3 * T / 4), T // 2) if h >= 3]
print("\n1. How much of the earlier numbers came from finished episodes? Successes already over before query T:")
print("   " + ", ".join(f"{LABEL[n]} {np.mean([D[n][i]['n'] < T for i in E if i in D[n] and D[n][i]['ok']]):.0%}" for n in SETS))
print("\n2. WAM-Guard against single signals, only episodes still running")
RS = {}
for j, H in enumerate(HS):
    RS[H] = study(H)
    if RS[H] is None:
        print(f"\n   H = {H}: too few fit episodes")
    else:
        compare(RS[H], j == 0)
R = RS[T]
if R is None:
    sys.exit()

print(f"\n3. Why does combining help? (H = {T}; V2, I, P unrepaired; descriptive)")
G = {"A0": ["A0"], "efficient": [n for n in SETS if n in EFF]}
if any(R["flag"][n] for n in G["efficient"]):
    print("   note: the probe is flagged in " + ", ".join(LABEL[n] for n in G["efficient"] if R["flag"][n]) + "; its unrepaired threshold is off there")


def pool(names):
    o = [(R["S"][n]["ok"][R["S"][n]["on"]], R["S"][n]["z"], {m: R["S"][n][m][R["S"][n]["on"]] > R["TH"][n][m] for m in SINGLE + WG},
          [D[n][i]["kind"] for i in E[R["S"][n]["on"]]], R["S"][n]["v1"][R["S"][n]["on"]]) for n in names]
    ok = np.concatenate([a[0] for a in o])
    return ok, {s: np.concatenate([a[1][s] for a in o]) for s in FULL}, {m: np.concatenate([a[2][m] for a in o]) for m in SINGLE + WG}, np.array(sum([a[3] for a in o], []), object)


rank = lambda v: np.argsort(np.argsort(v)).astype(float)
for g, names in G.items():
    ok, z, al, kind = pool(names)
    print(f"\n   --- {g}: {ok.sum()} successes, {(~ok).sum()} failures" + ("" if g == "A0" else f" (same episodes under {len(names)} settings, so not independent)"))
    print("   3a rank correlation between signals (near 0 = errors are independent)")
    for a, b in (("M-V2", "M-I"), ("M-V2", "M-P"), ("M-I", "M-P")):
        print(f"      {SHOW[a]:<3}{SHOW[b]:<3} successes {np.corrcoef(rank(z[a][ok]), rank(z[b][ok]))[0, 1]:+.2f}   failures {np.corrcoef(rank(z[a][~ok]), rank(z[b][~ok]))[0, 1]:+.2f}")
    print("   3b which alarms fire (V2, I, P at their own thresholds); last column: share of these that WAM-Guard v1 also alarms on")
    print(f"      {'alarms from':<12}{'failures':>10}{'WG1':>6}{'successes':>12}{'WG1':>6}")
    for c in sorted(product((0, 1), repeat=3), key=lambda c: (sum(c), c)):
        hit = np.all([al[s] == bool(b) for s, b in zip(FULL, c)], 0)
        nm = "+".join(SHOW[s] for s, b in zip(FULL, c) if b) or "none"
        cell = lambda k: f"{(hit & k).sum() / k.sum():>6.0%}" + (f" {al['v1'][hit & k].mean():>5.0%}" if (hit & k).any() else "     -")
        print(f"      {nm:<12}{cell(~ok):>16}{cell(ok):>18}")
    print("   3c separation d' = (mean failure - mean success) / sd; combined d' if errors were independent, and as observed")
    d = lambda v: (v[~ok].mean() - v[ok].mean()) / np.sqrt((v[ok].var() + v[~ok].var()) / 2)
    var = {s: (z[s][ok].var() + z[s][~ok].var()) / 2 for s in FULL}
    gap = sum(z[s][~ok].mean() - z[s][ok].mean() for s in FULL)
    print("      " + "  ".join(f"{SHOW[s]} {d(z[s]):.2f}" for s in FULL) + f"   combined: independent {gap / np.sqrt(sum(var.values())):.2f}, observed {d(sum(z[s] for s in FULL)):.2f}")
    print("   3d AUROC of the mean when one signal is left out")
    au = lambda ss: M.auroc(sum(z[s] for s in ss), ~ok)
    print(f"      all three {au(FULL):.3f}   " + "   ".join(f"without {SHOW[s]} {au([q for q in FULL if q != s]):.3f}" for s in FULL))
    print("   3e detection by failure type (heuristic labels from the simulator state)")
    print(f"      {'type':<15}{'n':>5}" + "".join(f"{SHOW[m]:>6}" for m in ("M-V2", "M-I", "M-P", "v1", "v2")))
    for k in sorted({q for q in kind if q}, key=lambda q: -np.sum(kind == q)):
        hit = kind == k
        print(f"      {k:<15}{hit.sum():>5}" + "".join(f"{al[m][hit].mean():>6.0%}" for m in ("M-V2", "M-I", "M-P", "v1", "v2")) + ("   (few)" if hit.sum() < 10 else ""))
print("\n4. Rules C1, C2 and C3 at H = T" + (" (exploration: not a test)" if A.set == "explore" else " (early look: not a test)" if A.peek else ""))
for k, v in verdict.items():
    print(f"   {'HOLDS' if v else 'fails':<6} {k}")

print("\n5. Predictions about the mechanism (H = T; episodes resampled as a whole, all their settings together)")
VISIBLE, STUCK = ("drop", "collision"), ("grasp_fail", "timeout_stall", "placement")


def table(names):
    c = {k: [] for k in ("e", "ok", "kind", *FULL, "aI", "aP")}
    for n in names:
        s = R["S"][n]
        on = s["on"]
        c["e"].append(np.flatnonzero(on)), c["ok"].append(s["ok"][on])
        c["kind"].append(np.array([D[n][i]["kind"] or "" for i in E[on]], object))
        for q in FULL:
            c[q].append(s["z"][q])
        for q, m in (("aI", "M-I"), ("aP", "M-P")):  # alarms at 10% false alarms in this setting, so the two are comparable
            v = s[m][on]
            c[q].append(v > np.quantile(v[s["ok"][on]], 0.90))
    return {k: np.concatenate(v) for k, v in c.items()}


def facts(t, k):
    ok, x = t["ok"][k], {q: t[q][k] for q in FULL}
    r = [abs(np.corrcoef(rank(x[a][g_]), rank(x[b][g_]))[0, 1]) for a, b in (("M-V2", "M-I"), ("M-V2", "M-P"), ("M-I", "M-P")) for g_ in (ok, ~ok)]
    v = {q: (x[q][ok].var() + x[q][~ok].var()) / 2 for q in FULL}
    tot = sum(x[q] for q in FULL)
    seen_ = np.sqrt((tot[ok].var() + tot[~ok].var()) / 2)
    df = lambda kinds: (lambda h: np.mean(t["aI"][k][h]) - np.mean(t["aP"][k][h]) if h.any() else np.nan)(np.isin(t["kind"][k], kinds) & ~ok)
    loss = lambda q: M.auroc(tot, ~ok) - M.auroc(tot - x[q], ~ok)
    return [max(r), np.sqrt(sum(v.values())) / seen_, df(VISIBLE), df(STUCK), loss("M-V2"), loss("M-I"), loss("M-P")]


NAMES = ["M1 largest |rank correlation| between two signals (predicted below 0.40)",
         "M2 observed d' of the sum / d' if errors were independent (predicted 0.85 to 1.15)",
         "M3a drop, collision: detection of I minus P, both at 10% false alarms (predicted above 0)",
         "M3b failed grasp, stall, placement: the same difference (predicted below 0)",
         "M4 AUROC lost without V2", "M4 AUROC lost without I (predicted above 0)", "M4 AUROC lost without P (predicted above 0)"]
RULE = [lambda p, lo, hi: p < 0.40, lambda p, lo, hi: 0.85 <= p <= 1.15, lambda p, lo, hi: lo > 0, lambda p, lo, hi: hi < 0,
        None, lambda p, lo, hi: lo > 0, lambda p, lo, hi: lo > 0]
for g, names in G.items():
    t = table(names)
    where = [np.flatnonzero(t["e"] == e) for e in range(len(E))]
    p = facts(t, np.arange(len(t["e"])))
    bs = []
    for _ in range(min(A.boot, 1000)):
        k = np.concatenate([where[e] for e in rng.integers(0, len(E), len(E))])
        if 5 < t["ok"][k].sum() < len(k) - 5:
            bs.append(facts(t, k))
    lo, hi = np.nanpercentile(np.array(bs, float), 2.5, axis=0), np.nanpercentile(np.array(bs, float), 97.5, axis=0)
    print(f"   --- {g}")
    for nm, a, b, c, f in zip(NAMES, p, lo, hi, RULE):
        print(f"      {'' if f is None else 'n/a' if not np.isfinite(a) else 'HOLDS' if f(a, b, c) else 'fails':<6} {nm}: {a:+.3f} [{b:+.3f}, {c:+.3f}]")
if A.set == "explore":
    print("   (the predictions were read from these runs, so agreement here is not evidence)")
