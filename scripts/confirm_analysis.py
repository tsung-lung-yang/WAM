"""Registered analysis of the confirmation runs (prereg/CONFIRMATION.md). CPU only. Run ONCE, after all seven settings
have 200 episodes; it refuses to run earlier (--force overrides and prints a warning that goes into the output).

Scores: same recipe as the exploration analysis; window T, probe and every threshold come from the fit split of the
exploration A0 (tag cam). Nothing is fitted on a confirmation episode.
Episode sets: 'alignment' = first 10 manifest rows of each task (outcomes never read there, except for the labelled
ceiling of H5); 'evaluation' = the other 100. H1-H4 use all 200 episodes; the label-free flag of H4, H5 and the combined
monitor (HM1-HM3, baseline table, ablations) use alignment for anything label-free and evaluation for every number.

    python scripts/confirm_analysis.py
    python scripts/confirm_analysis.py --no-overlap     # sensitivity: without episodes touched by the shift calibration
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
ap.add_argument("--no-overlap", action="store_true")
ap.add_argument("--fake", action="store_true")
ap.add_argument("--boot", type=int, default=2000)
A = ap.parse_args()
sys.argv = [sys.argv[0]] + (["--fake"] if A.fake else [])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_main as RM  # noqa: E402
from wamaudit import metrics as M  # noqa: E402
from wamaudit.failures import classify_failure, extract_features  # noqa: E402,F401
from wamaudit.monitors import motion_chunks, score_rows  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CT = "conf_fake" if A.fake else "conf"
SETS = ["A0", "A5_res128", "A1_1step", "A5_res48", "A0n", "A2_5bit", "A7_c21s24"]
ACC = ["A5_res128", "A1_1step", "A5_res48", "A2_5bit", "A7_c21s24"]
LABEL = {"A0": "A0", "A5_res128": "128 px", "A1_1step": "1 step", "A5_res48": "48 px", "A0n": "A0 other noise",
         "A2_5bit": "5 bit", "A7_c21s24": "caching"}
SIG = ["M-V", "M-V2", "M-I", "M-P", "M-A", "M-R"]
GATE, QS = 0.07, np.arange(5, 55, 5)
rng = np.random.default_rng(0)
CFG = RM.CFG


def conf_rows(name):
    d = RM.RUNS / f"{CT}_{name}"
    f = d / "rollouts.jsonl"
    out = []
    for l in (f.read_text().splitlines() if f.exists() else []):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("first_chunk_only"):
            continue
        r = dict(r, file_setting=r["setting"], setting="C_" + name, split="conf", _dir=str(d))
        out.append(r)
    return out


def with_arrays(rows, feats, loader):
    for r in rows:
        z = loader(r)
        feats[(r["rollout_id"], r["setting"])] = z["features"] if z is not None and "features" in z.files else None
        r["chunk_imag"], r["chunk_real"] = motion_chunks(z, cam=CFG.get("motion_camera", 0)) if z is not None else ([], [])


def npz(r):
    try:
        return np.load(Path(r["_dir"]) / "arrays" / f"{r['rollout_id']}__{r['file_setting']}.npz")
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------- load and score
manifest = list(csv.DictReader(open(REPO / "prereg" / ("manifest.csv" if A.fake else "confirm_manifest.csv"))))
if A.fake:
    manifest = manifest[:200]
seen, align = {}, set()
for m in manifest:
    seen[m["task_id"]] = seen.get(m["task_id"], 0) + 1
    if seen[m["task_id"]] <= (len(manifest) // len({x["task_id"] for x in manifest})) // 2:
        align.add(m["rollout_id"])
all_ids = [m["rollout_id"] for m in manifest]
if A.no_overlap:
    drop = set((REPO / "prereg" / "confirm_calibration_overlap.txt").read_text().split())
    all_ids = [i for i in all_ids if i not in drop]
    print(f"SENSITIVITY RUN without {len(drop)} episodes touched by the shift calibration")

cam = [dict(r, setting="A0", file_setting=r["setting"]) for r in RM.load("A0")]
feats = {}
with_arrays(cam, feats, lambda r: RM.arrays("A0", r))
conf = {n: conf_rows(n) for n in SETS}
counts = {n: len(conf[n]) for n in SETS}
short = [n for n in SETS if counts[n] < len(manifest)]
print(f"confirmation episodes per setting: " + ", ".join(f"{LABEL[n]} {counts[n]}" for n in SETS))
if short and not A.force:
    sys.exit(f"not all settings are complete ({', '.join(LABEL[n] for n in short)}): the registered analysis runs once, at the end.")
INTERIM = bool(short)
if short:
    print("WARNING: --force used on incomplete runs. This is an interim look and must be reported as one.")
    SETS = [n for n in SETS if counts[n] >= len(manifest)]
    ACC = [n for n in ACC if n in SETS]
    print(f"interim look: only complete settings are analysed ({', '.join(LABEL[n] for n in SETS)}); every number below is partial")
    if "A0" not in SETS:
        sys.exit("A0 is not complete: nothing to compare against")
rows = list(cam)
for n in SETS:
    with_arrays(conf[n], feats, npz)
    rows += conf[n]
T, info = score_rows(rows, feats, how=CFG["readout"], n_pc=CFG.get("probe_pcs", 16),
                     probe_window=CFG.get("probe_window", "T"), motion_how=CFG.get("motion_readout", "first_T_mean"))
fit0 = [r for r in cam if r["split"] == "fit"]
tau = {s: M.conformal_threshold([r["scores"][s] for r in fit0 if r["success"] and np.isfinite(r["scores"][s])], 0.90) for s in SIG}
D = {n: {r["rollout_id"]: r for r in conf[n]} for n in SETS}
ids = [i for i in all_ids if all(i in D[n] for n in SETS if counts[n])]
AL, EV = [i for i in ids if i in align], [i for i in ids if i not in align]
print(f"T = {T}; probe {info['probe']}; episodes used {len(ids)} (alignment {len(AL)}, evaluation {len(EV)})\n")
sc = lambda n, s, I: np.array([D[n][i]["scores"].get(s, np.nan) for i in I], float)
ok = lambda n, I: np.array([bool(D[n][i]["success"]) for i in I])


def cov_det(x, good, t):
    return (float(np.mean(x[good] <= t)) if good.any() else np.nan, float(np.mean(x[~good] > t)) if (~good).any() else np.nan)


def boot(fn, n_items):
    v = []
    for _ in range(A.boot):
        k = rng.integers(0, n_items, n_items)
        try:
            v.append(fn(k))
        except Exception:
            pass
    v = np.array([x for x in v if np.isfinite(x)])
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def lower_map(rt, rs):
    qt, qs = np.percentile(rt, QS), np.percentile(rs, QS)
    if np.ptp(qt) < 1e-12:
        return lambda x: np.asarray(x, float) + (np.median(rs) - np.median(rt))
    a = float(np.clip(np.polyfit(qt, qs, 1)[0], 0.5, 2.0))
    b = float(np.mean(qs - a * qt))
    return lambda x: a * np.asarray(x, float) + b


verdict = {}
# ------------------------------------------------------------------------------------------------ 0. read this first
print("0. A0 on the confirmation episodes under the thresholds frozen from exploration (nominal coverage 0.90)")
print("   If the built-in signals sit near 0.90 and the probe does not, the changed reset procedure moved the probe's scale.")
for s in SIG:
    c, d = cov_det(sc("A0", s, ids), ok("A0", ids), tau[s])
    print(f"   {s:<5} coverage {c:.3f}  detection {d:.3f}  AUROC {M.auroc(sc('A0', s, ids), ~ok('A0', ids)):.3f}")

# ------------------------------------------------------------------------------------------------------------ H3
print("\nH3 success")
s0 = ok("A0", ids).mean()
noise = abs(ok("A0n", ids).mean() - s0) * 100 if "A0n" in SETS else np.nan
allow = max(5.0, 2 * noise) if np.isfinite(noise) else 5.0
if "A0n" in SETS:
    print(f"   A0 {s0:.3f}; A0 with other sampling noise {ok('A0n', ids).mean():.3f} (|difference| {noise:.1f} points); allowed gap {allow:.1f} points")
else:
    print(f"   A0 {s0:.3f}; A0 with other sampling noise not available yet: allowed gap taken as {allow:.1f} points (provisional)")
for n in ACC:
    a, b = ok("A0", ids), ok(n, ids)
    gap = (b.mean() - a.mean()) * 100
    lo, hi = boot(lambda k: (b[k].mean() - a[k].mean()) * 100, len(ids))
    print(f"   {LABEL[n]:<8} success {b.mean():.3f}  gap {gap:+.1f} [{lo:+.1f}, {hi:+.1f}]  lost {int((a & ~b).sum())} gained {int((~a & b).sum())}")
    if n in ("A5_res128", "A1_1step"):
        verdict[f"H3 {LABEL[n]} success unchanged"] = abs(gap) <= allow
    if n == "A5_res48":
        verdict["H3 48 px success lower by >= 5"] = gap <= -5

# ------------------------------------------------------------------------------------------------- H1, H2, H4
print("\nH1 / H2 / H4  coverage and detection under the frozen thresholds, all episodes; flag = alarm-rate change on the alignment episodes")
print(f"   {'setting':<15}{'signal':<6}{'cov A0':>8}{'here':>7}{'difference [95% CI]':>26}{'det A0':>8}{'here':>7}{'changed':>9}{'alarm A0 -> here':>19}{'flag':>6}")
cells, cover = [], {}
for n in ACC + (["A0n"] if "A0n" in SETS else []):
    for s in SIG:
        x0, x1, g0, g1 = sc("A0", s, ids), sc(n, s, ids), ok("A0", ids), ok(n, ids)
        (c0, d0), (c1, d1) = cov_det(x0, g0, tau[s]), cov_det(x1, g1, tau[s])
        lo, hi = boot(lambda k: cov_det(x1[k], g1[k], tau[s])[0] - cov_det(x0[k], g0[k], tau[s])[0], len(ids))
        changed = abs(c1 - c0) >= 0.10 or (d0 - d1) >= 0.10
        a0r, a1r = float(np.mean(sc("A0", s, AL) > tau[s])), float(np.mean(sc(n, s, AL) > tau[s]))
        flag = abs(a1r - a0r) >= GATE
        cells.append((n, s, changed, flag))
        cover[(n, s)] = (c1 - c0, lo, hi, a0r, a1r)
        print(f"   {LABEL[n]:<15}{s:<6}{c0:>8.3f}{c1:>7.3f}   {c1 - c0:+.3f} [{lo:+.3f}, {hi:+.3f}]{d0:>8.3f}{d1:>7.3f}{'YES' if changed else '.':>9}"
              f"{a0r:>10.3f} -> {a1r:.3f}{'FLAG' if flag else '.':>6}")
for n in ACC:
    for s in ("M-V", "M-V2"):
        d, lo, hi, _, _ = cover[(n, s)]
        verdict[f"H1 {s} {LABEL[n]} within +-0.10"] = lo >= -0.10 and hi <= 0.10
if ("A5_res128", "M-P") in cover:
    d, lo, hi, _, _ = cover[("A5_res128", "M-P")]
    verdict["H2a 128 px probe coverage lower"] = hi < 0
for s in ("M-P", "M-R"):
    if ("A5_res48", s) in cover:
        d, lo, hi, _, _ = cover[("A5_res48", s)]
        verdict[f"H2b 48 px {s} lower by >= 0.15"] = d <= -0.15 and hi < 0
if "A1_1step" in SETS:
    al0, al1 = float(np.mean(sc("A0", "M-A", ids) > tau["M-A"])), float(np.mean(sc("A1_1step", "M-A", ids) > tau["M-A"]))
    verdict["H2c 1 step disagreement alarm rate below half of A0's"] = al1 < 0.5 * al0
    print(f"   H2c: alarm rate of sample disagreement, all episodes: A0 {al0:.3f}, 1 step {al1:.3f}")
main = [c for c in cells if c[0] != "A0n"]
hit = sum(c[2] and c[3] for c in main); miss = sum(c[2] and not c[3] for c in main); false = sum(c[3] and not c[2] for c in main)
print(f"\n   H4 over {len(main)} cells: changed and flagged {hit} | changed, NOT flagged {miss} | flagged, not changed {false} | neither {len(main) - hit - miss - false}")
ctl = [c for c in cells if c[0] == "A0n"]
print(f"      control (A0 other noise, {len(ctl)} cells): changed {sum(c[2] for c in ctl)}, flagged {sum(c[3] for c in ctl)}")
verdict["H4 no changed cell left unflagged"] = miss == 0

# ------------------------------------------------------------------------------------------------------------ H5
print("\nH5 repair rule on flagged cells (alignment episodes -> evaluation episodes). ceiling = threshold re-fitted with the alignment labels")
h5 = []
for n, s, changed, flag in main:
    if not flag:
        continue
    rt, rs = sc(n, s, AL), sc("A0", s, AL)
    g = lower_map(rt, rs) if s == "M-P" else M.quantile_align(rt, rs)
    x0, x1, g0, g1 = sc("A0", s, EV), sc(n, s, EV), ok("A0", EV), ok(n, EV)
    (c0, d0), (cb, db), (ca, da) = cov_det(x0, g0, tau[s]), cov_det(x1, g1, tau[s]), cov_det(np.asarray(g(x1), float), g1, tau[s])
    lab = rt[ok(n, AL)]
    cc, dc = cov_det(x1, g1, M.conformal_threshold(lab, 0.90)) if len(lab) >= 9 else (np.nan, np.nan)
    better = abs(ca - c0) < abs(cb - c0)
    h5.append(better)
    print(f"   {LABEL[n]:<8}{s:<6} A0 {c0:.2f}/{d0:.2f} | before {cb:.2f}/{db:.2f} | after {ca:.2f}/{da:.2f} | ceiling {cc:.2f}/{dc:.2f} | closer to A0: {'yes' if better else 'NO'}")
if h5:
    verdict["H5 every flagged cell closer to A0 after repair"] = all(h5)
else:
    print("   no cell was flagged: H5 has nothing to test")

# ------------------------------------------------------------------------------------- combined monitor, version 1
spec_f = REPO / "prereg" / "monitor_v1.json"
spec = json.loads(spec_f.read_text()) if spec_f.exists() else None
if spec and spec.get("chosen"):
    comp, rep, mu, sd, tm, tc = spec["components"], set(spec["repaired_components"]), spec["mean"], spec["sd"], spec["threshold"], spec["component_thresholds"]
    drift = max(abs(tc[s] - tau[s]) for s in comp)
    print(f"\nCombined monitor v1 = {spec['chosen']} {comp}, frozen {spec['frozen_at']}; evaluation episodes only."
          f"\n   (frozen component thresholds vs recomputed: max difference {drift:.2e})")

    def component(n, s, I, repair=True):
        x = sc(n, s, I)
        if repair and s in rep and n != "A0":
            rt, rs = sc(n, s, AL), sc("A0", s, AL)
            if abs(float(np.mean(rt > tc[s])) - float(np.mean(rs > tc[s]))) >= spec["gate"]:
                x = np.asarray((lower_map(rt, rs) if s == "M-P" else M.quantile_align(rt, rs))(x), float)
        return x

    def mon(n, I, parts=None, repair=True):
        parts = parts or comp
        return np.mean([(component(n, s, I, repair) - mu.get(s, 0.0)) / sd.get(s, 1.0) for s in parts], 0)

    # A0 fit-split statistics for signals outside the frozen file (ablation that adds M-A)
    for s in SIG:
        if s not in mu:
            v = np.array([r["scores"][s] for r in fit0], float)
            mu[s], sd[s] = float(np.nanmean(v)), float(np.nanstd(v) + 1e-9)
    X = {n: mon(n, EV) for n in SETS}
    Y = {n: ~ok(n, EV) for n in SETS}
    V2 = {n: sc(n, "M-V2", EV) for n in SETS}
    print(f"   {'setting':<15}{'AUROC V2':>9}{'monitor':>9}{'diff':>8} |{'V2 cov/det':>12}{'monitor cov/det':>17}")
    for n in SETS:
        (cv, dv), (cm, dm) = cov_det(V2[n], ~Y[n], tau["M-V2"]), cov_det(X[n], ~Y[n], tm)
        print(f"   {LABEL[n]:<15}{M.auroc(V2[n], Y[n]):>9.3f}{M.auroc(X[n], Y[n]):>9.3f}{M.auroc(X[n], Y[n]) - M.auroc(V2[n], Y[n]):>+8.3f} |"
              f"   {cv:.2f}/{dv:.2f}        {cm:.2f}/{dm:.2f}")
    gain = lambda k: float(np.mean([M.auroc(X[n][k], Y[n][k]) - M.auroc(V2[n][k], Y[n][k]) for n in SETS]))
    g0 = gain(np.arange(len(EV)))
    lo, hi = boot(gain, len(EV))
    print(f"   HM1 mean AUROC gain over V2 across {len(SETS)} settings: {g0:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    verdict["HM1 monitor AUROC above the value readout"] = lo > 0
    for n in [x for x in ("A5_res128", "A1_1step", "A7_c21s24") if x in SETS]:
        x0, x1, a, b = X["A0"], X[n], ~Y["A0"], ~Y[n]
        d = cov_det(x1, b, tm)[0] - cov_det(x0, a, tm)[0]
        lo, hi = boot(lambda k: cov_det(x1[k], b[k], tm)[0] - cov_det(x0[k], a[k], tm)[0], len(EV))
        print(f"   HM2 {LABEL[n]:<8} coverage difference to A0 {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        verdict[f"HM2 monitor threshold transfers, {LABEL[n]}"] = lo >= -0.10 and hi <= 0.10
    more, cov_ok = 0, True
    for n in ACC + (["A0n"] if "A0n" in SETS else []):
        (cv, dv), (cm, dm) = cov_det(V2[n], ~Y[n], tau["M-V2"]), cov_det(X[n], ~Y[n], tm)
        more += dm >= dv
        cov_ok &= cm >= cv - 0.05
    print(f"   HM3 detection at least that of V2 in {more} of {len(ACC) + ("A0n" in SETS)} settings other than A0; coverage never more than 0.05 below V2's: {'yes' if cov_ok else 'NO'}")
    verdict["HM3 more failures caught at the inherited thresholds"] = more >= 5 and cov_ok

    print("\nBaselines on the evaluation episodes: AUROC per setting (single signals unrepaired, as deployed)")
    print(f"   {'':<10}" + "".join(f"{LABEL[n]:>16}" for n in SETS) + f"{'mean':>8}")
    for s in SIG + ["monitor"]:
        v = [M.auroc(X[n] if s == "monitor" else sc(n, s, EV), Y[n]) for n in SETS]
        print(f"   {s:<10}" + "".join(f"{x:>16.3f}" for x in v) + f"{np.mean(v):>8.3f}")

    print("\nAblations (descriptive; list fixed before any confirmation episode was analysed): mean AUROC, and mean detection / coverage at a threshold")
    print("   re-derived for each variant from the exploration A0 fit split")
    cam_fit_ok = [r for r in fit0 if r["success"]]
    variants = [("monitor v1", comp, True), ("without probe", [s for s in comp if s != "M-P"], True), ("probe not repaired", comp, False),
                ("plus disagreement", comp + ["M-A"], True), ("plus real change", comp + ["M-R"], True)] + [(f"{s} alone", [s], False) for s in comp]
    for name, parts, repair in variants:
        t = M.conformal_threshold(np.mean([(np.array([r["scores"][s] for r in cam_fit_ok], float) - mu[s]) / sd[s] for s in parts], 0), 0.90)
        au, cv, dt = [], [], []
        for n in SETS:
            x = mon(n, EV, parts, repair)
            c, d = cov_det(x, ~Y[n], t)
            au.append(M.auroc(x, Y[n])); cv.append(c); dt.append(d)
        print(f"   {name:<20} AUROC {np.mean(au):.3f}   coverage {np.mean(cv):.3f}   detection {np.mean(dt):.3f}")
else:
    print("\nNo combined monitor was put forward (prereg/monitor_v1.json): HM1-HM3 are void.")

print("\nINTERIM LOOK: partial numbers only, NOT the registered verdicts" if INTERIM else "\nVERDICTS (rules in prereg/CONFIRMATION.md)")
for k, v in verdict.items():
    print(f"   {'HOLDS' if v else 'fails':<6} {k}")
