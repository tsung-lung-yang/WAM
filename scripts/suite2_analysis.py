"""Registered analysis of the second suite (LIBERO-Goal). Rules: prereg/CONFIRMATION.md, 'Second suite' and its 12/22 addition.
CPU only. Refuses to run unless all five settings have 300 episodes AND version 2 of the monitor is frozen and committed
(prereg/monitor_v2.json); --no-v2 is for the case that no version 2 is put forward (needs prereg/no_monitor_v2.md).

Everything is fitted on this suite's own A0 fit split (100 episodes). Accelerated fit-split episodes serve the label-free
steps (check, alignment); their outcomes are read only for the labelled ceiling. All reported numbers: eval split (200).

    python scripts/suite2_analysis.py
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--no-v2", action="store_true")
ap.add_argument("--fake", action="store_true")
ap.add_argument("--boot", type=int, default=2000)
A = ap.parse_args()
sys.argv = [sys.argv[0]] + (["--fake"] if A.fake else [])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_main as RM  # noqa: E402
from wamaudit import metrics as M  # noqa: E402
from wamaudit.combine import GATE, Combined, lower_map  # noqa: E402
from wamaudit.monitors import motion_chunks, score_rows  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TAG = "goal_fake" if A.fake else "goal"
ACC = ["A1_1step", "A7_c21s24", "A5_res128", "A5_res48"]
REG3 = ["A1_1step", "A5_res128", "A5_res48"]  # the settings S2 and S3 were registered for; caching gets its own verdicts
SETS = ["A0"] + ACC
LABEL = {"A0": "A0", "A7_c21s24": "caching", "A5_res128": "128 px", "A1_1step": "1 step", "A5_res48": "48 px"}
SIG = ["M-V", "M-V2", "M-I", "M-P", "M-A", "M-R"]
CFG, rng = RM.CFG, np.random.default_rng(0)


def load(n):
    d = RM.RUNS / f"{TAG}_{n}"
    f = d / "rollouts.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    return [dict(r, file_setting=r["setting"], setting="A0" if n == "A0" else "S_" + n, _dir=str(d)) for r in rows if not r.get("first_chunk_only")]


man = {r["rollout_id"]: r["split"] for r in csv.DictReader(open(REPO / "prereg" / ("manifest.csv" if A.fake else "suite2_manifest.csv")))}
data = {n: load(n) for n in SETS}
print("episodes: " + ", ".join(f"{LABEL[n]} {len(data[n])}/{len(man)}" for n in SETS))
if any(len(data[n]) < len(man) for n in SETS):
    sys.exit("not all five settings are complete: this analysis runs once, at the end.")
if not A.fake:
    f = "prereg/no_monitor_v2.md" if A.no_v2 else "prereg/monitor_v2.json"
    log = subprocess.run(["git", "log", "-1", "--format=%h %cI", "--", f], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", f], cwd=REPO, capture_output=True, text=True).stdout.strip()
    if not log or dirty:
        sys.exit(f"{f} is not committed: freeze and commit it before looking at any monitor number of this suite.")
    print(f"{f}: committed {log}")

feats, rows = {}, []
for n in SETS:
    for r in data[n]:
        r["split"] = man[r["rollout_id"]]
        try:
            z = np.load(Path(r["_dir"]) / "arrays" / f"{r['rollout_id']}__{r['file_setting']}.npz")
        except Exception:
            z = None
        feats[(r["rollout_id"], r["setting"])] = z["features"] if z is not None and "features" in z.files else None
        r["chunk_imag"], r["chunk_real"] = motion_chunks(z, cam=CFG.get("motion_camera", 0)) if z is not None else ([], [])
    rows += data[n]
T, info = score_rows(rows, feats, how=CFG["readout"], n_pc=CFG.get("probe_pcs", 16), probe_window=CFG.get("probe_window", "T"),
                     motion_how=CFG.get("motion_readout", "first_T_mean"))
if A.fake:  # synthetic scores separate perfectly: add noise, and shift the probe at 48 px so that the check fires
    for s in SIG:
        sd = np.nanstd([r["scores"][s] for r in rows]) + 1e-9
        for r in rows:
            r["scores"][s] += rng.normal(0, 1.2 * sd) + (1.0 * sd if s == "M-P" and r["setting"] == "S_A5_res48" else 0)
D = {n: {r["rollout_id"]: r for r in data[n]} for n in SETS}
usable = [i for i in man if all(i in D[n] and all(np.isfinite(D[n][i]["scores"].get(s, np.nan)) for s in SIG) for n in SETS)]
F, E = [i for i in usable if man[i] == "fit"], [i for i in usable if man[i] == "eval"]
print(f"T = {T}; probe {info['probe']}; usable episodes: fit {len(F)}, eval {len(E)} (of {len(man)}; dropped {len(man) - len(usable)} with a missing score)")
x = lambda n, s, I: np.array([D[n][i]["scores"][s] for i in I], float)
ok = lambda n, I: np.array([bool(D[n][i]["success"]) for i in I])
allx = lambda n, I: {s: x(n, s, I) for s in SIG}
tau = {s: M.conformal_threshold(x("A0", s, F)[ok("A0", F)], 0.90) for s in SIG}


def cd(v, k, t):
    return (float(np.mean(v[k] <= t)) if k.any() else np.nan, float(np.mean(v[~k] > t)) if (~k).any() else np.nan)


def boot(fn):
    v = [fn(rng.integers(0, len(E), len(E))) for _ in range(A.boot)]
    v = np.array([q for q in v if np.isfinite(q)])
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


V = {}
K = {n: ok(n, E) for n in SETS}
print("\nSuccess on the eval split (descriptive on this suite)")
for n in SETS:
    a, b = K["A0"], K[n]
    lo, hi = boot(lambda k: 100 * (b[k].mean() - a[k].mean()))
    print(f"   {LABEL[n]:<8}{b.mean():.3f}" + ("" if n == "A0" else f"  gap {100 * (b.mean() - a.mean()):+.1f} [{lo:+.1f}, {hi:+.1f}]  lost {int((a & ~b).sum())} gained {int((~a & b).sum())}"))

print("\nH1 / H2 / H4 (eval split; flag from the fit-split episodes, no outcomes used)")
print(f"   {'':<8}{'signal':<6}{'cov A0':>8}{'here':>7}{'difference [95% CI]':>27}{'det A0':>8}{'here':>7}{'changed':>9}{'alarm A0 -> here':>19}{'flag':>6}")
cells, cover = [], {}
for n in ACC:
    for s in SIG:
        v0, v1 = x("A0", s, E), x(n, s, E)
        (c0, d0), (c1, d1) = cd(v0, K["A0"], tau[s]), cd(v1, K[n], tau[s])
        lo, hi = boot(lambda k: cd(v1[k], K[n][k], tau[s])[0] - cd(v0[k], K["A0"][k], tau[s])[0])
        ch = abs(c1 - c0) >= 0.10 or d0 - d1 >= 0.10
        r0, r1 = float(np.mean(x("A0", s, F) > tau[s])), float(np.mean(x(n, s, F) > tau[s]))
        fl = abs(r1 - r0) >= GATE
        cells.append((n, s, ch, fl))
        cover[(n, s)] = (c1 - c0, lo, hi)
        print(f"   {LABEL[n]:<8}{s:<6}{c0:>8.3f}{c1:>7.3f}   {c1 - c0:+.3f} [{lo:+.3f}, {hi:+.3f}]{d0:>9.3f}{d1:>7.3f}{'YES' if ch else '.':>9}{r0:>10.3f} -> {r1:.3f}{'FLAG' if fl else '.':>6}")
for n in ACC:
    for s in ("M-V", "M-V2"):
        V[f"H1 {s} {LABEL[n]} interval inside +-0.10"] = cover[(n, s)][1] >= -0.10 and cover[(n, s)][2] <= 0.10
V["H2a 128 px probe coverage lower"] = cover[("A5_res128", "M-P")][2] < 0
for s in ("M-P", "M-R"):
    V[f"H2b 48 px {s} lower by >= 0.15"] = cover[("A5_res48", s)][0] <= -0.15 and cover[("A5_res48", s)][2] < 0
r0, r1 = float(np.mean(x("A0", "M-A", E) > tau["M-A"])), float(np.mean(x("A1_1step", "M-A", E) > tau["M-A"]))
V["H2c 1 step disagreement alarm rate below half of A0's"] = r1 < 0.5 * r0
print(f"   H2c alarm rate of sample disagreement: A0 {r0:.3f}, 1 step {r1:.3f}")
hit, miss, false = (sum(c[2] and c[3] for c in cells), sum(c[2] and not c[3] for c in cells), sum(c[3] and not c[2] for c in cells))
print(f"   H4 over {len(cells)} cells: changed and flagged {hit} | changed, NOT flagged {miss} | flagged, not changed {false}")
V["H4 no changed cell left unflagged"] = miss == 0

print("\nRepair rule on flagged cells (descriptive): coverage/detection; ceiling = threshold re-fitted with labels of the fit-split episodes")
for n, s, ch, fl in cells:
    if fl:
        g = lower_map(x(n, s, F), x("A0", s, F)) if s == "M-P" else M.quantile_align(x(n, s, F), x("A0", s, F))
        v = x(n, s, E)
        c = [cd(x("A0", s, E), K["A0"], tau[s]), cd(v, K[n], tau[s]), cd(np.asarray(g(v), float), K[n], tau[s]),
             cd(v, K[n], M.conformal_threshold(x(n, s, F)[ok(n, F)], 0.90))]
        print(f"   {LABEL[n]:<8}{s:<6}" + " | ".join(f"{t} {p:.2f}/{q:.2f}" for t, (p, q) in zip(("A0", "before", "after", "ceiling"), c)))

C = Combined(allx("A0", F), ok("A0", F))
vers = ["v1"] + ([] if A.no_v2 else ["v2"])
S = {}
for m in vers:
    for n in SETS:
        S[(m, n)] = getattr(C, m)(allx(n, E), *((allx(n, F), allx("A0", F)) if n != "A0" else (None, None)))
print("\nCombined monitors against the value readout M-V2: AUROC  coverage/detection")
print(f"   {'':<8}{'M-V2':>19}" + "".join(f"{m:>19}" for m in vers) + "   probe flagged")
v2x = {n: x(n, "M-V2", E) for n in SETS}
for n in SETS:
    line = f"   {LABEL[n]:<8}{M.auroc(v2x[n], ~K[n]):>8.3f}  " + "{:.2f}/{:.2f}".format(*cd(v2x[n], K[n], tau["M-V2"]))
    for m in vers:
        s, t, fl = S[(m, n)]
        line += f"{M.auroc(s, ~K[n]):>8.3f}  " + "{:.2f}/{:.2f}".format(*cd(s, K[n], t))
    print(line + f"   {'yes' if S[('v1', n)][2] else 'no'}")
for m in vers:
    gain = lambda k, m=m: float(np.mean([M.auroc(S[(m, n)][0][k], ~K[n][k]) - M.auroc(v2x[n][k], ~K[n][k]) for n in SETS]))
    lo, hi = boot(gain)
    print(f"   {m} S1 mean AUROC gain over M-V2: {gain(np.arange(len(E))):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    V[f"{m} S1 AUROC above the value readout"] = lo > 0
    inside, more = {}, {}
    a, ta, _ = S[(m, "A0")]
    for n in ACC:
        b, tb, _ = S[(m, n)]
        df = lambda k: cd(b[k], K[n][k], tb)[0] - cd(a[k], K["A0"][k], ta)[0]
        lo, hi = boot(df)
        print(f"   {m} S2 {LABEL[n]:<7} coverage difference to A0 {df(np.arange(len(E))):+.3f} [{lo:+.3f}, {hi:+.3f}]")
        inside[n] = lo >= -0.10 and hi <= 0.10
        (cv, dv), (cm, dm) = cd(v2x[n], K[n], tau["M-V2"]), cd(b, K[n], tb)
        more[n] = dm >= dv and cm >= cv - 0.05
    V[f"{m} S2 threshold transfers in 1 step, 128 px and 48 px"] = all(inside[n] for n in REG3)
    V[f"{m} S3 detects at least as much as M-V2, coverage at most 0.05 lower, 1 step, 128 px and 48 px"] = all(more[n] for n in REG3)
    V[f"{m} caching: threshold transfers (S2 band)"] = inside["A7_c21s24"]
    V[f"{m} caching: detects at least as much as M-V2, coverage at most 0.05 lower"] = more["A7_c21s24"]

print("\nBaselines: AUROC per setting (single signals unrepaired)")
print(f"   {'':<6}" + "".join(f"{LABEL[n]:>9}" for n in SETS) + f"{'mean':>9}")
for s in SIG + vers:
    v = [M.auroc(S[(s, n)][0] if s in vers else x(n, s, E), ~K[n]) for n in SETS]
    print(f"   {s:<6}" + "".join(f"{q:>9.3f}" for q in v) + f"{np.mean(v):>9.3f}")
print("\nVERDICTS (rules in prereg/CONFIRMATION.md)")
for k, v in V.items():
    print(f"   {'HOLDS' if v else 'fails':<6} {k}")
