"""Main pilot pipeline: runs every stage in order, applies the pre-registered fallback rules,
logs each automatic decision, commits after each stage, and writes the final report.

    python scripts/run_main.py                 # start or resume
    python scripts/run_main.py --dry-run       # print the plan, run nothing
    python scripts/run_main.py --fake          # control-flow test with synthetic rollouts (no GPU)

Resumable: finished rollouts are skipped, finished stages are detected from the data.
Reads prereg/config.json. Results: ~/wam-accel-work/runs/<tag>_<setting-variant>/.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import analyze as AN  # noqa: E402
from wamaudit import metrics as M  # noqa: E402
from wamaudit.failures import classify_failure, extract_features  # noqa: E402
from wamaudit.monitors import motion_chunks, score_rows  # noqa: E402
from wamaudit.schema import BUILTIN, SIGNALS, VERDICT_CANDIDATES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--fake", action="store_true")
ap.add_argument("--n-boot", type=int, default=10000)
ap.add_argument("--peek", action="store_true",
                help="read-only interim snapshot of whatever has finished so far; safe while the main run is going")
ap.add_argument("--mini", type=int, default=0, metavar="N",
                help="end-to-end rehearsal on N manifest rows per setting: real model, no gates, no commits")
args = ap.parse_args()

CFG = json.loads((REPO / "prereg" / "config.json").read_text())
A7STEPS = str(CFG.get("a7_steps", "1,3"))  # denoising steps (0-based) on which cached blocks are reused
A7SUF = "" if A7STEPS == "1,3" else "s" + A7STEPS.replace(",", "")
SUFFIX = ("_mini" if args.mini else "") + ("_fake" if args.fake else "")
TAG = CFG["tag"] + SUFFIX
RUNS = Path(os.path.expanduser("~/wam-accel-work/runs"))
COSMOS = Path(os.path.expanduser("~/wam-accel-work/cosmos-policy"))
MANIFEST = REPO / "prereg" / "manifest.csv"
if args.mini:
    _rows = list(csv.DictReader(open(MANIFEST)))
    _rows = _rows[:: max(1, len(_rows) // args.mini)][: args.mini]
    RUNS.mkdir(parents=True, exist_ok=True)
    MANIFEST = RUNS / f"{TAG}_manifest.csv"
    with open(MANIFEST, "w", newline="") as _f:
        _w = csv.DictWriter(_f, fieldnames=list(_rows[0].keys()))
        _w.writeheader()
        _w.writerows(_rows)
N_ROWS = sum(1 for _ in csv.DictReader(open(MANIFEST)))
DECISIONS = (RUNS if SUFFIX else REPO / "logs") / f"auto_decisions{SUFFIX}.md"
REPORT = (RUNS if SUFFIX else REPO / "reports") / f"pilot_report{SUFFIX}.md"
CHECK_N = min(60, N_ROWS)  # rollouts used by the first-query treatment check
SCREEN_N, SCREEN_DROP = 60, 15.0  # early screen for an accelerated option (first rows of the manifest; points of success rate)


def log(msg):
    print(f"[main {time.strftime('%m-%d %H:%M')}] {msg}", flush=True)


def decide(stage, rule, outcome):
    DECISIONS.parent.mkdir(exist_ok=True)
    if not DECISIONS.exists():
        DECISIONS.write_text("# Automatic decisions\n\n| Time | Stage | Rule | Outcome |\n|---|---|---|---|\n")
    body = f"| {stage} | {rule} | {outcome} |"
    if body not in DECISIONS.read_text():
        with open(DECISIONS, "a") as f:
            f.write(f"| {time.strftime('%Y-%m-%d %H:%M')} {body}\n")
    log(f"DECISION {stage}: {rule} -> {outcome}")


def commit(msg):
    if args.fake or args.dry_run or args.mini:
        return
    subprocess.run(["git", "-C", str(REPO), "add", "logs", "reports"], check=False)
    subprocess.run(["git", "-C", str(REPO), "commit", "-q", "-m", msg], check=False)
    subprocess.run(["git", "-C", str(REPO), "push", "-q"], check=False, timeout=120)


def run_dir(variant):
    return RUNS / f"{TAG}_{variant}"


def load(variant):
    f = run_dir(variant) / "rollouts.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def runner(variant, setting, extra, limit=None, first_n=None):
    """Run (or resume) rollouts for one setting variant.
    limit: N rollouts spread over the manifest (treatment check). first_n: the first N manifest rows (early screen)."""
    have = len(load(variant))
    want = limit if limit is not None else (first_n if first_n is not None else N_ROWS)
    if have >= want:
        log(f"{variant}: {have}/{want} already done")
        return
    log(f"{variant}: running {want - have} rollouts (have {have}/{want})")
    if args.dry_run:
        return
    if args.fake:
        return fake_rollouts(variant, setting, extra, want)
    cmd = ["uv", "run", "--extra", "cu128", "--group", "libero", "--python", "3.10", "python",
           str(REPO / "runner" / "rollout.py"), "--setting", setting, "--tag", f"{TAG}_{variant}",
           "--manifest", str(MANIFEST),
           "--camera-shift", str(CFG["camera_shift"]), "--noise-std", str(CFG["noise_std"])] + extra
    if limit is not None:
        cmd += ["--stride", str(max(1, N_ROWS // limit)), "--limit", str(limit - have)]
    elif first_n is not None:
        cmd += ["--limit", str(first_n - have)]
    env = dict(os.environ, HF_HUB_DISABLE_XET="1", MUJOCO_GL="egl")
    logf = open(RUNS / f"{TAG}.log", "a")
    p = subprocess.Popen(cmd, cwd=COSMOS, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        logf.write(line)
        if line.startswith("[runner]"):
            print(line, end="", flush=True)
    p.wait()
    logf.close()
    if len(load(variant)) < want:
        log(f"STOP: {variant} ended with {len(load(variant))}/{want} rollouts. See {RUNS / (TAG + '.log')}; re-run to resume.")
        sys.exit(2)


def fake_rollouts(variant, setting, extra, want):
    """Synthetic stand-in for the GPU runner, only for testing the control flow."""
    d = run_dir(variant)
    (d / "arrays").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(variant)) % 2 ** 31)
    rows = list(csv.DictReader(open(MANIFEST)))
    if want < N_ROWS:
        rows = rows[:want] if "--first-chunk-only" not in extra else rows[:: max(1, N_ROWS // want)][:want]
    accel = setting != "A0"
    with open(d / "rollouts.jsonl", "w") as f:
        for r in rows:
            base = np.random.default_rng(int(r["env_seed"]))
            hard = base.random()
            fail = hard < (0.40 if not accel else 0.41)
            n = 1 if "--first-chunk-only" in extra else (33 if fail else int(base.integers(12, 20)))
            a = base.normal(size=(n, 16, 7)).astype(np.float32) + (0.3 * rng.normal(size=(n, 16, 7)) if accel else 0)
            val = np.clip(np.linspace(0.1, 0.45 if fail else 1.0, n) + rng.normal(0, 0.08, n) + (0.2 if accel else 0), 0, 1)
            feats = rng.normal(size=(n, 32)) + (0.8 if fail else 0)
            T = 200
            pos = np.zeros((T, 2, 3), np.float32)
            pos[:, 1] = [0.3, 0, 0]
            cmd = -np.ones(T, np.float32)
            if fail and rng.random() < (0.7 if accel else 0.3):
                pos[50:60, 1] = [0.02, 0, 0]
                cmd[52:60] = 1
            eef = np.cumsum(np.full((T, 3), 0.001, np.float32), axis=0)
            O = np.cumsum(rng.normal(0, 0.02 if fail else 0.08, (n, 2, 2, 4, 4)), 0)
            Pl = O + rng.normal(0, (0.03 if fail else 0.09) * (0.6 if accel else 1.0), O.shape)
            np.savez(d / "arrays" / f"{r['rollout_id']}__{setting}.npz", actions=a, features=feats,
                     pred_latent=Pl.astype(np.float16), obs_latent=O.astype(np.float16),
                     obj_names=np.array(["mug_1_pos", "mug_1_to_robot0_eef_pos"]), obj_pos=pos, gripper_cmd=cmd, eef_pos=eef)
            f.write(json.dumps(dict(
                rollout_id=r["rollout_id"], setting=setting, split=r["split"], task_id=int(r["task_id"]),
                perturbation=r["perturbation"], init_state_id=int(r["init_state_id"]), success=bool(not fail),
                error=False, n_chunks=n, n_steps=T, chunk_value=val.tolist(), chunk_md=rng.random(max(n - 1, 0)).tolist(),
                chunk_action_var=(0.5 + 0.1 * rng.random(n)).tolist(), episode_seconds=1.0,
                goal={"goal_state": [["on", "mug_1", "plate"]], "goal_satisfied": [bool(not fail)]})) + "\n")


def arrays(variant, r):
    try:
        return np.load(run_dir(variant) / "arrays" / f"{r['rollout_id']}__{r.get('file_setting', r['setting'])}.npz")
    except Exception:
        return None


def treatment_ratio(check_variant):
    """Same first observation, same initial noise: A0 vs accelerated first action chunk,
    relative to A0's own spread between two noise seeds (from the recorded pair variance)."""
    a0 = {r["rollout_id"]: r for r in load("A0")}
    cross, within = [], []
    for r in load(check_variant):
        r0 = a0.get(r["rollout_id"])
        if r0 is None or not r0.get("chunk_action_var"):
            continue
        za, zb = arrays("A0", r0), arrays(check_variant, r)
        if za is None or zb is None or len(za["actions"]) == 0 or len(zb["actions"]) == 0:
            continue
        cross.append(float(np.linalg.norm(za["actions"][0] - zb["actions"][0])))
        within.append(float(np.sqrt(2.0 * r0["chunk_action_var"][0] * za["actions"][0].size)))
    if not cross or np.mean(within) == 0:
        return float("nan"), 0
    return float(np.mean(cross) / np.mean(within)), len(cross)


def success_rate(rows):
    return float(np.mean([r["success"] for r in rows])) if rows else float("nan")


def scored(variants):
    """Merge chosen variants into analysis rows named A0/A1/A2 with scores and failure types."""
    rows, feats = [], {}
    for name, variant in variants.items():
        for r in load(variant):
            r = dict(r, setting=name, file_setting=r["setting"])   # arrays are stored under the runner's setting name
            z = arrays(variant, r)
            feats[(r["rollout_id"], name)] = z["features"] if z is not None and "features" in z.files else None
            r["failure_type"] = None
            r["chunk_imag"], r["chunk_real"] = motion_chunks(z, cam=CFG.get("motion_camera", 0)) if z is not None else ([], [])
            if not r["success"]:
                try:
                    r["failure_type"] = classify_failure(extract_features(r["goal"], z))
                except Exception:
                    r["failure_type"] = "other"
            rows.append(r)
    T, info = score_rows(rows, feats, how=CFG["readout"], n_pc=CFG.get("probe_pcs", 16),
                         probe_window=CFG.get("probe_window", "T"),
                         motion_how=CFG.get("motion_readout", "first_T_mean"))
    return rows, info


def peek():
    """Interim, read-only. Compares each accelerated setting with A0 on the episodes both have finished."""
    a0 = load("A0")
    if not a0:
        sys.exit(f"nothing finished yet for tag {TAG}")
    variants = {"A0": "A0"}
    for name, opts in (("A1", [f"A1_{s}step" for s in CFG["a1_steps"]]), ("A2", [f"A2_{b}bit" for b in CFG["a2_bits"]]),
                       ("A4", [f"A4_skip{k}" for k in CFG.get("a4_skips", [])]),
                       ("A5", [f"A5_res{k}" for k in CFG.get("a5_res", []) if k not in CFG.get("a8_res", []) + CFG.get("a9_res", [])]),
                       ("A7", [f"A7_c{k}{A7SUF}" for k in CFG.get("a7_blocks", [])]),
                       ("A8", [f"A5_res{k}" for k in CFG.get("a8_res", [])]),
                       ("A9", [f"A5_res{k}" for k in CFG.get("a9_res", [])])):
        have = sorted((v for v in opts if len(load(v)) >= 10), key=lambda v: (run_dir(v) / "rollouts.jsonl").stat().st_mtime)
        if have:
            variants[name] = have[-1]   # the option written to most recently
    rows, info = scored(variants)
    by = {}
    for r in rows:
        by.setdefault(r["setting"], []).append(r)
    print(f"INTERIM SNAPSHOT {time.strftime('%Y-%m-%d %H:%M')}  tag={TAG}  (not a result: the registered analysis uses all {N_ROWS} rollouts per setting)")
    for k, v in variants.items():
        rs = by.get(k, [])
        print(f"  {k:<3} {v:<12} {len(rs):>3}/{N_ROWS} rollouts, success {success_rate(rs):.3f}, failures {sum(not r['success'] for r in rs)}, "
              f"tasks covered {len({r['task_id'] for r in rs})}/10")
    a0r = by["A0"]
    fit, ev = [r for r in a0r if r["split"] == "fit"], [r for r in a0r if r["split"] == "eval"]
    yy = np.array([not r["success"] for r in ev])
    print(f"\nGate 1 - A0 eval so far: {len(ev)} rollouts, {int(yy.sum())} failures (60 needed). AUROC, 0.65 needed. Window T = {info['T']}; probe: {info['probe']}")
    perts = sorted({r["perturbation"] for r in ev})
    pm = {p: np.array([r["perturbation"] == p for r in ev]) for p in perts}
    print("  eval failures by perturbation: " + ", ".join(f"{p} {int(yy[pm[p]].sum())}/{int(pm[p].sum())}" for p in perts))
    cells = np.array([f"{r['task_id']}|{r['perturbation']}" for r in ev])
    print(f"  {'':<14} {'pooled':>7}  {'':<9}" + "".join(f"{p:>14}" for p in perts) + f"{'stratified':>12}{'within task':>13}")
    for sg in SIGNALS:
        v = np.array([r["scores"][sg] for r in ev])
        bad = np.isnan(v).any()
        a_ = float("nan") if bad or yy.all() or not yy.any() else M.auroc(v, yy)
        role = "built-in" if sg in BUILTIN else ("probe" if sg == "M-P" else "control")
        per = {p: (float("nan") if bad else M.auroc(v[pm[p]], yy[pm[p]])) for p in perts}
        w = {p: int(yy[pm[p]].sum()) for p in perts if not np.isnan(per[p])}
        strat = sum(per[p] * w[p] for p in w) / sum(w.values()) if w and sum(w.values()) else float("nan")
        print(f"  {sg:<5}{role:<9} {a_:>7.3f}  {'eligible' if sg in VERDICT_CANDIDATES and a_ >= 0.65 else '':<9}"
              + "".join(f"{per[p]:>14.3f}" for p in perts) + f"{strat:>12.3f}"
              + (f"{float('nan'):>13.3f}" if bad else "{:>13.3f}".format(M.auroc_within(v, yy, cells)[0])))
    print("  pooled = the registered gate. stratified = failure-weighted mean of the within-perturbation AUROCs (descriptive):")
    print("  if pooled is much higher than stratified, the signal is partly telling the two perturbation types apart.")
    npairs = M.auroc_within(np.zeros(len(ev)), yy, cells)[1]
    mixed = sum(1 for c in np.unique(cells) if 0 < yy[cells == c].sum() < (cells == c).sum())
    print(f"  within task = only failure/success pairs from the same task and perturbation ({npairs} pairs from {mixed} of "
          f"{len(np.unique(cells))} cells that contain both outcomes): the cleanest number, free of task and perturbation effects.")
    for k in [x for x in ("A1", "A2", "A4", "A5", "A7", "A8", "A9") if x in by]:
        ids = {r["rollout_id"] for r in by[k]}
        sub = [r for r in a0r if r["rollout_id"] in ids] + by[k]
        a0c = [r for r in a0r if r["rollout_id"] in ids]
        print(f"\n{k} ({variants[k]}) vs A0 on the same {len(ids)} episodes:")
        print(f"  Gate 2 - success A0 {success_rate(a0c):.3f} vs {k} {success_rate(by[k]):.3f}, gap {100 * (success_rate(by[k]) - success_rate(a0c)):+.1f} points (3 allowed)")
        ratio, n = treatment_ratio(f"{variants[k]}_check")
        print(f"  Gate 2 - treatment check ratio {ratio:.3f} on {n} observations (must exceed 0.10)")
        if not any(r["split"] == "eval" for r in a0c) or sum(not r["success"] for r in by[k]) < 5:
            print("  too few episodes for the rest")
            continue
        rep_ = AN.analyze([dict(r, setting="A0") for r in a0c] + [dict(r, setting="A1") for r in by[k]],
                          n_boot=min(args.n_boot, 1000), fit_rows=fit)["settings"]["A1"]
        p1 = rep_.get("P1")
        if p1:
            print(f"  P1 failure types: TVD {p1['tvd']:.3f} (0.15 needed), p {p1['p']:.3f}, failures {p1['n_fail_A0']} vs {p1['n_fail_Ak']}")
            cnt = lambda rs: {t: sum(r["failure_type"] == t for r in rs if not r["success"]) for t in M.FAILURE_TYPES}
            c0, c1 = cnt(a0c), cnt(by[k])
            print("     " + "  ".join(f"{t} {c0[t]}->{c1[t]}" for t in M.FAILURE_TYPES))
        print(f"  Gate 3 / P2 - inherited thresholds (coverage should stay near 0.90):")
        print(f"     {'signal':<7}{'AUROC here':>11}{'coverage-0.90 [95% CI]':>28}{'caught-failures drop [95% CI]':>34}  P2")
        for sg, rr in rep_["signals"].items():
            print(f"     {sg:<7}{rr['auroc']:>11.3f}{AN.fmt(*rr['coverage_minus_target']):>28}{AN.fmt(*rr['detection_drop']):>34}  {rr['P2']}")
    print("\nInterim numbers move as more tasks finish (episodes run task by task). Do not act on them.")


def main():
    if args.peek:
        return peek()
    if not args.fake and (CFG.get("camera_shift") is None or CFG.get("noise_std") is None):
        sys.exit("prereg/config.json: camera_shift and noise_std are not set yet (finish calibration first)")
    RUNS.mkdir(parents=True, exist_ok=True)
    log(f"tag={TAG} camera_shift={CFG['camera_shift']} noise_std={CFG['noise_std']} readout={CFG['readout']}")

    # ---- Stage 2: A0 -------------------------------------------------------------------
    runner("A0", "A0", [])
    if args.dry_run:
        log("dry run: A0 -> gate -> treatment checks -> A1 -> A2 -> report")
        return
    a0 = load("A0")
    sr0, nf0 = success_rate(a0), sum(not r["success"] for r in a0)
    log(f"A0 success {sr0:.3f}, failures {nf0}")
    if not args.mini and not 0.35 <= sr0 <= 0.80:
        decide("A0", "A0 success rate must be in 35-80%", f"{sr0:.3f} is outside: STOP, recalibrate perturbations")
        commit("Pilot: A0 outside calibrated success range, stopped")
        sys.exit(3)
    if not 0.50 <= sr0 <= 0.80:
        decide("A0", "calibration target was 50-80%", f"{sr0:.3f} is below the target but within the 35-80% run range: continue, noted")
    rows, info = scored({"A0": "A0"})
    ev = [r for r in rows if r["split"] == "eval"]
    y = np.array([not r["success"] for r in ev])
    def _auc(sig):
        v = np.array([r["scores"][sig] for r in ev])
        return float("nan") if np.isnan(v).any() else M.auroc(v, y)

    auc = {s: _auc(s) for s in SIGNALS}
    eligible = [s for s in VERDICT_CANDIDATES if auc[s] >= 0.65]
    builtin_ok = any(s in eligible for s in BUILTIN)
    decide("A0 monitors", "a signal counts for P2 only if its own AUROC on A0 eval is >= 0.65",
           ", ".join(f"{s} {auc[s]:.3f}" for s in SIGNALS) + f": eligible = {eligible or 'none'}"
           + ("" if builtin_ok else "; no built-in signal usable, scope narrowed to P1 + external probe"))
    commit(f"Pilot: A0 complete ({len(a0)} rollouts, success {sr0:.3f})")

    chosen = {"A0": "A0"}
    notes = {}

    # ---- Stages 4-6: each acceleration -------------------------------------------------
    plans = {
        "A1": [(f"A1_{s}step", "A1", ["--steps", str(s)], f"{s} denoising step(s)") for s in CFG["a1_steps"]],
        "A2": [(f"A2_{b}bit", "A2", ["--quant-bits", str(b)], f"{b}-bit simulated quantization") for b in CFG["a2_bits"]],
        "A4": [(f"A4_skip{k}", "A4", ["--skip-blocks", str(k)], f"{k} of 28 transformer blocks bypassed") for k in CFG.get("a4_skips", [])],
        "A5": [(f"A5_res{k}", "A5", ["--image-res", str(k)], f"camera images reduced to {k} px per side") for k in CFG.get("a5_res", [])],
        "A7": [(f"A7_c{k}{A7SUF}", "A7", ["--cache-blocks", str(k), "--cache-steps", A7STEPS],
                f"{k} of 28 blocks reuse their previous-step output on denoising steps {A7STEPS} of 0..4") for k in CFG.get("a7_blocks", [])],
        "A8": [(f"A5_res{k}", "A5", ["--image-res", str(k)], f"camera images reduced to {k} px per side (second, milder strength)") for k in CFG.get("a8_res", [])],
        "A9": [(f"A5_res{k}", "A5", ["--image-res", str(k)], f"camera images reduced to {k} px per side (third strength, between the two already run)") for k in CFG.get("a9_res", [])],
    }
    ranked = set(CFG.get("rank_by_ratio", []))
    max_ratio = CFG.get("max_ratio", 20.0)
    for name in [n for n in CFG.get("order", ["A1", "A2"]) if plans.get(n)]:
        options = plans[name]
        # cheap treatment check on the first query of CHECK_N rollouts, strongest-preserving option first
        usable = []
        for variant, setting, extra, label in options:
            runner(f"{variant}_check", setting, extra + ["--first-chunk-only", "--no-video"]
                   + ([] if name in CFG.get("two_sample_checks", []) else ["--no-extra-sample"]), limit=CHECK_N)
            ratio, n = treatment_ratio(f"{variant}_check")
            ok = bool(ratio > 0.10)
            decide(f"{name} treatment check", "action change vs A0 must exceed 10% of A0's own sampling spread",
                   f"{label}: ratio {ratio:.3f} on {n} observations: {'pass' if ok else 'FAIL'}")
            usable.append((variant, setting, extra, label, ratio, ok))
        passing = [u for u in usable if u[5]]
        if not passing:
            notes[name] = "uninterpretable: no option changed the actions enough (treatment check failed)"
            decide(name, "no option passes the treatment check", "recorded as uninterpretable, setting skipped")
            continue
        if name in ranked:
            # drop options that plainly break the policy, then take the most disruptive of the rest and one milder fallback
            within = sorted([u for u in passing if u[4] <= max_ratio], key=lambda u: -u[4])
            too_much = [f"{u[3]} (ratio {u[4]:.1f})" for u in passing if u[4] > max_ratio]
            if too_much:
                decide(f"{name} selection", f"options whose first-query action change exceeds {max_ratio:g} x A0's sampling spread are treated as broken and excluded",
                       "excluded: " + "; ".join(too_much))
            passing = within[:2] if within else sorted(passing, key=lambda u: u[4])[:1]
            decide(f"{name} selection", "run the most disruptive remaining option; the milder one only if the first is abandoned at the early screen",
                   "order: " + " -> ".join(f"{u[3]} (ratio {u[4]:.2f})" for u in passing))
        # run options in order until P0 holds
        a0_by_id = {r["rollout_id"]: r for r in a0}
        for i, (variant, setting, extra, label, ratio, _) in enumerate(passing):
            last = i == len(passing) - 1
            if not args.mini and not last and N_ROWS > SCREEN_N:
                # early screen on the first SCREEN_N rows: do not spend hours on an option that plainly breaks the policy
                runner(variant, setting, extra, first_n=SCREEN_N)
                part = load(variant)[:SCREEN_N]
                g = 100 * (success_rate(part) - success_rate([a0_by_id[r["rollout_id"]] for r in part if r["rollout_id"] in a0_by_id]))
                if g < -SCREEN_DROP:
                    decide(name, f"early screen: stop an option if success on the first {SCREEN_N} episodes is more than {SCREEN_DROP:.0f} points below A0 on the same episodes",
                           f"{label}: gap {g:+.1f} points after {len(part)} episodes: abandoned, moving to the next option")
                    notes[name] = f"{label} abandoned at the early screen (gap {g:+.1f} points on {len(part)} episodes)"
                    continue
            runner(variant, setting, extra)
            rk = load(variant)
            gap = 100 * (success_rate(rk) - sr0)
            p0 = abs(gap) <= 3.0 + 1e-9
            decide(name, "P0: success rate within 3 points of A0", f"{label}: gap {gap:+.1f} points: {'holds' if p0 else 'does not hold'}")
            commit(f"Pilot: {variant} complete (success {success_rate(rk):.3f}, gap {gap:+.1f} pp)")
            chosen[name] = variant
            notes[name] = f"{label}; treatment ratio {ratio:.3f}; success gap {gap:+.1f} points"
            if p0:
                break
            if name in ranked:
                notes[name] += "; P0 does not hold: reported as 'success rate changed', excluded from P1/P2 (no further option run)"
                break
            if i == len(passing) - 1:
                notes[name] += "; P0 does not hold: reported as 'success rate changed', excluded from P1/P2"

    # ---- Stage 7: analysis and verdict -------------------------------------------------
    rows, info = scored(chosen)
    rep = AN.analyze(rows, n_boot=args.n_boot)
    signals = eligible
    go, boundary, lines = False, False, []
    for k, res in rep["settings"].items():
        valid_p1 = res["P0_holds"]                             # the 60-failure rule only limits AUROC conclusions
        valid = res["P0_holds"] and res["interpretable"]
        p1 = res.get("P1", {})
        lines.append(f"### {k} ({notes.get(k, '')})\n")
        lines.append(f"- rollouts {res['n']}, failures {res['n_fail']}, success {res['success_rate']:.3f}, "
                     f"gap {res['sr_gap_pp']:+.1f} points, P0 {'holds' if res['P0_holds'] else 'does not hold'}, "
                     f"{'AUROC interpretable' if res['interpretable'] else 'AUROC NOT interpretable (fewer than 60 failures in A0 eval or here)'}")
        if p1:
            lines.append(f"- P1 failure-type shift: TVD {p1['tvd']:.3f}, permutation p {p1['p']:.4f}, "
                         f"failures A0 {p1['n_fail_A0']} vs {k} {p1['n_fail_Ak']}: {'HOLDS' if p1['holds'] else 'does not hold'}")
            if valid_p1:
                go |= p1["holds"]
                boundary |= p1["tvd"] >= 0.075
        lines.append("\n| Signal | AUROC | Coverage minus 0.90 [95% CI] | AUROC change [95% CI] | P2 | P2a | P2b | P3 coverage after | Failures caught (A0 -> here) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for s, r in res["signals"].items():
            c, d = r["coverage_minus_target"], r["delta_auroc_paired"]
            p3 = r.get("P3", {}).get("coverage_after")
            lines.append(f"| {s}{'' if s in signals else ' (not used for the verdict)'} | {r['auroc']:.3f} | {AN.fmt(*c)} | {AN.fmt(*d)} | "
                         f"{r['P2']} | {r['P2a']} | {r['P2b']} | {'' if p3 is None else f'{p3:.3f}'} | "
                         f"{rep['signals_A0'][s]['detection_rate']:.2f} -> {r['detection_rate']:.2f} (drop {AN.fmt(*r['detection_drop'])}) |")
            if valid and s in signals:
                go |= r["P2"] or r["P2b"]
                boundary |= abs(c[0]) >= 0.075 or d[0] <= -0.025 or r["detection_drop"][0] >= 0.075
        lines.append("")
    # Secondary, descriptive: M-V within each perturbation type (threshold from that type's A0 fit successes)
    sec = ["## Secondary (descriptive): value head by perturbation type", "",
           "Underpowered by design; not part of the verdict.", "",
           "| Perturbation | Setting | Rollouts | Failures | M-V AUROC | Coverage minus 0.90 [95% CI] | Failures caught |",
           "|---|---|---|---|---|---|---|"]
    for pert in sorted({r["perturbation"] for r in rows}):
        sub = [r for r in rows if r["perturbation"] == pert and not np.isnan(r["scores"]["M-V"])]
        cal = [r["scores"]["M-V"] for r in sub if r["setting"] == "A0" and r["split"] == "fit" and r["success"]]
        if len(cal) < 5:
            continue
        tau = M.conformal_threshold(cal, 0.90)
        for k in sorted({r["setting"] for r in sub}):
            g = [r for r in sub if r["setting"] == k and (k != "A0" or r["split"] == "eval")]
            sc = np.array([r["scores"]["M-V"] for r in g])
            yy = np.array([not r["success"] for r in g])
            if len(g) == 0 or yy.all():
                continue
            cov = M.bootstrap_ci(lambda i: M.coverage(sc[i][~yy[i]], tau) - 0.90, len(g), min(args.n_boot, 2000), 0)
            caught = f"{np.mean(sc[yy] > tau):.2f}" if yy.any() else ""
            sec.append(f"| {pert} | {k}{' (eval)' if k == 'A0' else ''} | {len(g)} | {int(yy.sum())} | {M.auroc(sc, yy):.3f} | {AN.fmt(*cov)} | {caught} |")
    sec.append("")
    missing = [k for k in CFG.get("order", ["A1", "A2"]) if k not in rep["settings"]]
    verdict = ("GO: at least one of P1/P2 holds with the treatment check passed" if go else
               "EXTEND ONCE: point estimates at or above half the thresholds, not yet conclusive (+200 rollouts per setting)" if boundary else
               "STOP: P1 and P2 are both below half the thresholds; write the one-page negative result")
    cells = [(k, sg) for k, res in rep["settings"].items() if res["P0_holds"] and res["interpretable"]
             for sg, rr in res["signals"].items() if sg in signals and (rr["P2"] or rr["P2b"])]
    p1_any = any(res.get("P1", {}).get("holds") and res["P0_holds"] for res in rep["settings"].values())
    if go and not p1_any and len(cells) == 1:
        verdict += f" [note: rests on a single P2 cell, {cells[0][1]} in {cells[0][0]}; see multiplicity caveat A9]"
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join([
        "# Pilot report", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Readout: {info['readout']}, window T = {info['T']} chunks. Probe: {info['probe']}.",
        f"Perturbations: camera shift {CFG['camera_shift']} m, image noise std {CFG['noise_std']}.", "",
        f"## Verdict\n\n**{verdict}**", "",
        f"A0: eval rollouts {rep['A0']['n_eval']}, eval failures {rep['A0']['n_fail_eval']}, eval success {rep['A0']['success_rate']:.3f}.",
        "A0 eval AUROC: " + ", ".join(f"{k} {v:.3f}" for k, v in auc.items()) + f". Signals eligible for P2: {eligible or 'none'}.",
        *(f"{k}: {notes[k]}" for k in missing if k in notes), "",
        "One model, one benchmark: this decides whether to continue, it is not a paper-level claim.", "",
        "## Settings", "", *lines, *sec,
        "## Raw numbers", "", "```json", json.dumps(rep, indent=1, default=float), "```", ""]))
    decide("final", "decision rule (pre-registration section 3)", verdict)
    commit("Pilot: final report")
    log(f"VERDICT: {verdict}")
    log(f"report: {REPORT}")


if __name__ == "__main__":
    main()
