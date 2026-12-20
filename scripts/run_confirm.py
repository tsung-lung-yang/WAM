"""Confirmation runs (GPU). Protocol: prereg/CONFIRMATION.md. Resumable: run again after any stop.

Stage 1  validate the reset fix. The exploration runs showed that the first observation of an episode can depend on which
         episodes ran before it in the same process. For reset-fix level 1 (then 2 if needed) three A0 runs with different
         histories are compared on the episodes they share:
           X  every manifest row, first query only          (20 episodes per task before the last one)
           Y  every 7th row, first query only               (different number of earlier resets)
           Z  every 7th row, full episodes, one sample      (earlier episodes ran to the end)
         The level passes if the first observation latent agrees (max abs difference < 0.02) for every shared episode in
         X-Y and Y-Z. Level 0 (old behaviour) is run as X and Y only, as a control that the comparison can see the problem.
Stage 2  200 episodes per setting on prereg/confirm_manifest.csv with the chosen level, two samples per query:
         A0, 128 px, 1 step, 48 px, A0 with other sampling noise (run-to-run variation), 5 bit, caching.

    python scripts/run_confirm.py            # run / resume
    python scripts/run_confirm.py --status   # what exists
    python scripts/run_confirm.py --dry-run  # print the commands only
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

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--status", action="store_true")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--skip-validation", type=int, default=None, choices=[1, 2], help="use this reset-fix level without stage 1")
args = ap.parse_args()

CFG = json.loads((REPO / "prereg" / "config.json").read_text())
TAG = "conf"
RUNS = Path(os.path.expanduser("~/wam-accel-work/runs"))
COSMOS = Path(os.path.expanduser("~/wam-accel-work/cosmos-policy"))
MANIFEST = REPO / "prereg" / "confirm_manifest.csv"
ROWS = list(csv.DictReader(open(MANIFEST)))
N = len(ROWS)
STRIDE, TOL = 7, 0.02
N_STRIDE = len(ROWS[::STRIDE])
DECISIONS = REPO / "logs" / "confirm_decisions.md"
MAIN = [  # (run name, runner setting, extra arguments, description)
    ("A0", "A0", [], "baseline"),
    ("A5_res128", "A5", ["--image-res", "128"], "camera images reduced to 128 px per side"),
    ("A1_1step", "A1", ["--steps", "1"], "1 denoising step"),
    ("A5_res48", "A5", ["--image-res", "48"], "camera images reduced to 48 px per side"),
    ("A0n", "A0", ["--noise-seed-offset", "500000"], "baseline with other sampling noise (run-to-run variation)"),
    ("A2_5bit", "A2", ["--quant-bits", "5"], "5-bit simulated quantization"),
    ("A7_c21s24", "A7", ["--cache-blocks", "21", "--cache-steps", "2,4"], "21 of 28 blocks reuse their previous-step output on denoising steps 2 and 4"),
]


def log(msg):
    print(f"[confirm {time.strftime('%m-%d %H:%M')}] {msg}", flush=True)


def decide(stage, rule, outcome):
    new = not DECISIONS.exists()
    with open(DECISIONS, "a") as f:
        if new:
            f.write("# Confirmation runs: automatic decisions\n\n| time | stage | rule (fixed in prereg/CONFIRMATION.md) | outcome |\n|---|---|---|---|\n")
        f.write(f"| {time.strftime('%Y-%m-%d %H:%M')} | {stage} | {rule} | {outcome} |\n")
    log(f"DECISION {stage}: {rule} -> {outcome}")


def run_dir(name):
    return RUNS / f"{TAG}_{name}"


def load(name):
    f = run_dir(name) / "rollouts.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def runner(name, setting, extra, want, stride=1):
    have = len(load(name))
    if have >= want:
        log(f"{name}: {have}/{want} already done")
        return
    log(f"{name}: running {want - have} rollouts (have {have}/{want})")
    cmd = ["uv", "run", "--extra", "cu128", "--group", "libero", "--python", "3.10", "python",
           str(REPO / "runner" / "rollout.py"), "--setting", setting, "--tag", f"{TAG}_{name}", "--manifest", str(MANIFEST),
           "--camera-shift", str(CFG["camera_shift"]), "--noise-std", str(CFG["noise_std"])] + extra
    if stride > 1:
        cmd += ["--stride", str(stride)]
    if args.dry_run:
        print("   " + " ".join(cmd))
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HUB_DISABLE_XET="1", MUJOCO_GL="egl")
    with open(RUNS / f"{TAG}.log", "a") as logf:
        p = subprocess.Popen(cmd, cwd=COSMOS, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            logf.write(line)
            if line.startswith("[runner]"):
                print(line, end="", flush=True)
        p.wait()
    if len(load(name)) < want:
        log(f"STOP: {name} ended with {len(load(name))}/{want} rollouts. See {RUNS / (TAG + '.log')}; run again to resume.")
        sys.exit(2)


def first_obs(name):
    out = {}
    for r in load(name):
        try:
            z = np.load(run_dir(name) / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")
            if len(z["obs_latent"]):
                out[r["rollout_id"]] = z["obs_latent"][0].astype(np.float32)
        except Exception:
            pass
    return out


def differing(a, b):
    """(shared episodes, episodes whose first observation differs, tasks they belong to)"""
    A, B = first_obs(a), first_obs(b)
    ids = sorted(set(A) & set(B))
    bad = [i for i in ids if A[i].shape != B[i].shape or float(np.abs(A[i] - B[i]).max()) >= TOL]
    return len(ids), len(bad), sorted({i[:3] for i in bad})


def validate():
    if args.skip_validation:
        decide("reset fix", "validation skipped by hand", f"level {args.skip_validation}")
        return args.skip_validation
    marker = RUNS / f"{TAG}_reset_level.json"
    if marker.exists():
        lvl = json.loads(marker.read_text())["level"]
        log(f"reset fix: level {lvl} chosen earlier ({marker})")
        return lvl
    chosen, passed = None, False
    for lvl in (1, 2):
        fix = ["--reset-fix", str(lvl)]
        runner(f"val{lvl}_X", "A0", fix + ["--first-chunk-only", "--no-extra-sample", "--no-video"], N)
        runner(f"val{lvl}_Y", "A0", fix + ["--first-chunk-only", "--no-extra-sample", "--no-video"], N_STRIDE, stride=STRIDE)
        runner(f"val{lvl}_Z", "A0", fix + ["--no-extra-sample", "--no-video"], N_STRIDE, stride=STRIDE)
        if args.dry_run:
            continue
        (n1, b1, t1), (n2, b2, t2) = differing(f"val{lvl}_X", f"val{lvl}_Y"), differing(f"val{lvl}_Y", f"val{lvl}_Z")
        ok = n1 >= N_STRIDE - 2 and n2 >= N_STRIDE - 2 and b1 == 0 and b2 == 0
        decide(f"reset fix level {lvl}", "first observation must agree for every shared episode across three run histories",
               f"other reset count: {b1} of {n1} differ {t1 or ''}; after full episodes: {b2} of {n2} differ {t2 or ''}: {'pass' if ok else 'FAIL'}")
        chosen = lvl
        if ok:
            passed = True
            break
    if args.dry_run:
        return 1
    # control: can the comparison see the problem under the old behaviour?
    runner("val0_X", "A0", ["--first-chunk-only", "--no-extra-sample", "--no-video"], N)
    runner("val0_Y", "A0", ["--first-chunk-only", "--no-extra-sample", "--no-video"], N_STRIDE, stride=STRIDE)
    n0, b0, t0 = differing("val0_X", "val0_Y")
    decide("reset fix control", "old behaviour, same comparison (informative only)",
           f"{b0} of {n0} differ {t0 or ''}" + ("" if b0 else ": the comparison did NOT reproduce the problem, so a pass above is weaker evidence"))
    if not passed:
        decide("reset fix", "no level passed", f"continuing with level {chosen}; pairing across settings is approximate, as in the exploration runs")
    marker.write_text(json.dumps(dict(level=chosen, passed=passed, time=time.strftime("%Y-%m-%dT%H:%M:%S"))))
    return chosen


def status():
    names = [f"val{l}_{k}" for l in (1, 2, 0) for k in "XYZ"] + [m[0] for m in MAIN]
    for n in names:
        r = load(n)
        if r:
            full = [x for x in r if not x.get("first_chunk_only")]
            sr = f", success {np.mean([x['success'] for x in full]):.3f}" if full else ""
            sec = f", {np.mean([x['episode_seconds'] for x in r]):.0f} s/episode" if r else ""
            print(f"  {TAG}_{n:<12} {len(r):>3} rollouts{sr}{sec}")
    m = RUNS / f"{TAG}_reset_level.json"
    print(f"  reset fix: {m.read_text() if m.exists() else 'not decided yet'}")


def main():
    if args.status:
        return status()
    log(f"manifest {MANIFEST.name}: {N} episodes; camera shift {CFG['camera_shift']}")
    lvl = validate()
    for name, setting, extra, label in MAIN:
        runner(name, setting, extra + ["--reset-fix", str(lvl)], N)
        if args.dry_run:
            continue
        r = load(name)
        decide(name, "200 confirmation episodes (no stopping rule; analysis after all settings are done)",
               f"{label}: {len(r)} episodes, success {np.mean([x['success'] for x in r]):.3f}, {np.mean([x['episode_seconds'] for x in r]):.0f} s/episode")
    log("all confirmation runs done")
    # Next stage (second task suite). The file is looked up only now, so it can arrive by `git pull` while this
    # process is running: no restart is needed to chain it.
    nxt = REPO / "scripts" / "run_suite2.py"
    if args.dry_run:
        return
    if nxt.exists():
        log(f"starting next stage: {nxt.name}")
        sys.exit(subprocess.run([sys.executable, str(nxt)]).returncode)
    log(f"no next stage found ({nxt.name} is not in the repository): the GPU is idle from here")


if __name__ == "__main__":
    main()
