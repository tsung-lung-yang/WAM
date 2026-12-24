"""Second task suite (GPU): LIBERO-Goal with the same checkpoint. Protocol: prereg/CONFIRMATION.md, section 'Second suite'.
Started automatically by scripts/run_confirm.py when the confirmation runs are done. Resumable.

Stage 0  sanity: 60 calibration episodes without perturbation. The checkpoint is expected to solve this suite
         (success >= 0.80). If not, stop: the assumption that one checkpoint covers all four suites is wrong here.
Stage 1  calibrate the camera shift so that A0 succeeds in 50-75% of 60 calibration episodes (one sample per query).
         Start at the LIBERO-10 value, then bisect between the largest shift that was too easy and the smallest that was
         too hard (x1.5 / x0.67 while only one side is known), within [0.03, 0.45] m, at most 6 shifts.
         If none lands in the band: the one closest to 0.625 is used if its success is within 0.35-0.85, otherwise stop.
Stage 2  300 episodes per setting on prereg/suite2_manifest.csv, two samples per query: A0, 1 step, caching, 128 px, 48 px.

    python scripts/run_suite2.py            # run / resume
    python scripts/run_suite2.py --status
    python scripts/run_suite2.py --dry-run
    python scripts/run_suite2.py --fake     # control-flow test without a GPU
    python scripts/run_suite2.py --suite object | spatial   # later suites, same procedure; rules: prereg/NEW_SUITES.md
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
ap.add_argument("--fake", action="store_true")
ap.add_argument("--suite", choices=("goal", "object", "spatial"), default="goal")
ap.add_argument("--fake-curve", default="0.98,4.0", help="--fake only: success = a - b * shift")
args = ap.parse_args()

CFG = json.loads((REPO / "prereg" / "config.json").read_text())
SUITE, TAG = f"libero_{args.suite}", args.suite + ("_fake" if args.fake else "")
FILE = "suite2" if args.suite == "goal" else args.suite
RULES = "CONFIRMATION.md" if args.suite == "goal" else "NEW_SUITES.md"
RUNS = Path(os.path.expanduser("~/wam-accel-work/runs"))
COSMOS = Path(os.path.expanduser("~/wam-accel-work/cosmos-policy"))
MANIFEST, CALIB = REPO / "prereg" / f"{FILE}_manifest.csv", REPO / "prereg" / f"{FILE}_calib_manifest.csv"
N, N_CAL = sum(1 for _ in csv.DictReader(open(MANIFEST))), sum(1 for _ in csv.DictReader(open(CALIB)))
DECISIONS = (RUNS if args.fake else REPO / "logs") / f"{FILE}_decisions{'_fake' if args.fake else ''}.md"
STATE = RUNS / f"{TAG}_state.json"
BAND, TARGET, WIDE, LIMITS, MAX_TRIES, SANITY = (0.50, 0.75), 0.625, (0.35, 0.85), (0.03, 0.45), 6, 0.80
MAIN = [("A0", "A0", [], "baseline"),
        ("A1_1step", "A1", ["--steps", "1"], "1 denoising step"),
        ("A7_c21s24", "A7", ["--cache-blocks", "21", "--cache-steps", "2,4"], "21 of 28 blocks reuse their previous-step output on denoising steps 2 and 4"),
        ("A5_res128", "A5", ["--image-res", "128"], "camera images reduced to 128 px per side"),
        ("A5_res48", "A5", ["--image-res", "48"], "camera images reduced to 48 px per side")]


def log(msg):
    print(f"[{FILE} {time.strftime('%m-%d %H:%M')}] {msg}", flush=True)


def decide(stage, rule, outcome):
    DECISIONS.parent.mkdir(parents=True, exist_ok=True)
    new = not DECISIONS.exists()
    with open(DECISIONS, "a") as f:
        if new:
            f.write(f"# {SUITE}: automatic decisions\n\n| time | stage | rule (fixed in prereg/{RULES}) | outcome |\n|---|---|---|---|\n")
        f.write(f"| {time.strftime('%Y-%m-%d %H:%M')} | {stage} | {rule} | {outcome} |\n")
    log(f"DECISION {stage}: {rule} -> {outcome}")


def run_dir(name):
    return RUNS / f"{TAG}_{name}"


def load(name):
    f = run_dir(name) / "rollouts.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def success(name):
    r = load(name)
    return float(np.mean([x["success"] for x in r])) if r else float("nan")


def runner(name, setting, manifest, want, shift, extra):
    have = len(load(name))
    if have >= want:
        log(f"{name}: {have}/{want} already done (success {success(name):.3f})")
        return
    log(f"{name}: running {want - have} rollouts (have {have}/{want}), camera shift {shift}")
    cmd = ["uv", "run", "--extra", "cu128", "--group", "libero", "--python", "3.10", "python",
           str(REPO / "runner" / "rollout.py"), "--setting", setting, "--suite", SUITE, "--tag", f"{TAG}_{name}",
           "--manifest", str(manifest), "--camera-shift", str(shift), "--noise-std", str(CFG["noise_std"])] + extra
    if args.dry_run:
        print("   " + " ".join(cmd))
        return
    if args.fake:
        a, b = (float(x) for x in args.fake_curve.split(","))
        rng = np.random.default_rng(abs(hash((name, shift))) % 2 ** 31)
        d = run_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "rollouts.jsonl", "a") as f:
            for row in list(csv.DictReader(open(manifest)))[have:want]:
                f.write(json.dumps(dict(rollout_id=row["rollout_id"], setting=setting, episode_seconds=60.0,
                                        success=bool(rng.random() < min(1.0, max(0.0, a - b * shift))))) + "\n")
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


def reset_level():
    m = RUNS / "conf_reset_level.json"
    return int(json.loads(m.read_text())["level"]) if m.exists() else 1


def next_shift(tried):
    """tried: {shift: success}. Success falls as the shift grows."""
    easy = [s for s, v in tried.items() if v > BAND[1]]   # shift too small
    hard = [s for s, v in tried.items() if v < BAND[0]]   # shift too large
    if easy and hard:
        lo, hi = max(easy), min(hard)
        if lo >= hi:   # not monotone on 60 episodes: fall back to the midpoint of everything tried
            lo, hi = min(tried), max(tried)
        s = (lo + hi) / 2
    elif easy:
        s = max(easy) * 1.5
    else:
        s = min(hard) / 1.5
    return round(min(LIMITS[1], max(LIMITS[0], s)), 3)


def calibrate(fix):
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    if "shift" in st:
        log(f"camera shift {st['shift']} chosen earlier")
        return st["shift"]
    one = fix + ["--no-extra-sample", "--no-video"]
    runner("cal_s0.000", "A0", CALIB, N_CAL, 0.0, one)
    if args.dry_run:
        return CFG["camera_shift"]
    s0 = success("cal_s0.000")
    ok = s0 >= SANITY
    decide("sanity", f"without perturbation A0 must succeed in at least {SANITY:.0%} of {N_CAL} calibration episodes",
           f"success {s0:.3f}: {'pass' if ok else 'STOP'}")
    if not ok:
        sys.exit(3)
    tried, shift = {}, float(CFG["camera_shift"])
    while True:
        runner(f"cal_s{shift:.3f}", "A0", CALIB, N_CAL, shift, one)
        tried[shift] = success(f"cal_s{shift:.3f}")
        inside = BAND[0] <= tried[shift] <= BAND[1]
        decide("calibration", f"A0 success within {BAND[0]:.2f}-{BAND[1]:.2f} on {N_CAL} calibration episodes",
               f"shift {shift}: success {tried[shift]:.3f}: {'accept' if inside else 'outside'}")
        if inside:
            break
        nxt = next_shift(tried)
        if len(tried) >= MAX_TRIES or nxt in tried:
            shift = min(tried, key=lambda s: abs(tried[s] - TARGET))
            good = WIDE[0] <= tried[shift] <= WIDE[1]
            decide("calibration", f"no shift in the band after {len(tried)} tries: closest to {TARGET} if within {WIDE[0]:.2f}-{WIDE[1]:.2f}",
                   f"shift {shift}: success {tried[shift]:.3f}: {'use' if good else 'STOP'}")
            if not good:
                sys.exit(3)
            break
        shift = nxt
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(dict(shift=shift, tried={str(k): v for k, v in tried.items()}, sanity=s0)))
    return shift


def status():
    for d in sorted(RUNS.glob(f"{TAG}_*")):
        if (d / "rollouts.jsonl").exists():
            r = [json.loads(l) for l in (d / "rollouts.jsonl").read_text().splitlines() if l.strip()]
            print(f"  {d.name:<22} {len(r):>3} rollouts, success {np.mean([x['success'] for x in r]):.3f}, "
                  f"{np.mean([x.get('episode_seconds', 0) for x in r]):.0f} s/episode")
    print(f"  state: {STATE.read_text() if STATE.exists() else 'shift not chosen yet'}")


def main():
    if args.status:
        return status()
    if args.suite != "goal" and not (args.fake or args.dry_run):
        g = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
        f = "prereg/NEW_SUITES.md"
        if "Status: FIXED" not in (REPO / f).read_text() or not g("log", "-1", "--format=%h", "--", f) or g("status", "--porcelain", "--", f):
            log(f"STOP: {f} is still a draft or not committed. The rules come before the first episode.")
            sys.exit(4)
    lvl = reset_level()
    fix = ["--reset-fix", str(lvl)]
    log(f"suite {SUITE}: {N} episodes per setting, {N_CAL} calibration episodes, reset fix level {lvl}")
    shift = calibrate(fix)
    for name, setting, extra, label in MAIN:
        runner(name, setting, MANIFEST, N, shift, extra + fix)
        if args.dry_run:
            continue
        r = load(name)
        decide(name, f"{N} episodes (no stopping rule)", f"{label}: success {success(name):.3f}, "
               f"{np.mean([x.get('episode_seconds', 0) for x in r]):.0f} s/episode")
    log(f"{SUITE} done")


if __name__ == "__main__":
    main()
