"""Where along an episode do the monitor signals of an accelerated setting move away from A0?

Exploratory, descriptive, CPU only: reads finished rollouts, changes nothing. Three views, each A0 against
every accelerated run found for the tag:

  1. by query index: value head and imagined change (wrist) at query 1, 2, ... (does a first-query shift persist?)
  2. by phase of the episode at the moment of the query (kinematic, same proxies as the failure classifier):
       reach    gripper open, nothing has been lifted yet
       closing  gripper closed, nothing held
       holding  an object is lifted and within its carry distance of the gripper
       between  gripper open after something has been held (moving on to the next sub-goal)
  3. by readout point: a 0.90 conformal threshold on A0 fit successes for "-value at query c", then coverage and
     detection rate on eval rollouts of A0 and of the accelerated run, for several c.

    python scripts/phase_analysis.py                 # tag from prereg/config.json, all finished runs
    python scripts/phase_analysis.py --runs A4_skip4 A1_1step

Many comparisons are printed; none of them is a registered test. Read them as descriptions.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wamaudit.failures import HELD_LIFT_M, REL, held_m  # noqa: E402
from wamaudit.metrics import conformal_threshold, coverage  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default=json.loads((REPO / "prereg" / "config.json").read_text())["tag"])
ap.add_argument("--runs", nargs="*", default=None, help="accelerated run names without the tag, e.g. A4_skip4")
ap.add_argument("--min-rollouts", type=int, default=30)
ap.add_argument("--max-query", type=int, default=24)
a = ap.parse_args()
BASE = Path(os.path.expanduser("~/wam-accel-work/runs"))
PHASES = ["reach", "closing", "holding", "between"]


def phases_at_queries(z):
    """Phase label for each query of one rollout, or None where state is missing."""
    qt = np.asarray(z["query_t"], dtype=int)
    try:
        names = [str(n) for n in z["obj_names"]]
        pos = np.asarray(z["obj_pos"], dtype=np.float32)
        cmd = np.asarray(z["gripper_cmd"], dtype=np.float32)
        if pos.ndim != 3 or len(pos) < 2 or len(cmd) != len(pos) or len(qt) == 0:
            return [None] * len(qt)
    except Exception:
        return [None] * len(qt)
    abs_i = {n[:-4]: i for i, n in enumerate(names) if n.endswith("_pos") and not n.endswith(REL)}
    rel_i = {n[:-len(REL)]: i for i, n in enumerate(names) if n.endswith(REL)}
    closed = cmd > 0
    held_any = np.zeros(len(pos), bool)
    for obj, i in abs_i.items():
        lift = pos[:, i, 2] - pos[0, i, 2]
        dist = np.linalg.norm(pos[:, rel_i[obj]], axis=1) if obj in rel_i else np.zeros(len(pos))
        held_any |= (lift >= HELD_LIFT_M) & (dist <= held_m(obj)) & closed
    ever_held = np.maximum.accumulate(held_any)
    out = []
    for t in qt - qt[0]:
        s = int(min(max(t, 0), len(pos) - 1))
        if held_any[s]:
            out.append("holding")
        elif closed[s]:
            out.append("closing")
        elif ever_held[s]:
            out.append("between")
        else:
            out.append("reach")
    return out


def load(run):
    d = BASE / f"{a.tag}_{run}"
    f = d / "rollouts.jsonl"
    out = {}
    if not f.exists():
        return out
    for l in f.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("error") or r.get("first_chunk_only"):
            continue
        try:
            z = np.load(d / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")
            v = np.asarray(z["value"], dtype=float)
            P, O = np.asarray(z["pred_latent"], np.float32), np.asarray(z["obs_latent"], np.float32)
            imag = np.sqrt(np.mean(np.square(P[:, :, 0] - O[:, :, 0]), axis=(1, 2, 3))) if P.ndim == 5 and P.shape == O.shape else np.full(len(v), np.nan)
            out[r["rollout_id"]] = dict(value=v, imag=imag, phase=phases_at_queries(z), success=bool(r["success"]),
                                        split=r["split"], task=int(r["task_id"]))
        except Exception:
            pass
    return out


def sd_shift(x0, x1):
    x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
    x0, x1 = x0[np.isfinite(x0)], x1[np.isfinite(x1)]
    if len(x0) < 5 or len(x1) < 5:
        return float("nan")
    return float((x1.mean() - x0.mean()) / (x0.std() + 1e-9))


def fmt(x, w=8, p=3):
    return f"{x:>{w}.{p}f}" if np.isfinite(x) else f"{'-':>{w}}"


a0 = load("A0")
if len(a0) < a.min_rollouts:
    raise SystemExit(f"A0 has only {len(a0)} finished rollouts for tag {a.tag}")
runs = a.runs
if runs is None:
    runs = sorted(p.name[len(a.tag) + 1:] for p in BASE.glob(f"{a.tag}_A*") if not p.name.endswith("_check") and p.name != f"{a.tag}_A0")
fit_succ = [r for r in a0.values() if r["split"] == "fit" and r["success"]]
T = int(np.median([len(r["value"]) for r in fit_succ])) if fit_succ else 16
print(f"tag {a.tag}: A0 {len(a0)} rollouts (success {np.mean([r['success'] for r in a0.values()]):.3f}); window T = {T} queries")
print("EXPLORATORY: descriptive views, no registered test. shift/sd = (accelerated mean - A0 mean) / A0 sd.\n")

for run in runs:
    b = load(run)
    ids = sorted(set(a0) & set(b))
    if len(ids) < a.min_rollouts:
        print(f"=== {run}: only {len(ids)} rollouts shared with A0, skipped ===\n")
        continue
    A, B = [a0[i] for i in ids], [b[i] for i in ids]
    print(f"=== {run}: {len(ids)} episodes shared with A0 | success A0 {np.mean([r['success'] for r in A]):.3f}, here {np.mean([r['success'] for r in B]):.3f} ===")

    # 1. by query index
    print("\n1. by query index (all episodes still running at that query; later queries contain fewer, mostly failing, episodes)")
    print(f"   {'query':>5}{'n A0':>6}{'n here':>7} | {'value A0':>9}{'here':>8}{'shift/sd':>9} | {'imag A0':>8}{'here':>8}{'shift/sd':>9} | value shift/sd among: {'A0-succ':>8}{'A0-fail':>8}")
    for c in list(range(0, min(a.max_query, 2 * T))):
        if c >= 8 and c % 2 == 1 and c != T - 1:
            continue
        va, vb = [r["value"][c] for r in A if len(r["value"]) > c], [r["value"][c] for r in B if len(r["value"]) > c]
        ia, ib = [r["imag"][c] for r in A if len(r["imag"]) > c], [r["imag"][c] for r in B if len(r["imag"]) > c]
        if min(len(va), len(vb)) < 10:
            break
        # same episodes split by their A0 outcome, to see whether the shift depends on how the episode goes under A0
        by = {}
        for flag in (True, False):
            sel = [(x, y) for x, y in zip(A, B) if x["success"] == flag and len(x["value"]) > c and len(y["value"]) > c]
            by[flag] = sd_shift([x["value"][c] for x, _ in sel], [y["value"][c] for _, y in sel])
        mark = "  <- readout point (at_T)" if c == T - 1 else ""
        print(f"   {c + 1:>5}{len(va):>6}{len(vb):>7} | {np.mean(va):>9.3f}{np.mean(vb):>8.3f}{fmt(sd_shift(va, vb), 9, 2)} | "
              f"{np.nanmean(ia):>8.3f}{np.nanmean(ib):>8.3f}{fmt(sd_shift(ia, ib), 9, 2)} | {'':21}{fmt(by[True], 8, 2)}{fmt(by[False], 8, 2)}{mark}")

    # 2. by phase
    print(f"\n2. by phase at the moment of the query (first {T} queries of each episode)")
    print(f"   {'phase':<9}{'share A0':>9}{'here':>7} | {'value A0':>9}{'here':>8}{'shift/sd':>9} | {'imag A0':>8}{'here':>8}{'shift/sd':>9}")

    def collect(rows):
        d = {p: dict(v=[], i=[]) for p in PHASES}
        for r in rows:
            for c, p in enumerate(r["phase"][:T]):
                if p in d and c < len(r["value"]):
                    d[p]["v"].append(r["value"][c])
                    d[p]["i"].append(r["imag"][c] if c < len(r["imag"]) else np.nan)
        return d
    da, db = collect(A), collect(B)
    na, nb = sum(len(da[p]["v"]) for p in PHASES), sum(len(db[p]["v"]) for p in PHASES)
    if na == 0 or nb == 0:
        print("   no per-step state recorded: phases unavailable")
    else:
        for p in PHASES:
            va, vb, ia, ib = da[p]["v"], db[p]["v"], da[p]["i"], db[p]["i"]
            if min(len(va), len(vb)) < 10:
                print(f"   {p:<9}{len(va) / na:>9.2f}{len(vb) / nb:>7.2f} | too few queries")
                continue
            print(f"   {p:<9}{len(va) / na:>9.2f}{len(vb) / nb:>7.2f} | {np.mean(va):>9.3f}{np.mean(vb):>8.3f}{fmt(sd_shift(va, vb), 9, 2)} | "
                  f"{np.nanmean(ia):>8.3f}{np.nanmean(ib):>8.3f}{fmt(sd_shift(ia, ib), 9, 2)}")

    # 3. by readout point
    print("\n3. threshold on '-value at query c' set on A0 fit successes (0.90), applied to eval rollouts")
    print(f"   {'query c':>7} | {'coverage A0':>12}{'here':>7}{'move':>7} | {'detection A0':>13}{'here':>7}{'move':>7} | n succ/fail A0, here")
    for c in sorted({0, 3, 7, 11, T - 1, min(a.max_query, T + 4) - 1}):
        sc = lambda r: -r["value"][min(c, len(r["value"]) - 1)]
        fit = [sc(r) for r in a0.values() if r["split"] == "fit" and r["success"] and len(r["value"])]
        if len(fit) < 10:
            continue
        tau = conformal_threshold(fit, 0.90)
        ea, eb = [r for r in A if r["split"] == "eval" and len(r["value"])], [r for r in B if r["split"] == "eval" and len(r["value"])]
        sa, fa = [sc(r) for r in ea if r["success"]], [sc(r) for r in ea if not r["success"]]
        sb, fb = [sc(r) for r in eb if r["success"]], [sc(r) for r in eb if not r["success"]]
        if min(len(sa), len(sb), len(fa), len(fb)) < 5:
            print(f"   {c + 1:>7} | too few eval rollouts yet (succ/fail A0 {len(sa)}/{len(fa)}, here {len(sb)}/{len(fb)})")
            continue
        ca, cb = coverage(sa, tau), coverage(sb, tau)
        dra, drb = 1 - coverage(fa, tau), 1 - coverage(fb, tau)
        mark = "  <- registered readout" if c == T - 1 else ""
        print(f"   {c + 1:>7} | {ca:>12.3f}{cb:>7.3f}{cb - ca:>+7.3f} | {dra:>13.3f}{drb:>7.3f}{drb - dra:>+7.3f} | {len(sa)}/{len(fa)}, {len(sb)}/{len(fb)}{mark}")
    print("   (registered P2 needs a move of 0.15 in coverage or a drop of 0.15 in detection, at the registered readout only)\n")
