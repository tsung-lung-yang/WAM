"""Early, informal look at Gate 3: does acceleration move the imagination-based signal? CPU only.

    python scripts/compare_imagination.py            # tag from prereg/config.json
    python scripts/compare_imagination.py --tag main_mini

Uses the treatment-check runs: the FIRST model query of the same episodes, same observation and same
initial noise, under A0 and under each accelerated option. Compares, per episode:
    imagined change  = RMS(predicted next wrist latent - current wrist latent)   (what M-I is built on)
    value            = the value head output                                       (what M-V / M-V2 are built on)

Not the registered test: that uses whole rollouts and the mean over the first T chunks. The first
query is the start of an episode, so this only shows whether the scale of the signal moves.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default=json.loads((REPO / "prereg" / "config.json").read_text())["tag"])
a = ap.parse_args()
base = Path(os.path.expanduser("~/wam-accel-work/runs"))


def first_query(variant):
    out = {}
    f = base / f"{a.tag}_{variant}" / "rollouts.jsonl"
    if not f.exists():
        return out
    for l in f.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        try:
            z = np.load(base / f"{a.tag}_{variant}" / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")
            P, O = z["pred_latent"][0].astype(np.float32), z["obs_latent"][0].astype(np.float32)   # [16, 2, 28, 28]
            out[r["rollout_id"]] = dict(
                imag=float(np.sqrt(np.mean((P[:, 0] - O[:, 0]) ** 2))),
                imag3=float(np.sqrt(np.mean((P[:, 1] - O[:, 1]) ** 2))),
                value=float(r["chunk_value"][0]), obs=O, success=bool(r["success"]))
        except Exception:
            pass
    return out


def ranks(x):
    return np.argsort(np.argsort(x)).astype(float)


a0 = first_query("A0")
if not a0:
    raise SystemExit(f"no A0 data for tag {a.tag}")
variants = sorted(p.name[len(a.tag) + 1:] for p in base.glob(f"{a.tag}_*_check"))
if not variants:
    raise SystemExit("no treatment-check runs yet (they start after A0 finishes)")
print(f"tag {a.tag}: first model query, same episode and same initial noise. A0 has {len(a0)} episodes.\n")
print(f"{'option':<16}{'n':>4} | {'imagined change (wrist)':^44} | {'value head':^30} | obs check")
print(f"{'':<16}{'':>4} | {'A0':>8}{'here':>8}{'ratio':>8}{'shift/sd':>10}{'rank r':>8} | {'A0':>8}{'here':>8}{'shift/sd':>10} |")
summary = []
for v in variants:
    b = first_query(v)
    ids = sorted(set(a0) & set(b))
    if len(ids) < 3:
        continue
    x0, x1 = np.array([a0[i]["imag"] for i in ids]), np.array([b[i]["imag"] for i in ids])
    v0, v1 = np.array([a0[i]["value"] for i in ids]), np.array([b[i]["value"] for i in ids])
    obs_d = max(float(np.abs(a0[i]["obs"] - b[i]["obs"]).max()) for i in ids)
    r = float(np.corrcoef(ranks(x0), ranks(x1))[0, 1]) if x0.std() > 0 and x1.std() > 0 else float("nan")
    sh, shv = (x1.mean() - x0.mean()) / (x0.std() + 1e-9), (v1.mean() - v0.mean()) / (v0.std() + 1e-9)
    print(f"{v:<16}{len(ids):>4} | {x0.mean():>8.3f}{x1.mean():>8.3f}{np.median(x1 / x0):>8.2f}{sh:>+10.2f}{r:>8.2f} | "
          f"{v0.mean():>8.3f}{v1.mean():>8.3f}{shv:>+10.2f} | {'same' if obs_d < 0.02 else f'DIFFERENT ({obs_d:.3f})'}")
    # what an inherited threshold would do at this query: alarm when the imagined change is below A0's 10th percentile
    ok = np.array([a0[i]["success"] for i in ids])
    if ok.sum() >= 10:
        tau = np.quantile(x0[ok], 0.10)
        summary.append((v, int(ok.sum()), float(np.mean(x0[ok] >= tau)), float(np.mean(x1[ok] >= tau))))
print("\nratio = median of (here / A0) per episode. shift/sd = change of the mean in units of A0's spread across episodes.")
print("rank r = rank correlation across episodes (1 = the order of episodes is kept, only the scale moves).")
if summary:
    print("\nIf a threshold were set on A0 at this single query (alarm when imagined change is below the 10th percentile of")
    print("A0 episodes that went on to succeed), the share of those same episodes that would NOT raise an alarm:")
    for v, n, c0, c1 in summary:
        print(f"  {v:<16} A0 {c0:.2f} -> here {c1:.2f}   (n = {n}; 0.90 by construction for A0; registered P2 needs a move of 0.15)")
print("\nReading: |shift/sd| under about 0.3 means the scale barely moves at this query; above about 1 means an inherited")
print("threshold would be badly off. This is one query at the start of each episode, so treat it as a hint only.")
