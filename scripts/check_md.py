"""Sanity check of the imagined-vs-real signal (M-D) and the value read-out. CPU only.

    python scripts/check_md.py --tag calib_L1

If the recorded prediction at chunk c really is the model's forecast of the observation at
chunk c+1, then it must be closer to that observation than to (a) the observation it was
conditioned on, and (b) an observation from another rollout. If not, the latent indices or
the time alignment in the runner are wrong and M-D has to be recomputed (raw latents are saved).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="calib_L1")
ap.add_argument("--max", type=int, default=30)
a = ap.parse_args()
root = Path(os.path.expanduser("~/wam-accel-work/runs")) / a.tag
rows = [json.loads(l) for l in (root / "rollouts.jsonl").read_text().splitlines() if l.strip()][: a.max]
rms = lambda x: float(np.sqrt(np.mean(x.astype(np.float32) ** 2)))
names = {0: "wrist", 1: "third-person"}
res = {k: {"next": [], "current": [], "other": [], "persist": []} for k in names}
prev = None
for r in rows:
    z = np.load(root / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")
    P, O = z["pred_latent"], z["obs_latent"]          # [C, 16, 2, 28, 28]
    if P.ndim != 5 or len(P) < 3:
        continue
    for cam in names:
        for c in range(len(P) - 1):
            res[cam]["next"].append(rms(P[c][:, cam] - O[c + 1][:, cam]))
            res[cam]["current"].append(rms(P[c][:, cam] - O[c][:, cam]))
            res[cam]["persist"].append(rms(O[c][:, cam] - O[c + 1][:, cam]))
            if prev is not None:
                res[cam]["other"].append(rms(P[c][:, cam] - prev[min(c + 1, len(prev) - 1)][:, cam]))
    prev = O
print(f"{a.tag}: {len(rows)} rollouts (A0). Mean RMS latent distance; lower = closer.\n")
print(f"{'camera':<14}{'pred vs NEXT obs':>18}{'pred vs CURRENT obs':>21}{'pred vs OTHER rollout':>23}{'current vs next obs':>21}")
for cam, n in names.items():
    m = {k: np.mean(v) if v else float('nan') for k, v in res[cam].items()}
    print(f"{n:<14}{m['next']:>18.3f}{m['current']:>21.3f}{m['other']:>23.3f}{m['persist']:>21.3f}")
print("\nExpected if the recording is right: column 1 clearly below columns 2 and 3.")
print("Column 4 is the 'nothing changes' baseline: a useful forecast should also beat it (column 1 < column 4).")
