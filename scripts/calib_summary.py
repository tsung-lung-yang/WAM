"""Summarise the overnight perturbation calibration (A0 success rate per strength level).

    python scripts/calib_summary.py
Target (pre-registered): A0 success rate between 50% and 80%.
"""
import json
import os
from pathlib import Path

ROOT = Path(os.path.expanduser("~/wam-accel-work/runs"))
LEVELS = {"L1": (0.05, 20), "L2": (0.10, 40), "L3": (0.15, 60), "R2": (0.165, 120), "R1": (0.175, 100),
          "L4": (0.20, 80)}


def rate(rs):
    return f"{sum(r['success'] for r in rs):>3}/{len(rs):<3} {100 * sum(r['success'] for r in rs) / len(rs):5.1f}%" if rs else "   -/-       - "


print(f"{'level':<6}{'cam shift':>10}{'noise std':>10} | {'camera':^15} | {'sensor noise':^15} | {'all':^15} | err  s/ep  in 50-80%?")
for name, (cam, noise) in LEVELS.items():
    f = ROOT / f"calib_{name}" / "rollouts.jsonl"
    if not f.exists():
        print(f"{name:<6}{cam:>9.3f}m{noise:>10} | not started")
        continue
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    c = [r for r in rows if r["perturbation"] == "camera"]
    n = [r for r in rows if r["perturbation"] == "sensor_noise"]
    err = sum(r["error"] for r in rows)
    sec = sum(r["episode_seconds"] for r in rows) / len(rows)
    sr = sum(r["success"] for r in rows) / len(rows)
    flag = "YES" if 0.5 <= sr <= 0.8 else "no"
    done = "" if len(rows) == 50 else f"  (running or interrupted: {len(rows)}/50)"
    cam_ok = all(r.get("camera_applied", False) for r in c) if c else True
    print(f"{name:<6}{cam:>9.3f}m{noise:>10} | {rate(c)} | {rate(n)} | {rate(rows)} | {err:>3} {sec:>5.0f}  {flag}{done}"
          + ("" if cam_ok else "  WARNING: camera shift was not applied"))
print("\nEach level uses the same 50 episodes (25 camera, 25 sensor noise), none of them in the main manifest.")
print("With 25 episodes per cell, each percentage is uncertain by roughly +/- 20 points.")
