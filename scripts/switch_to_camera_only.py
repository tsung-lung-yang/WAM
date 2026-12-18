"""Switch the main run to camera-shift only, keeping the camera rollouts already finished.

    1. stop the main run first (Ctrl+C in its window)
    2. python scripts/switch_to_camera_only.py
    3. python scripts/run_main.py

What it does: regenerates prereg/manifest.csv with all 30 initial states per task under camera shift
(the 150 camera rows of the current manifest are unchanged, 150 new camera rows replace the sensor-noise
rows), sets the run tag to "cam", copies finished camera rollouts of A0 into the new run folder,
writes the deviation entry, commits and pushes. Sensor-noise rollouts stay untouched in runs/main_A0.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import make_manifest as MM  # noqa: E402

RUNS = Path(os.path.expanduser("~/wam-accel-work/runs"))
cfg_path = REPO / "prereg" / "config.json"
cfg = json.loads(cfg_path.read_text())
if cfg["tag"] == "cam":
    sys.exit("already switched")
old_tag = cfg["tag"]

rows = MM.build("camera")
with open(REPO / "prereg" / "manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
ids = {r["rollout_id"] for r in rows}

src, dst = RUNS / f"{old_tag}_A0", RUNS / "cam_A0"
(dst / "arrays").mkdir(parents=True, exist_ok=True)
(dst / "videos").mkdir(parents=True, exist_ok=True)
kept, dropped = [], 0
for line in (src / "rollouts.jsonl").read_text().splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    if r["rollout_id"] in ids and r["perturbation"] == "camera":
        kept.append(line)
        for sub, ext in (("arrays", "npz"), ("videos", "mp4")):
            p = src / sub / f"{r['rollout_id']}__A0.{ext}"
            if p.exists():
                shutil.copy2(p, dst / sub / p.name)
    else:
        dropped += 1
(dst / "rollouts.jsonl").write_text("\n".join(kept) + ("\n" if kept else ""))

cfg["tag"] = "cam"
cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
with open(REPO / "logs" / "deviations.md", "a") as f:
    f.write(f"| {time.strftime('%Y-%m-%d %H:%M')} | Main run switched to camera shift only: all 30 initial states per task now get "
            f"the camera perturbation (0.165 m). {len(kept)} finished A0 camera rollouts carried over unchanged; {dropped} finished "
            f"sensor-noise rollouts are kept in runs/{old_tag}_A0 and used descriptively only. | Under sensor noise (std 100), A0 "
            f"success was decided by the task: see the per-task table recorded with this entry in the day report. With outcomes fixed "
            f"per task there are no success/failure pairs within a task, so that half of the data cannot test a monitor, and its "
            f"failures are expected to be the same in every setting, which would dilute a failure-type shift. Decided by the author "
            f"while only A0 was running; no accelerated rollout of the main manifest existed. | The verdict rule is unchanged. "
            f"Conclusions apply to one perturbation type instead of two. |\n")
subprocess.run(["git", "-C", str(REPO), "add", "prereg", "logs"], check=False)
subprocess.run(["git", "-C", str(REPO), "commit", "-q", "-m",
                "Deviation: main run switched to camera shift only; finished camera rollouts carried over"], check=False)
subprocess.run(["git", "-C", str(REPO), "push", "-q"], check=False, timeout=120)
print(f"switched: manifest has {len(rows)} camera rows; carried over {len(kept)} finished A0 rollouts to {dst}; "
      f"left {dropped} sensor-noise rollouts in {src}")
print("now run: python scripts/run_main.py")
