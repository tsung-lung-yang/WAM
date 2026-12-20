"""Confirmation manifest: for each LIBERO-10 task, the initial states that prereg/manifest.csv did not use.

50 initial states per task, 30 used in the exploration runs -> 20 per task, 200 episodes, camera perturbation only.
Seeds are in ranges not used before. All rows have split 'eval': thresholds, probe and rules come frozen from the
exploration runs; nothing is fitted on these episodes. Column 'split' is kept so the runner and scripts need no change.
Initial states that the calibration of the camera shift touched (prereg/calibration_manifest.csv) are kept and listed
in prereg/confirm_calibration_overlap.txt for a sensitivity analysis without them.

    python scripts/make_confirm_manifest.py
"""
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
N_INIT = 50
used, calib = {}, set()
for r in csv.DictReader(open(REPO / "prereg" / "manifest.csv")):
    used.setdefault(int(r["task_id"]), set()).add(int(r["init_state_id"]))
for r in csv.DictReader(open(REPO / "prereg" / "calibration_manifest.csv")):
    calib.add((int(r["task_id"]), int(r["init_state_id"])))
rows, overlap = [], []
for task in sorted(used):
    for s in [i for i in range(N_INIT) if i not in used[task]]:
        rid = f"t{task:02d}_camera_s{s:02d}"
        rows.append(dict(rollout_id=rid, task_id=task, perturbation="camera", init_state_id=s,
                         env_seed=300000 + 100 * task + s, noise_seed=9_000_000 + 1000 * task + s, split="eval"))
        if (task, s) in calib:
            overlap.append(rid)
out = REPO / "prereg" / "confirm_manifest.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
(REPO / "prereg" / "confirm_calibration_overlap.txt").write_text("\n".join(overlap) + "\n")
per = {}
for r in rows:
    per[r["task_id"]] = per.get(r["task_id"], 0) + 1
print(f"{len(rows)} rows -> {out}; per task {sorted(set(per.values()))}; {len(overlap)} also touched by the shift calibration")
