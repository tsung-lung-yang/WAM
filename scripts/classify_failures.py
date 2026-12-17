"""Classify every failed rollout of a run and print the failure-type distribution. CPU only.

    python scripts/classify_failures.py --tag calib_L4
Writes <run>/failures.json (rollout_id__setting -> type and features).
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wamaudit.failures import classify_failure, extract_features  # noqa: E402
from wamaudit.metrics import FAILURE_TYPES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="calib_L4")
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
root = Path(os.path.expanduser("~/wam-accel-work/runs")) / a.tag
rows = [json.loads(l) for l in (root / "rollouts.jsonl").read_text().splitlines() if l.strip()]
out, counts = {}, defaultdict(Counter)
for r in rows:
    if r["success"]:
        continue
    key = f"{r['rollout_id']}__{r['setting']}"
    try:
        z = np.load(root / "arrays" / f"{key}.npz")
        f = extract_features(r["goal"], z)
    except Exception as e:
        f = {"has_state": False, "error": str(e)}
    t = classify_failure(f)
    out[key] = {"failure_type": t, "features": f}
    counts[r["setting"]][t] += 1
    if not a.quiet:
        print(f"{key:<34}{t:<14} done {f.get('n_subgoals_done', '?')}/{f.get('n_subgoals', '?')} "
              f"target={f.get('target')} held={f.get('target_ever_held')} "
              f"near_closes={f.get('close_attempts_near_target')} min_dist={f.get('min_ee_target_dist_m', float('nan')):.2f} "
              f"knock={f.get('max_nontarget_disp_m', 0):.2f} last100={f.get('last100_ee_path_m', float('nan')):.3f}")
(root / "failures.json").write_text(json.dumps(out, indent=1, default=float))
print(f"\nfailure types in {a.tag}:")
print(f"{'setting':<8}" + "".join(f"{t:>15}" for t in FAILURE_TYPES) + f"{'total':>8}")
for s in sorted(counts):
    print(f"{s:<8}" + "".join(f"{counts[s][t]:>15}" for t in FAILURE_TYPES) + f"{sum(counts[s].values()):>8}")
print(f"written: {root / 'failures.json'}")
