"""Print progress and headline numbers for a run.

    python scripts/status.py                 # run tag "dev"
    python scripts/status.py --tag main
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="dev")
ap.add_argument("--out-root", default=os.path.expanduser("~/wam-accel-work/runs"))
a = ap.parse_args()

path = Path(a.out_root) / a.tag / "rollouts.jsonl"
if not path.exists():
    raise SystemExit(f"no results yet: {path}")
rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
by = defaultdict(list)
for r in rows:
    by[r["setting"]].append(r)


def m(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


print(f"run: {path.parent}   rollouts: {len(rows)}")
print(f"{'set':<4}{'n':>5}{'succ':>6}{'rate':>7}{'fail':>6}{'err':>5}{'s/ep':>7}{'s/query':>9}{'memGiB':>8}"
      f"{'value(S)':>10}{'value(F)':>10}{'MD(S)':>8}{'MD(F)':>8}{'feat':>6}")
for s in sorted(by):
    rs = by[s]
    succ = [r for r in rs if r["success"]]
    fail = [r for r in rs if not r["success"]]
    print(f"{s:<4}{len(rs):>5}{len(succ):>6}{len(succ) / len(rs):>7.2f}{len(fail):>6}"
          f"{sum(r['error'] for r in rs):>5}{m([r['episode_seconds'] for r in rs]):>7.0f}"
          f"{m([r['latency_s_per_query'] for r in rs]):>9.2f}{max(r['peak_mem_gib'] for r in rs):>8.2f}"
          f"{m([m(r['chunk_value']) for r in succ]):>10.3f}{m([m(r['chunk_value']) for r in fail]):>10.3f}"
          f"{m([m(r['chunk_md']) for r in succ]):>8.3f}{m([m(r['chunk_md']) for r in fail]):>8.3f}"
          f"{sum(r['has_features'] for r in rs):>6}")
print("\nvalue/MD columns: mean over chunks, then over successful (S) or failed (F) rollouts.")
print("feat: rollouts with probe features recorded. err: rollouts that raised an exception.")
last = rows[-1]
print(f"last finished: {last['rollout_id']} {last['setting']} at {last['finished_at']}")
g = last.get("goal", {})
print(f"goal info recorded: {'goal_state' in g}  {g.get('goal_error', '')}")
