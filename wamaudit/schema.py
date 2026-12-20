"""Rollout record format shared by every model loader.

One JSON object per line in `rollouts.jsonl` (rollout-level), plus one
`<rollout_id>__<setting>.npz` per rollout with per-chunk arrays so new monitor
signals can be computed offline without re-running the simulator.

JSONL fields
    rollout_id, setting (A0/A1/A2/A3), task_id, perturbation, init_state_id,
    env_seed, noise_seed, split (fit/eval), success (bool), n_steps, n_chunks,
    failure_type (str or null), failure_features (dict, see failures.py),
    scores {"M-V":..,"M-D":..,"M-P":..,"M-A":..}  rollout-level, higher = more failure-like,
    latency_ms_per_chunk, peak_mem_gib, git_commit, config_sha256

NPZ arrays (C = chunks)
    actions [C, H, A], states [C, S], value [C], pred_latent [C, ...],
    obs_latent [C, ...], features [C, D], action_var [C]
    plus video saved separately as <rollout_id>__<setting>.mp4
"""
import json
from pathlib import Path

SIGNALS = ["M-V", "M-V2", "M-D", "M-I", "M-P", "M-A", "M-R"]
BUILTIN = ["M-V", "M-V2", "M-D", "M-I"]      # read from the model's own outputs
VERDICT_CANDIDATES = BUILTIN + ["M-P"]  # M-A and M-R are controls
SETTINGS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"]
REQUIRED = ["rollout_id", "setting", "task_id", "perturbation", "init_state_id",
            "split", "success", "scores"]


def load_rollouts(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            raise ValueError(f"{r.get('rollout_id')}: missing {missing}")
        if r["setting"] not in SETTINGS or r["split"] not in ("fit", "eval"):
            raise ValueError(f"{r['rollout_id']}: bad setting/split")
        rows.append(r)
    keys = [(r["rollout_id"], r["setting"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (rollout_id, setting)")
    return rows
