"""Automatic failure-type classification from recorded rollouts.

Rules and priority order: prereg/failure_rules.md. Everything is computed from what the
runner records (object positions, object-to-gripper offsets, gripper command, end-effector
path, goal predicates with their final truth values); no contact forces are available, so
"held" is a kinematic proxy.
"""
import numpy as np

HELD_LIFT_M = 0.02        # object raised at least this far above its initial height
HELD_DIST_M = 0.15        # default: object centre within this distance of the end effector
HELD_MIN_STEPS = 10       # held for at least this many steps to count as picked up
NEAR_M = 0.12             # default: gripper closure counts as a grasp attempt within this distance
DISTURB_M = 0.05          # a non-target object displaced by more than this was knocked
STALL_PATH_M = 0.01       # end-effector path over the last 100 steps below this is a stall
APPROACH_M = 0.08         # never coming this close to the target is "did not approach"
REL = "_to_robot0_eef_pos"

# Per-object distances (metres), measured on successful A0 calibration rollouts
# (scripts/grasp_distance.py, calib_L1..L4, 2026-12-18): centre-to-gripper distance at the
# grasp closure and while carried. Thresholds = observed maximum + 0.03, floor 0.08.
#   object: (near, held)
OBJECT_DIST = {
    "akita_black_bowl_1": (0.12, 0.10), "alphabet_soup_1": (0.08, 0.08), "black_book_1": (0.18, 0.17),
    "butter_1": (0.08, 0.08), "chocolate_pudding_1": (0.08, 0.08), "cream_cheese_1": (0.08, 0.08),
    "moka_pot_1": (0.14, 0.13), "moka_pot_2": (0.14, 0.25), "porcelain_mug_1": (0.16, 0.15),
    "tomato_sauce_1": (0.08, 0.08), "white_yellow_mug_1": (0.15, 0.14),
}


def near_m(obj):
    return OBJECT_DIST.get(obj, (NEAR_M, HELD_DIST_M))[0]


def held_m(obj):
    return OBJECT_DIST.get(obj, (NEAR_M, HELD_DIST_M))[1]


def extract_features(goal, arrays):
    """goal: dict from rollouts.jsonl; arrays: mapping with obj_names, obj_pos, gripper_cmd, eef_pos."""
    names = [str(n) for n in arrays["obj_names"]]
    pos = np.asarray(arrays["obj_pos"], dtype=np.float32)
    cmd = np.asarray(arrays["gripper_cmd"], dtype=np.float32)
    eef = np.asarray(arrays["eef_pos"], dtype=np.float32)
    f = dict(has_state=bool(pos.ndim == 3 and len(pos) > 1 and len(cmd) == len(pos)))
    if not f["has_state"]:
        return f
    abs_i = {n[:-4]: i for i, n in enumerate(names) if n.endswith("_pos") and not n.endswith(REL)}
    rel_i = {n[:-len(REL)]: i for i, n in enumerate(names) if n.endswith(REL)}
    preds = goal.get("goal_state", [])
    sat = goal.get("goal_satisfied", [False] * len(preds))
    unsat = [p for p, s in zip(preds, sat) if not s]
    goal_objs = {p[1] for p in preds if len(p) >= 2}
    movable_targets = [p[1] for p in unsat if len(p) >= 2 and p[1] in abs_i]
    closed = cmd > 0
    close_edges = np.flatnonzero(np.diff(closed.astype(np.int8)) == 1) + 1

    def held_mask(obj):
        lift = pos[:, abs_i[obj], 2] - pos[0, abs_i[obj], 2]
        dist = np.linalg.norm(pos[:, rel_i[obj]], axis=1) if obj in rel_i else np.zeros(len(pos))
        return (lift >= HELD_LIFT_M) & (dist <= held_m(obj)) & closed

    f["n_subgoals"] = len(preds)
    f["n_subgoals_done"] = int(sum(bool(s) for s in sat))
    f["articulated_only"] = bool(unsat) and not movable_targets
    f["last100_ee_path_m"] = float(np.linalg.norm(np.diff(eef[-100:], axis=0), axis=1).sum())

    # non-goal objects: picked up (wrong object) or knocked (collision)
    f["wrong_object_held_steps"], f["max_nontarget_disp_m"] = 0, 0.0
    for obj, i in abs_i.items():
        if obj in goal_objs:
            continue
        held = int(held_mask(obj).sum())
        disp = float(np.linalg.norm(pos[-1, i] - pos[0, i]))
        f["wrong_object_held_steps"] = max(f["wrong_object_held_steps"], held)
        if held < HELD_MIN_STEPS:
            f["max_nontarget_disp_m"] = max(f["max_nontarget_disp_m"], disp)

    # first unfinished sub-goal with a movable target
    f["target"] = movable_targets[0] if movable_targets else None
    f["approach_m"] = near_m(f["target"]) if f["target"] else NEAR_M
    f.update(target_ever_held=False, target_held_at_end=False, released_while_closed=False,
             close_attempts_near_target=0, min_ee_target_dist_m=float("nan"))
    if f["target"]:
        t = f["target"]
        held = held_mask(t)
        dist = np.linalg.norm(pos[:, rel_i[t]], axis=1) if t in rel_i else np.full(len(pos), np.nan)
        f["min_ee_target_dist_m"] = float(np.nanmin(dist))
        f["close_attempts_near_target"] = int(sum(dist[e] <= near_m(t) for e in close_edges)) if t in rel_i else 0
        f["target_ever_held"] = bool(held.sum() >= HELD_MIN_STEPS)
        if f["target_ever_held"]:
            last = int(np.flatnonzero(held)[-1])
            f["target_held_at_end"] = bool(last >= len(held) - 2)
            if not f["target_held_at_end"]:
                # gripper still commanded closed just after the object left the hand => it slipped
                f["released_while_closed"] = bool(closed[min(last + 1, len(closed) - 1)])
    return f


def classify_failure(f):
    if not f.get("has_state", False):
        return "other"
    if f["wrong_object_held_steps"] >= HELD_MIN_STEPS:
        return "wrong_object"
    if f["target_ever_held"] and not f["target_held_at_end"] and f["released_while_closed"]:
        return "drop"
    if f["target"] and not f["target_ever_held"] and f["close_attempts_near_target"] >= 1:
        return "grasp_fail"
    if f["max_nontarget_disp_m"] > DISTURB_M:
        return "collision"
    if f["target_ever_held"] and not f["target_held_at_end"]:
        return "placement"
    never_approached = bool(f["target"]) and not f["target_ever_held"] and not (f["min_ee_target_dist_m"] <= f["approach_m"])
    if f["last100_ee_path_m"] < STALL_PATH_M or never_approached:
        return "timeout_stall"
    return "other"
