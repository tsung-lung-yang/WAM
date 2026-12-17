"""Automatic failure-type classification. Rules and priority: prereg/failure_rules.md.

`f` is the per-rollout `failure_features` dict computed from simulator state:
    nontarget_lifted_steps   max consecutive steps any non-target object was lifted
    target_ever_lifted       bool
    dropped_far_from_goal    bool: lost two-finger contact while gripper commanded closed, > 5 cm from goal
    close_attempts_near_target  int: gripper closures within 5 cm of target
    max_nontarget_disp_m     float
    max_arm_contact_force_n  float
    target_released          bool
    final_goal_dist_m        float
    last100_ee_path_m        float
    min_ee_target_dist_m     float
"""


def classify_failure(f):
    if f["nontarget_lifted_steps"] >= 10:
        return "wrong_object"
    if f["target_ever_lifted"] and f["dropped_far_from_goal"]:
        return "drop"
    if not f["target_ever_lifted"] and f["close_attempts_near_target"] >= 1:
        return "grasp_fail"
    if f["max_nontarget_disp_m"] > 0.05 or f["max_arm_contact_force_n"] > 50.0:
        return "collision"
    if f["target_ever_lifted"] and f["target_released"] and f["final_goal_dist_m"] <= 0.10:
        return "placement"
    if f["last100_ee_path_m"] < 0.01 or f["min_ee_target_dist_m"] > 0.05:
        return "timeout_stall"
    return "other"
