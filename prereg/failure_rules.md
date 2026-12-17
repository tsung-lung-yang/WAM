# Failure-type rules (as implemented in `wamaudit/failures.py`)

Applied only to failed rollouts (LIBERO success predicate not reached within 520 steps). Exactly one
type per rollout; the first matching rule wins. Everything is computed from recorded kinematics;
there are no contact forces, so "held" is a proxy.

Definitions
- Target: the object of the first unsatisfied goal predicate that has a recorded position.
- Held: object at least 0.02 m above its initial height, its centre within the object's held distance of
  the end effector, and the gripper commanded closed. Picked up = held for at least 10 steps.
- Near and held distances are per object: the largest centre-to-gripper distance seen in successful A0
  calibration rollouts (at the grasp closure, and while carried) plus 0.03 m, floor 0.08 m.
  Unknown objects: near 0.12 m, held 0.15 m. Values are listed in `OBJECT_DIST`.

| Order | Type | Rule |
|---|---|---|
| 1 | `wrong_object` | An object that is not the first argument of any goal predicate was picked up |
| 2 | `drop` | The target was picked up, is no longer held at the end, and the gripper was still commanded closed when it left the hand |
| 3 | `grasp_fail` | The target was never picked up and the gripper closed at least once within the target's near distance |
| 4 | `collision` | A non-goal object that was not picked up ends more than 0.05 m from where it started |
| 5 | `placement` | The target was picked up and released with the gripper commanded open, but its predicate is unsatisfied |
| 6 | `timeout_stall` | End-effector path over the last 100 steps under 0.01 m, or the end effector never came within the target's near distance |
| 7 | `other` | None of the above (includes: still carrying the target at the step limit; only an articulated sub-goal left and the arm still moving) |

Human review: 20% of failed rollouts, stratified by setting x automatic type, labelled from video with the
setting hidden; report agreement and Cohen's kappa. Below 0.8 agreement, P1 is reported descriptively only.

Known limitation: sub-goals on articulated fixtures (drawer, stove knob, microwave door) have no recorded
position, so their failures can only fall into `collision`, `timeout_stall` or `other`.
