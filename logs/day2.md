# Day 2 report (2026-12-18)

## 1. Done
- [x] Pipeline smoke test: A0, A1, A2 all run end to end; no exceptions; probe features and goal info recorded.
- [x] Perturbation calibration round 1 on A0: 4 strength levels x 50 held-out episodes (overnight, 00:03-04:04).
- [ ] Calibration round 2 (refine camera and noise separately).
- [ ] Freeze perturbation strengths in the pre-registration.

## 2. Key numbers

Smoke test (no failures occurred, so nothing here speaks to monitor quality):

| Setting | n | Success | s/episode | s/query | Peak torch memory |
|---|---|---|---|---|---|
| A0 (5 steps) | 5 | 5 | 73 | 1.98 | 4.77 GiB |
| A1 (1 step) | 3 | 3 | 54 | 1.21 | 4.77 GiB |
| A2 (8-bit simulated quantization, 5 steps) | 3 | 3 | 78 | 1.95 | 4.77 GiB |

A1 cuts query time by about 39%, not 80%: fixed costs (image encoding and decoding) dominate a query.

Calibration round 1, A0 success (25 episodes per cell, roughly +/- 20 points each):

| Level | Camera shift | Camera | Noise std | Sensor noise | All |
|---|---|---|---|---|---|
| L1 | 0.05 m | 24/25 (96%) | 20 | 25/25 (100%) | 49/50 (98%) |
| L2 | 0.10 m | 23/25 (92%) | 40 | 25/25 (100%) | 48/50 (96%) |
| L3 | 0.15 m | 19/25 (76%) | 60 | 24/25 (96%) | 43/50 (86%) |
| L4 | 0.20 m | 9/25 (36%) | 80 | 20/25 (80%) | 29/50 (58%) |

## 3. Stop-loss status
"No perturbation gives 50-80% A0 success": not triggered. L4 as a whole is at 58%, but it mixes
camera at 36% with noise at 80%, so the two perturbations need separate strengths.

## 4. Deviations
None (pre-registration not yet locked). Changes to the draft that the code already reflects:
in-house LIBERO-Plus-style perturbations, one extra action sample instead of four, simulated quantization.

## 5. Next
Round 2: camera 0.165 m and 0.175 m, noise std 100 and 120. Then pick one strength per perturbation
aiming at about 65% each, confirm, and freeze.
