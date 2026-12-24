# libero_object: automatic decisions

| time | stage | rule (fixed in prereg/NEW_SUITES.md) | outcome |
|---|---|---|---|
| 2026-12-24 15:50 | sanity | without perturbation A0 must succeed in at least 80% of 60 calibration episodes | success 1.000: pass |
| 2026-12-24 16:53 | calibration | A0 success within 0.50-0.75 on 60 calibration episodes | shift 0.165: success 0.950: outside |
| 2026-12-24 18:13 | calibration | A0 success within 0.50-0.75 on 60 calibration episodes | shift 0.247: success 0.700: accept |
| 2026-12-25 01:46 | A0 | 300 episodes (no stopping rule) | baseline: success 0.717, 84 s/episode |
| 2026-12-25 05:13 | A1_1step | 300 episodes (no stopping rule) | 1 denoising step: success 0.743, 41 s/episode |
