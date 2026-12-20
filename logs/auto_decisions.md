# Automatic decisions

| Time | Stage | Rule | Outcome |
|---|---|---|---|
| 2026-12-18 22:02 | A0 monitors | a signal counts for P2 only if its own AUROC on A0 eval is >= 0.65 | M-V 0.836, M-V2 0.849, M-D 0.528, M-I 0.822, M-P 0.770, M-A 0.775, M-R 0.839: eligible = ['M-V', 'M-V2', 'M-I', 'M-P'] |
| 2026-12-18 22:08 | A4 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 6 of 28 transformer blocks bypassed: ratio 34.369 on 60 observations: pass |
| 2026-12-18 22:14 | A4 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 4 of 28 transformer blocks bypassed: ratio 8.242 on 60 observations: pass |
| 2026-12-18 22:21 | A4 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 2 of 28 transformer blocks bypassed: ratio 5.658 on 60 observations: pass |
| 2026-12-18 22:21 | A4 selection | options whose first-query action change exceeds 20 x A0's sampling spread are treated as broken and excluded | excluded: 6 of 28 transformer blocks bypassed (ratio 34.4) |
| 2026-12-18 22:21 | A4 selection | run the most disruptive remaining option; the milder one only if the first is abandoned at the early screen | order: 4 of 28 transformer blocks bypassed (ratio 8.24) -> 2 of 28 transformer blocks bypassed (ratio 5.66) |
| 2026-12-19 00:14 | A1 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 1 denoising step(s): ratio 1.260 on 60 observations: pass |
| 2026-12-19 00:20 | A1 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 3 denoising step(s): ratio 0.758 on 60 observations: pass |
| 2026-12-19 06:56 | A1 | P0: success rate within 3 points of A0 | 1 denoising step(s): gap -4.0 points: does not hold |
| 2026-12-19 07:08 | A2 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 8-bit simulated quantization: ratio 0.852 on 60 observations: pass |
| 2026-12-19 07:14 | A2 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 6-bit simulated quantization: ratio 1.317 on 60 observations: pass |
| 2026-12-19 07:20 | A2 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 5-bit simulated quantization: ratio 4.208 on 60 observations: pass |
| 2026-12-19 07:25 | A2 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 4-bit simulated quantization: ratio 37.587 on 60 observations: pass |
| 2026-12-19 07:25 | A2 selection | options whose first-query action change exceeds 20 x A0's sampling spread are treated as broken and excluded | excluded: 4-bit simulated quantization (ratio 37.6) |
| 2026-12-19 07:25 | A2 selection | run the most disruptive remaining option; the milder one only if the first is abandoned at the early screen | order: 5-bit simulated quantization (ratio 4.21) -> 6-bit simulated quantization (ratio 1.32) |
| 2026-12-19 17:05 | A2 | P0: success rate within 3 points of A0 | 5-bit simulated quantization: gap -7.0 points: does not hold |
| 2026-12-19 17:11 | A5 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | camera images reduced to 48 px per side: ratio 4.549 on 60 observations: pass |
| 2026-12-19 17:16 | A5 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | camera images reduced to 64 px per side: ratio 3.843 on 60 observations: pass |
| 2026-12-19 17:22 | A5 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | camera images reduced to 96 px per side: ratio 3.316 on 60 observations: pass |
| 2026-12-19 17:28 | A5 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | camera images reduced to 128 px per side: ratio 3.141 on 60 observations: pass |
| 2026-12-19 17:28 | A5 selection | run the most disruptive remaining option; the milder one only if the first is abandoned at the early screen | order: camera images reduced to 48 px per side (ratio 4.55) -> camera images reduced to 64 px per side (ratio 3.84) |
| 2026-12-20 03:49 | A5 | P0: success rate within 3 points of A0 | camera images reduced to 48 px per side: gap -14.7 points: does not hold |
| 2026-12-20 11:44 | A1 | P0: success rate within 3 points of A0 | 3 denoising step(s): gap -2.0 points: holds |
| 2026-12-20 11:44 | A8 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | camera images reduced to 128 px per side (second, milder strength): ratio 3.141 on 60 observations: pass |
| 2026-12-20 21:32 | A8 | P0: success rate within 3 points of A0 | camera images reduced to 128 px per side (second, milder strength): gap -1.3 points: holds |
| 2026-12-20 21:46 | A7 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 21 of 28 blocks reuse their previous-step output on 2 of 5 denoising steps: ratio 0.755 on 60 observations: pass |
| 2026-12-20 21:59 | A7 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 14 of 28 blocks reuse their previous-step output on 2 of 5 denoising steps: ratio 0.756 on 60 observations: pass |
| 2026-12-20 22:12 | A7 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 7 of 28 blocks reuse their previous-step output on 2 of 5 denoising steps: ratio 0.755 on 60 observations: pass |
| 2026-12-20 22:12 | A7 selection | run the most disruptive remaining option; the milder one only if the first is abandoned at the early screen | order: 14 of 28 blocks reuse their previous-step output on 2 of 5 denoising steps (ratio 0.76) -> 21 of 28 blocks reuse their previous-step output on 2 of 5 denoising steps (ratio 0.75) |
| 2026-12-20 23:03 | A7 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 21 of 28 blocks reuse their previous-step output on denoising steps 2,4 of 0..4: ratio 1.457 on 60 observations: pass |
| 2026-12-20 23:10 | A7 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 14 of 28 blocks reuse their previous-step output on denoising steps 2,4 of 0..4: ratio 1.234 on 60 observations: pass |
| 2026-12-20 23:17 | A7 treatment check | action change vs A0 must exceed 10% of A0's own sampling spread | 7 of 28 blocks reuse their previous-step output on denoising steps 2,4 of 0..4: ratio 1.109 on 60 observations: pass |
| 2026-12-20 23:17 | A7 selection | run the most disruptive remaining option; the milder one only if the first is abandoned at the early screen | order: 21 of 28 blocks reuse their previous-step output on denoising steps 2,4 of 0..4 (ratio 1.46) -> 14 of 28 blocks reuse their previous-step output on denoising steps 2,4 of 0..4 (ratio 1.23) |
| 2026-12-21 07:46 | A7 | P0: success rate within 3 points of A0 | 21 of 28 blocks reuse their previous-step output on denoising steps 2,4 of 0..4: gap -3.0 points: holds |
| 2026-12-21 07:48 | final | decision rule (pre-registration section 3) | GO: at least one of P1/P2 holds with the treatment check passed |
