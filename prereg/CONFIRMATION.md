# Confirmation protocol (fixed 2026-12-21, before any confirmation episode was run)

Everything in the exploration runs (tag `cam`, 300 episodes per setting) was analysed with rules that changed along the
way (`logs/deviations.md`). This file fixes what is tested on new episodes. Changes after this commit are deviations.

## Data
- `prereg/confirm_manifest.csv`: LIBERO-10, the 20 initial states per task that the exploration manifest did not use,
  200 episodes, camera shift 0.165 m, new seed ranges. 50 of them (listed in `confirm_calibration_overlap.txt`) were
  touched when the shift magnitude was calibrated; all are used, and every result is also reported without them.
- Settings, 200 episodes each, two action samples per query: A0; 128 px; 1 step; 48 px; A0n (A0 with other sampling
  noise); 5-bit simulated quantization; caching (21 of 28 blocks reuse their previous-step output on denoising steps 2
  and 4). Order of running: as listed. No stopping rule, no interim decision. (5 bit and caching added 07:30 on
  12/21, before any confirmation episode existed.)
- Reset: `--reset-fix` level chosen by `scripts/run_confirm.py` stage 1 (pass = identical first observation across
  three run histories). If no level passes, level 2 is used and pairing is described as approximate.

## Frozen from the exploration runs (nothing is fitted on confirmation episodes)
- Signals and readouts as in `prereg/config.json`; probe (block 14, first T = 16 queries, PCA 16, L2 logistic) and all
  0.90 thresholds fitted on the fit split of exploration A0.
- 'changed' for a signal under a setting: |coverage difference to A0| >= 0.10 or detection lower than A0's by >= 0.10,
  both measured on the confirmation episodes with the frozen threshold.
- Label-free check: change of the overall alarm rate against A0, cut 0.07.
- Repair rule: untouched unless flagged by the check; flagged probe -> lower-half affine alignment (5th to 50th
  percentile); any other flagged signal -> full quantile alignment. Alignment uses the first 10 manifest rows of each
  task (100 episodes, outcomes not read); evaluation uses the other 100.
- Intervals: 95% bootstrap over episodes, paired by episode id, 2000 resamples, seed 0.

## Hypotheses
- H1 built-in value head transfers. For 128 px, 1 step, 48 px, 5 bit and caching, the coverage difference to A0 of the value signal
  (M-V) has a 95% interval inside [-0.10, +0.10]. Same statement reported for M-V2.
- H2 bolt-on monitors shift. (a) 128 px: probe coverage lower than A0's, interval excludes 0. (b) 48 px: probe and
  real-change (M-R) coverage lower by at least 0.15, intervals exclude 0. (c) 1 step: alarm rate of sample disagreement
  (M-A) below half of A0's.
- H3 success. 128 px and 1 step: success gap to A0 not larger in size than 5 points or than twice |A0n - A0|,
  whichever is larger. 48 px: lower by at least 5 points.
- H4 label-free check. Over the 30 cells (5 settings x 6 signals M-V, M-V2, M-I, M-P, M-A, M-R): no changed cell is
  left unflagged. Reported with it: number of flagged cells that did not change, and the 6 cells of A0n against A0
  (expected: none flagged, none changed).
- H5 repair. For every flagged cell, |coverage - coverage of A0| after the rule is smaller than before it; for every
  unflagged cell nothing is done. Detection after repair is reported against a threshold re-fitted with all labels of
  the alignment episodes (the ceiling), not against A0.

- Caching: no cell flagged and none changed. 5 bit: no directional claim beyond H1 and H4.
- Latency: mean seconds per query is recorded in every rollout; the speed table is read from these runs, no extra run.

## What counts as support
H1 and H4 are the claims of the paper; H2(a) is the main example. If H2(a) fails, 128 px is reported as 'no reliable
shift' and the example is 48 px only (success changed). Exploration numbers are never pooled with confirmation numbers.

## Second suite (fixed 2026-12-21 07:40, before any episode of it)
- LIBERO-Goal, same checkpoint, camera perturbation only. `prereg/suite2_manifest.csv`: 300 episodes (10 fit / 20 eval
  initial states per task). `prereg/suite2_calib_manifest.csv`: 60 other episodes, used only to choose the shift.
- Shift: chosen by `scripts/run_suite2.py` so that A0 succeeds in 50-75% of the calibration episodes (rule in that file);
  the suite is dropped if A0 without perturbation succeeds in less than 80% of them.
- Settings, 300 episodes each: A0, 128 px, 1 step, 48 px. No A0n here: run-to-run variation is taken from the
  confirmation set.
- Thresholds and probe are fitted on the fit split of this suite's A0 (same recipe as before); 'changed', the alarm-rate
  cut and the repair rule are the frozen ones. Evaluation on the eval split (200).
- Hypotheses: H1, H2 and H4 as above, on this suite's 18 cells. This is a replication on other tasks with a re-fitted
  monitor, not a transfer test of the LIBERO-10 thresholds.
- If the suite is dropped or the shift cannot be calibrated, the paper states results for one suite only.

## Combined monitor, version 1 (rule fixed 2026-12-21 09:15; no confirmation episode analysed yet)
- Designed on the exploration runs only by `scripts/design_monitor.py`: seven fixed candidates, one fixed selection
  rule, output frozen in `prereg/monitor_v1.json` (never overwritten). If the rule puts no candidate forward, the
  hypotheses below are void and the paper reports that combining did not beat the value readout on exploration.
- Reference to beat: the value-rise readout M-V2 (the stronger value readout on A0), with its own inherited threshold.
- On the confirmation set the monitor uses the frozen means, sds, weights and threshold. Components listed as
  repaired go through the frozen check-then-repair rule on the alignment episodes (first 10 manifest rows per task);
  all numbers are computed on the other 100 episodes. On the second suite everything is re-fitted on that suite's A0
  fit split by the same recipe, as for the other monitors.
- HM1 better discrimination: mean over the confirmation settings (A0 and the six others) of AUROC(monitor) minus
  AUROC(M-V2) is positive, 95% paired bootstrap interval excluding 0.
- HM2 the threshold transfers: for 128 px, 1 step and caching, the monitor's coverage difference to A0 has a 95%
  interval inside [-0.10, +0.10].
- HM3 more failures caught: at the inherited thresholds, detection(monitor) >= detection(M-V2) in at least 5 of the 6
  accelerated settings, while coverage(monitor) is not lower than coverage(M-V2) by more than 0.05 in any of them.
- Support = HM1 and HM2. If HM1 fails, the conclusion is that the built-in value readout is not improved by combining.
- This is version 1. Any later version is designed only on exploration data plus a written diagnosis of version 1's
  result, and is tested on the second suite, not on the confirmation set again.

## Clarifications (2026-12-21 20:20; written with scripts/confirm_analysis.py, before any monitor number of a confirmation episode was computed)
- Seen so far of the confirmation data: episode counts, success rates and seconds per episode (scripts/run_confirm.py
  --status), and one paired success comparison of 128 px against A0 at 94 episodes (below). No score, threshold,
  coverage, detection or AUROC.
- Episode sets. H1, H2, H3 and the 'changed' label of H4 use all 200 episodes. The label-free flag of H4 is computed on
  the alignment episodes (first 10 manifest rows per task), as it would be in use. H5 and everything about the combined
  monitor use alignment episodes for the label-free steps and the other 100 for every reported number.
- Reference for alignment and for the alarm-rate check: A0 on the same confirmation episodes.
- HM3 counts the six settings other than A0 (128 px, 1 step, 48 px, A0 with other noise, 5 bit, caching).
- Reading order. First the coverage of A0 on the confirmation episodes under the frozen thresholds. The exploration
  runs reused one environment per task (first observations depended on earlier episodes in 5 of 10 tasks); the
  confirmation runs rebuild the environment for every episode. If the built-in signals sit near 0.90 and the probe
  does not, the probe's scale moved with the reset procedure; this is reported and no rule is changed.
- Ablations of the combined monitor (descriptive, never used to change it): without the probe; probe not repaired;
  plus sample disagreement; plus real change; each component alone.
- The analysis script refuses to run before all seven settings have 200 episodes.

## Second suite: combined monitors (added 2026-12-22 11:00, before any second-suite episode)
- Known at this time from the confirmation set: the interim look of 12/22 00:16 (A0 and 128 px, all sections) and
  success rates. Known from the second suite: nothing.
- Analysis: `scripts/suite2_analysis.py`, one run after all four settings have 300 episodes. It refuses to run before
  version 2 is frozen and committed (`prereg/monitor_v2.json`) or its absence is (`prereg/no_monitor_v2.md`).
- Both versions are re-fitted on this suite's A0 fit split. Label-free steps use the accelerated fit-split episodes;
  every reported number is on the eval split (200).
- Same criteria for version 1 and version 2:
  S1 mean over the four settings of AUROC(monitor) - AUROC(M-V2) positive, 95% paired interval excluding 0;
  S2 coverage difference to A0 has a 95% interval inside [-0.10, +0.10] in 128 px, 1 step and 48 px;
  S3 in all three accelerated settings detection >= that of M-V2 and coverage at most 0.05 lower.
  Support for version 2 = S1 and S2. Version 1 is reported next to it whatever the outcome.
- Success on this suite is descriptive. H1, H2, H4 as registered on 12/21.

## Second suite: caching added (2026-12-22 14:05, before any second-suite episode)
- Settings are now A0, 1 step, caching (21 of 28 blocks reuse their previous-step output on denoising steps 2 and 4),
  128 px, 48 px, 300 episodes each, run in this order. Reason: of the settings planned so far only 1 step reduces compute.
- H1 and H4 include caching (H4: 24 cells). S1 is the mean over all five settings. S2 and S3 keep the three settings they
  were registered for; caching gets the same two checks as separate verdicts.

## Naming (2026-12-22 14:05)
- Efficient inference methods: fewer denoising steps, block caching (compute reduced; measured latency reported), and
  weight quantization (SIMULATED: rounding error only, neither memory nor latency reduced here).
- Input degradation: 128 px and 48 px. Images are shrunk and scaled back to their original size, so the number of visual
  tokens and the latency are unchanged. These settings are not acceleration and are not called that in the paper.

## Clean comparison: only episodes still running (added 2026-12-22 17:15)
- Reason: the registered readout at query T uses the last query of episodes that ended earlier, which favours successes
  (logs/deviations.md, 12/22). The registered analyses stay as they are and are reported.
- Known when this was written: the length check on the exploration runs; from the confirmation set the interim look of
  12/22 00:16 (A0 and 128 px, registered readout) and success rates; from the second suite nothing, no episode exists.
- Analysis: `scripts/clean_analysis.py`. At query H = T (median length of successful A0 fit episodes) only running episodes
  and their first H queries enter the fit, the label-free steps and the evaluation. 3T/4 and T/2 are reported as well.
  Same signals, same equal-weight mean, same check and repair as WAM-Guard v1 and v2; means, sds, probe and thresholds
  are re-fitted on the running episodes of the A0 fit split (confirmation set: exploration A0; second suite: its own A0).
- C1 mean over settings of AUROC(monitor) - AUROC(s): 95% paired interval above 0 for EVERY s in V, V2, I, P.
- C2 the same for detection at the inherited 0.90 thresholds, and mean coverage at most 0.05 below that of any s.
- Both over all settings and over the efficient methods alone. The claim 'better than the strongest single monitor' is
  made only if C1 holds over all settings on the second suite. On the confirmation set C1 and C2 are reported as added
  after registration. If C1 fails against some s, the paper names that s.

## Clean comparison: C3 and mechanism predictions (added 2026-12-22 17:21)
- Known when written: the exploration output of `scripts/clean_analysis.py`. Not known: any clean number of the
  confirmation set; anything about the second suite.
- C3 detection with every monitor set to 10% false alarms among the running successes of each setting: WAM-Guard minus s has
  a 95% paired interval above 0 for every s in V, V2, I, P. Reported next to C2, which is unchanged and failed on exploration.
- M1 largest |rank correlation| between two of V2, I, P, within successes or within failures, below 0.40.
  M2 observed d' of the sum between 0.85 and 1.15 times the value for independent errors.
  M3 at 10% false alarms, I detects more drops and collisions than P (a), P more failed grasps, stalls and placements than I (b).
  M4 leaving out I, and leaving out P, lowers the AUROC of the sum. No prediction for V2.
  Judged separately for A0 and for the efficient methods; intervals resample whole episodes.

## Clean comparison: secondary evaluation on all 200 confirmation episodes (added 2026-12-22 17:42)
- Reason: the evaluation half has 100 episodes per setting, about 70 still running at query 16, half of the exploration
  runs. With the exploration effect sizes C1 would hold only about half of the time. Written before any clean number of
  the confirmation set exists.
- `--set conf` (evaluation half) stays the main result. `--set conf --all200` evaluates the same rules on all 200 episodes.
  Nothing is fitted on them; the label-free check and realignment use the first 10 episodes per task, never their outcomes,
  but those episodes are then also evaluated. Both results are reported, whichever way they come out.

## Early look at the label-free half (2026-12-22 20:00)
- `--set conf --peek`: 100 label-free episodes, five finished settings. Not a test. Reason and consequences: logs/deviations.md.
  The rules above and the main analysis on the evaluation half are unchanged.
