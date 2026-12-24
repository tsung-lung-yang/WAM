# 偏離紀錄

登記檔鎖定（`prereg-v1`）之後，任何偏離都在這裡新增一筆，不修改 `prereg/`。

| 日期 | 偏離內容 | 原因 | 對結論的影響 |
|---|---|---|---|
| 2026-12-18 12:10 | Added a descriptive, perturbation-stratified AUROC next to the registered pooled AUROC (interim snapshot now, final report later). No decision rule changed. | After 44 A0 rollouts, task 0 was 0/15 under sensor noise and 8/15 under camera shift. When failure rates differ this much between perturbation types, a pooled AUROC can be high because a signal separates the two types of perturbation, not because it separates success from failure. The registered gate was written on pooled AUROC before this was seen. | None on the verdict rule. Readers get both numbers; a signal that passes the pooled gate but not the stratified one will be flagged in the write-up. |
| 2026-12-18 14:21 | Main run switched to camera shift only: all 30 initial states per task now get the camera perturbation (0.165 m). 61 finished A0 camera rollouts carried over unchanged; 60 finished sensor-noise rollouts are kept in runs/main_A0 and used descriptively only. | Under sensor noise (std 100), A0 success was decided by the task: see the per-task table recorded with this entry in the day report. With outcomes fixed per task there are no success/failure pairs within a task, so that half of the data cannot test a monitor, and its failures are expected to be the same in every setting, which would dilute a failure-type shift. Decided by the author while only A0 was running; no accelerated rollout of the main manifest existed. | The verdict rule is unchanged. Conclusions apply to one perturbation type instead of two. |
| 2026-12-18 14:40 | A2 ladder extended from {8, 4} bits to {8, 6, 5, 4} bits with a selection rule: after the first-query treatment check on 60 observations, options whose action change exceeds 2.0 x A0's own seed-to-seed spread are excluded; of the rest, the most disruptive is run, with one milder fallback if P0 fails. Added an early screen for any accelerated option that still has a fallback: after its first 60 manifest episodes, it is abandoned if success is more than 15 points below A0 on the same episodes. | Rehearsal (6 episodes, first query, same observation and noise): 8-bit moved actions by 0.28 x the seed spread and left the imagined-change and value signals unchanged (ratio 1.00, rank correlation 1.00); 4-bit moved actions by 38.9 x and broke the policy. The registered ladder had nothing in between, so A2 would have been either a near-identity or a broken model. The rule uses only action change and success rate, never a P1 or P2 outcome. Decided while A0 was still running; no accelerated rollout of the main manifest existed. | The verdict rule is unchanged. A2 now means 'the strongest quantization that keeps the policy working', chosen by a stated rule, not a fixed bit-width. |
| 2026-12-18 14:40 | Recorded for transparency: at the first query, 1 denoising step changed the imagined-change signal by a factor 0.98 (shift of -0.07 A0 standard deviations, rank correlation 1.00, 6 episodes) and the value by +0.001. | Informal look requested by the author (`scripts/compare_imagination.py`). | None on the rules. It lowers the prior that A1 shifts thresholds; the registered test is unchanged and still decides. |

## 2026-12-18 17:58 — block skipping added as setting A4; option choice by ranked disruption

Made after lock (`prereg-v1`), before any accelerated rollout of the main run existed (A0 at 184/300).

Reason: a 6-episode first-query scout (`scripts/scout.sh`, tag `main_mini`) showed that the registered
accelerations barely change the policy. Action distance to A0 (A0's own seed spread 0.110): 1 step 0.106,
8-bit 0.031, 6-bit 0.140, 5-bit 0.577, 4-bit 4.27; block skipping 2/4/6/8 of 28: 0.688, 1.039, 4.17, 4.12.
Options near 4.2 are broken policies; 5-bit, skip 2 and skip 4 are the only ones in between.

Changes:
1. New setting A4 (bypass k of 28 transformer blocks, never the first/last 3 or block 14), options k in {6, 4, 2}.
2. For A2 and A4: options whose first-query action change exceeds 20 x A0's seed spread are excluded as broken;
   the most disruptive remaining option is run, the next milder one only if the first is abandoned at the
   60-episode early screen (more than 15 points below A0). This replaces the `a2_max_ratio: 2.0` rule.
   One full 300-rollout run per family; if P0 fails it is reported as "success rate changed".
3. Run order A4 -> A1 -> A2. A1 is unchanged from the registration.

Consequence for claims: A1 remains the only confirmatory accelerated setting. A2 (5-bit) and A4 were chosen
after seeing first-query behaviour (not outcomes) and are reported as exploratory, with this entry cited.

## 2026-12-19 00:06 — block skipping stopped; run order A1 -> A2 (author's decision)

State when decided: A4 (4 of 28 blocks bypassed) had 46 of its first 60 rollouts: 18/46 successes against 30/46 for
A0 on the same episodes (12 episodes succeed under A0 and fail under A4, none the other way). The early screen
(more than 15 points below A0 on the first 60) could no longer be passed. The author chose to stop the block-skipping
family here and run the registered setting (A1, step reduction) and quantization first. Block skipping is removed from the
run order (it is also the least common of the three in practice). Its finished rollouts (46 of the 4-block option, plus the
first-query checks) are kept and may be described, clearly marked as an incomplete exploratory arm. Nothing is deleted. Order has no role in any registered test.

## 2026-12-18 23:52 — hypothesis stated by the author before any phase-level data of an accelerated run was examined

"Under common accelerations (step reduction, quantization) the success rate stays about the same and the monitors look
unchanged on the whole-episode readout, but they are off in specific phases, in particular grasping (gripper closing
and early holding); whole-episode averages hide this." To be examined with scripts/phase_analysis.py (view 2: the
'closing' and 'holding' rows against 'reach'). Exploratory in this pilot; a confirmatory test needs new rollouts.
At the time of writing, phase_analysis.py had been run on synthetic data only.

## 2026-12-19 06:50 — reduced camera resolution added as setting A5 (author's request), run after A1 and A2

Reason: the author asked for further common accelerations to be queued after block skipping was stopped.
A5 shrinks both camera images to k x k pixels and scales them back before the model (k in {48, 64, 96, 128}),
a simulation of a cheaper visual input; like the simulated quantization it does not itself make inference faster.
Strength is chosen by the same rule as A2 (exclude options above 20 x A0's first-query seed spread, run the most
disruptive remaining one, fall back to the next milder one only if abandoned at the 60-episode screen).
Exploratory: added after A0 and most of A1 had been seen. Not run on the real model before this entry; the image
function and the pipeline flow were tested on synthetic data only.

Not added: a longer execution horizon (the policy already executes its whole 16-step chunk open loop, so there is
nothing to lengthen); caching (needs new code and validation).

## 2026-12-19 07:02 — registered A1 fallback (3 steps) not run (author's decision)

The registration says: if 1 step fails P0 (success rate more than 3 points from A0), run 3 steps. At 283 of 300
rollouts the 1-step gap was -3.2 points, on the boundary. The author chose not to spend about 7 GPU-hours on the
3-step option: its first-query action change is 0.76 x A0's own seed spread (60 observations), i.e. indistinguishable
from A0, and the 1-step monitors were already essentially unchanged. If the final 1-step gap exceeds 3 points, A1 is
reported as "P0 not met by 0.x points; P1/P2 shown descriptively", and the 3-step fallback as "not run".

## 2026-12-19 07:10 — correction: 1 step did not meet P0; the 3-step fallback is postponed, not dropped

Final A1 (1 step, 300 rollouts): success 0.603 against 0.643 for A0, gap -4.0 points, so P0 (3 points) does not
hold (decision logged 06:56). The registered rule then calls for the 3-step fallback. The pipeline was restarted at
07:02 with the configuration of the entry above (fallback removed) and therefore went on to A2. An earlier version
of this note said that P0 had held; that was wrong and was written before the final numbers were read.
The author asked for the fallback to be kept. The configuration is back to the registered [1, 3]; the 3-step run
is to be started after A2 (order has no role in any registered test). Until it has run, A1 is reported as
"1 step: success rate changed by -4.0 points; P1/P2 shown descriptively; 3-step fallback pending".

## 2026-12-19 19:55 — exploratory extension: more training-free accelerations, with predictions written first

Context. Registered result so far: no built-in signal meets P2 under 1 step or under simulated 5-bit quantization.
Seen in exploratory analysis of the same data (all post hoc, none a registered test):
(a) the two-sample action disagreement (M-A, registered as a control) loses its threshold under 1 step;
(b) the feature probe (M-P) loses its threshold under reduced camera resolution (45-62 episodes) and under
    4 bypassed blocks (47 episodes);
(c) failures added by 1 step / 5-bit are harder for every signal to separate, including the model-independent control;
(d) label-free quantile alignment lowers detection when the success rate has dropped.
Working rule suggested by (a)-(b): a monitor's threshold breaks when the acceleration changes the quantity that
monitor reads (sampling process -> sample disagreement; internal features -> probe); the value head's threshold
has held under everything tried.

What is queued (author's decision): finish reduced resolution (48 px); the registered 3-step fallback; step-to-step
block caching (new setting A7: 21/14/7 of 28 blocks reuse their previous-step residual on denoising steps 2 and 4,
our simplified implementation of residual/block caching, not any published code); block skipping (finish the
4-block screen, expected to be abandoned, then 2 blocks). Strength is chosen by the same ranked rule as before.
Block skipping returns because depth pruning is common in training-free VLA acceleration (e.g. EfficientVLA keeps
22 of 28 layers); the earlier note calling it uncommon was wrong.

Predictions, written before any of these runs has data (threshold = inherited 0.90 conformal threshold):
- 3 steps: M-A coverage rises (fewer alarms), by less than under 1 step; value, imagined change, probe unchanged;
  success within about 3 points of A0; 30-45 episodes flip outcome against A0 with no net direction.
- caching: probe threshold shifts if the first-query feature shift is clearly above its noise floor, otherwise not;
  value threshold unchanged; M-A shrinks slightly or not at all.
- 2 blocks skipped: probe threshold shifts, less than under 4 blocks; value threshold unchanged; M-A unchanged.
- reduced resolution at 300 episodes: probe coverage stays far below 0.90 (it was 0.29 on eval episodes at 62);
  value threshold unchanged.
The first-query scout now also prints the feature shift; cached-setting checks draw two samples per query.
Untested on the real model at the time of writing: A7 (logic tested on a numerical stand-in only), A6.

## 2026-12-19 22:40 — the generic feature shift does not predict probe failure; replaced by the probe-score shift

First use of the scout's feature column on existing checks (60 first queries each): RMS feature shift 0.88 (1 step),
1.09 (5 bit), 1.07 (48 px), 1.25 (4 blocks), 0.78 (2 blocks). The probe's threshold held under 1 step and 5 bit and
broke under 48 px and 4 blocks, so this number does not separate the two groups. Consequences, recorded before any
caching data exists:
- the working rule "internal features changed -> probe breaks" is too coarse as stated: features move about as
  much under 5 bit as under 48 px, yet only the latter breaks the probe. What matters must be the direction of
  the change relative to what the probe uses.
- the caching prediction of 19:55 was conditioned on this feature shift and is therefore uninformative. It is
  replaced by: the probe's threshold shifts under caching if the first-query shift of the probe's own score is
  at least 0.5 A0 sd in absolute value, and not otherwise. The same criterion is to be read off for 2 blocks.
  (0.5 is chosen blind: the probe-score column had not been computed on any run when this was written.)
Interim reduced-resolution result (143 of 300 episodes, 5 tasks): probe coverage 0.306 against 0.866 on eval
episodes, value-head coverage 1.000 against 0.970 - in line with the 19:55 prediction so far. Also seen: the
real-change control (computed from the degraded images) loses its threshold too (coverage 0.714 against 0.925).

## 2026-12-19 22:45 — first-query probe-score shift on existing checks; analysis of why the probe breaks

Probe-score shift at the first query (60 episodes): 1 step -0.39, 5 bit -0.70, 4 blocks -0.53, 48 px +1.22
(64 px +1.12, 96 px +0.80, 128 px +0.68). Against full-episode outcomes the 0.5 criterion written at 22:40 gives:
48 px correct; 1 step correct; 5 bit wrong (predicts a shift, none seen); 4 blocks right in size, wrong in sign.
The criterion stays as written for caching and 2 blocks, with this record of how it does on the four known cases.
scripts/probe_why.py added: decomposes the full-window feature movement into its size, its part along the probe's
weight vector, and the probe-score shift among episodes that succeed under both settings. Not yet run on real data.

## 2026-12-19 22:50 — second, milder resolution (128 px) queued after the 3-step run (author's decision)

Reason: every acceleration run so far lowered the success rate (4 to 25 points), so a label-free score shift cannot yet
be told apart from "more episodes fail". 128 px had the smallest first-query action change of the resolution options
(2.8 x A0's seed spread) and a value-head shift of +0.04, with a first-query probe-score shift of +0.68.
Prediction written before any 128 px rollout exists: success within about 5 points of A0; value-head threshold
unchanged; probe coverage clearly below A0's (a drop of at least 0.15); if so, this is the first case of
"success about the same, one monitor's threshold gone". The first-query probe shift was right on only two of four
known cases, so this prediction is held with low confidence.
Order is now: 48 px -> 3 steps -> 128 px -> caching -> block skipping.

## 2026-12-19 22:55 — label-free transfer check on the 24 existing cells; second statistic fixed before new runs

scripts/transfer_check.py on 1 step, 5 bit, 48 px (153 episodes), 4 blocks (47): the label-free mean score shift
ranks the cells whose inherited threshold changed (|coverage change| >= 0.10 or detection drop >= 0.10) with
AUROC 0.882; the rule |shift| >= 0.5 gives 4 hits, 3 false flags, 3 misses, 14 correct rejections. The value head
is never flagged and never broke. Random subsets of 30 episodes give the same picture for the large shifts.
Misses include sample disagreement under 1 step: its score is heavy-tailed, so a mean shift in sd units is small
(-0.22) although every successful episode falls below the threshold.
Because of that, a second label-free statistic is added now and FIXED before any further run is analysed with it:
the change in the share of all episodes above the inherited threshold, flagged at |change| >= 0.07. The cut was
chosen after seeing these 24 cells (two worked by hand), so its performance on them is not evidence. The runs
still to come (48 px complete, 3 steps, 128 px, caching, 2 blocks) are the test set for both statistics.

## 2026-12-20 17:30 — outcomes of logged predictions, two corrections, and a repair comparison script (exploratory)

Prediction outcomes
- 3 steps (logged 12/19): success within noise (final -2.0, flips 17 lost / 13 gained, p 0.585): confirmed. Built-in thresholds
  unchanged: confirmed. Sample disagreement would show a graded version of the 1-step collapse: WRONG, no change
  (diversity ratio 0.98, no cell flagged, none changed).
- 128 px (logged 12/19 22:45), interim at 183 of 300 episodes: success within noise (+2.7): on track. Value threshold
  unchanged: on track. Probe coverage drops by at least 0.15: borderline (eval split -0.137, all episodes -0.150).
  Final verdict to be written when the run ends.

Corrections to earlier statements
- "1 step lowers success by 4 points": the 3-step run, which nobody expects to change behaviour, flips about 30 episodes (11%)
  and moves AUROCs by up to 0.05. The 1-step drop (28 lost / 16 gained, p 0.096) is not distinguishable from that floor.
- "Accelerations add failures that are quieter for the monitors": the same low AUROC on newly failed episodes appears under
  3 steps (0.69 vs 0.83 on persistent failures). Restated: episodes whose outcome flips between two runs are marginal and
  hard for every monitor, with or without acceleration; accelerations that lower success add more of them.

New script, scripts/repair.py (CPU only, exploratory, written after seeing all results to date)
- Motivation: ungated quantile alignment (P3) repaired the shifted monitors but lowered detection of monitors that were
  fine, and over-corrected when success dropped.
- Compares: none / full alignment / alignment gated by the alarm-rate statistic (cut 0.07, as fixed on 12/19) /
  lower-half affine alignment (5th to 50th percentiles) / gated lower-half / probe feature re-centring.
- Criteria fixed here before running on real data: 'ok' = coverage within 0.05 of A0's and detection not more than 0.05
  below A0's; 'harm' = worse than doing nothing by more than 0.05 on either.
- Not tuned on real data yet. Percentile range, gate cut and criteria are frozen as written; any later change is a deviation.
- Runs finishing after this entry (128 px final, caching, 2 blocks) are the untouched cells for this comparison.

## 2026-12-20 17:40 — repair.py: first real run, a defect in the 'harm' criterion, and a per-monitor rule frozen for later runs

First real run (1 step, 3 steps, 5 bit, 48 px, 128 px at 190 episodes): ok / harmed out of 30 cells: none 10/0, full 7/15,
gated 11/8, lower 7/16, g-lower 11/6; probe re-centring 2/3 of 5.
- Lower-half alignment FAILED as a general method: it destroys value-type signals when success drops (48 px value
  1.00/0.00, 5 bit value 1.00/0.10) and cannot repair sample disagreement under 1 step (1.00/0.01).
- It is the best option for the probe only (48 px: 0.85/0.59 vs A0 0.85/0.57; 128 px: 0.84/0.59 vs A0 0.89/0.59).
- The gate never fired on the value head (5 of 5 runs), so gating removes the harm to it.
- Defect in the criterion frozen at 17:30: 'harm' compared detection with the inherited threshold's detection, which is
  inflated when that threshold is too low (48 px probe 0.82). Cells that land on A0's numbers were counted as harmed.
  Added 'harmed (vs A0)': coverage error grows by > 0.05, or detection shortfall below A0 grows by > 0.05. Both reported.
- The 0.05 'ok' band is tighter than the noise floor (3 steps, nothing done: 3 of 6 ok). Kept as is; read against that row.
Rule frozen now, chosen AFTER seeing these five runs (so they cannot test it): leave a signal untouched unless its alarm
rate changed by >= 0.07; if flagged, probe -> lower-half alignment, any other signal -> full alignment.
Test cells: caching and 2-block skipping (untouched), then the confirmation runs.

## 2026-12-20 17:50 — scripts/repair2.py: noise-based bands, value-anchored alignment, label-cost curve (exploratory, frozen before any real run)

- Bands replace the fixed 0.05: largest |coverage difference| and largest detection shortfall of the 3-step run against A0
  under inherited thresholds (six signals), each floored at 0.03. The 3-step run is the reference and is not scored.
- Value-anchored alignment: keep episodes with value score <= the A0 fit-split median of the value score, in both the A0
  and the accelerated unlabeled fit-split sets; quantile-align the other four signals on those subsets. Not applied to the
  two value signals. Needs at least 15 episodes in each subset, otherwise nothing is done. 'g-anchor' adds the 0.07 gate.
  Stated expectation before running: more likely than not it does NOT fix the over-correction (the value head's AUROC is
  about 0.84, so the confident half is not purely successes).
- Label cost: 0.90 conformal threshold re-fitted on n = 10, 20, 30, 50, all labeled accelerated fit-split episodes, 200
  random draws, seed 0. Known in advance: the 0.90 conformal rule needs 9 successes to give a finite threshold, so n = 10
  will mostly return 'no alarm at all'; this is a property of the rule, not a finding.
- The cut (median), subset minimum (15), n values and draw count are frozen. The five runs seen so far informed the
  design; caching and 2-block skipping are the untouched cells.

## 2026-12-20 22:50 — 128 px final, caching checks are a null, order changed (block skipping before caching)

128 px, 300 episodes, against the predictions logged 12/19 22:45
- success within 5 points of A0: confirmed (-1.3; registered P0 holds).
- value threshold unchanged: confirmed (coverage 0.891 -> 0.921, alarm rate 0.210 -> 0.213).
- probe coverage drops by at least 0.15: NOT met, narrowly (0.870 -> 0.735, -0.135). The shift is real (alarm rate
  0.293 -> 0.433) but moderate; it must not be described as a broken threshold.
- alarm-rate statistic on this run: 6 of 6 cells right (probe flagged and changed; real change 0.233 -> 0.297, below the
  0.07 cut, coverage change -0.09, below the 0.10 'changed' cut).

Caching, first-query checks (21:46 to 22:12), against the criterion logged 12/19
- 21 / 14 / 7 blocks reused on denoising steps 1 and 3 of 0..4: action ratio 0.755 / 0.756 / 0.755, feature shift 0.02,
  probe-score shift +0.01 / +0.02 / +0.02. These equal the 3-step check (0.758, 0.01, +0.02), i.e. the floor for
  'nothing changed'. Number of cached blocks makes no difference.
- Reading: with this sampler the final denoising step determines the output (3 steps were already indistinguishable from
  5), so reuse confined to intermediate steps cannot show. By the logged criterion (|probe-score shift| >= 0.5) the
  prediction is 'no probe shift', and a 300-episode run would be a second noise-floor run.
- The selection rule picked 14 blocks on a tie in the third decimal; that choice carries no information.
- Not yet confirmed from the console: the self-check line with the reuse count (the checks did not exit, so it is > 0).

Change: order A5, A1, A8, A4, A7 (was ..., A7, A4), so the night goes to 2-block skipping instead of an expected null.
The caching run (11 episodes done) is kept on disk and resumes after block skipping unless replaced. To be decided
12/21: a caching variant that also reuses on the final step (--cache-steps, e.g. "2,4"), first-query check first.

Prediction logged before any run: 96 px. Success within 5 points of A0; same-outcome probe shift between 0.7 and 0.9;
probe coverage drops by at least 0.15. (First-query probe shift 48/64/96/128 px: +1.22, +1.12, +0.80, +0.68; the two
strengths with full runs gave +1.31 and +0.66.)

repair2.py, first real run (17:39): value-anchored alignment did not remove the over-correction (48 px real change
0.98/0.35, imagined 0.99/0.12): dropped. Re-fitting with all 100 labels gives 48 px detection 0.35 to 0.52 against A0's
0.43 to 0.60: part of the detection loss is discrimination, not threshold. The 'ok' criterion (match A0's numbers) is the
wrong yardstick for labeled re-fitting, whose target is 0.90 coverage; for confirmation the criterion is |coverage - 0.90|,
with detection compared against the all-labels re-fit. No further repair variants will be designed on these runs.

## 2026-12-20 22:55 — 96 px queued before block skipping (entry "A9"), exploratory

Reason: the three resolution strengths with first-query checks order monotonically and the two with full runs match the
check (+1.31 / +0.66 measured against +1.22 / +0.68). 128 px left success unchanged but its probe shift fell just short
of the 0.15 mark. 96 px has nearly the same first-query action change as 128 px (2.98 vs 2.82) and a larger probe shift
(+0.80), so it is the candidate for a clear 'success unchanged, bolt-on monitor shifted' case and a third dose point on
the same episodes. Block skipping is a control from a less common family and moves behind it.
Prediction: as logged at 22:50 (success within 5 points; same-outcome probe shift 0.7 to 0.9; probe coverage down by at
least 0.15). Additional, logged now: value threshold unchanged (|coverage change| < 0.05); alarm-rate statistic flags the
probe and does not flag the value head.
Order: A5, A1, A8, A9, A4, A7. Run name A5_res96 (setting A5), same manifest and seeds.

## 2026-12-20 23:00 — caching first, with reuse on the final denoising step (user decision: neither 2-block skipping nor 96 px tonight)

- a7_steps "2,4" (was the default "1,3"): the selected blocks reuse their previous-step change on steps 2 and 4 of 0..4,
  so the final step is affected. Same number of block evaluations saved as before. Runs are named A7_c{k}s24 so the
  earlier checks and the 11 episodes of A7_c14 (steps 1,3) are kept apart.
- Order: A5, A1, A8, A7, A9, A4. 96 px and block skipping stay behind caching only so the GPU is not idle if caching
  ends early or every strength is excluded (ratio > 20); they can be stopped.
- Never run on the real model. Unverified assumption: one network call per denoising step (the self-check line prints the
  count; the reuse count must be 2 x number of cached blocks).
- Prediction (criterion as logged 12/19): the probe's threshold shifts iff the first-query probe-score |shift| >= 0.5.
  Guess before the check: reuse on the final step is visible (action ratio above the 0.76 floor) for 21 blocks; no
  guess about direction. Low confidence.

## 2026-12-20 23:00 — queue ends after caching (user decision)

Order: A5, A1, A8, A7. 96 px (A9) and block skipping (A4) are removed from the queue; their code paths, first-query
checks and the 47 episodes of 4-block skipping stay on disk. If every caching strength is excluded the pipeline stops.

## 2026-12-20 23:30 — caching with reuse on steps 2,4: checks passed; predictions before the 300-episode run (3 episodes done)

Self-check on the real model: 5 network calls per query; 42 / 28 / 14 block evaluations reused for 21 / 14 / 7 blocks,
as expected. The one-call-per-step assumption holds.
First-query checks (60 observations, two samples): action ratio 1.457 / 1.234 / 1.109 (floor 0.76), ordered by strength;
for 21 blocks: value +0.24 sd, imagined -0.13, sampling diversity -0.41, feature shift 0.43, probe score -0.05.
Selected: 21 blocks. The machine is running the Step 60 order (Step 61 was not pulled before the restart), so 96 px and
block skipping follow caching unless the run is stopped by hand.
Predictions for A7_c21s24:
- success within 5 points of A0 (action change is of the size of 1 step);
- probe: threshold unchanged (|first-query probe shift| 0.05 < 0.5, criterion of 12/19); alarm-rate change below 0.07;
- value head: threshold unchanged (|coverage change| < 0.05) despite the +0.24 sd first-query shift;
- sample disagreement: detection lower than A0's, in the direction of the 1-step collapse but weaker; alarm rate down.
  Low confidence whether it crosses the 0.07 cut.

## 2026-12-21 07:40 — confirmation protocol fixed; runner gets a reset fix; caching interim logged

- Caching (21 blocks, reuse on steps 2 and 4), 276 of 300 episodes, against the predictions of 12/20 23:30: success -1.8
  (flips 21 / 16, p 0.51); probe coverage 0.874 -> 0.882; value 0.886 -> 0.888; sample disagreement detection
  0.157 -> 0.111, alarm rate 0.101 -> 0.079. All four on track; no cell flagged, none changed (6 of 6 right).
  Not predicted: AUROC lower for disagreement (-0.132), value (-0.082), value rise (-0.077), real change (-0.070);
  37 flipped episodes (3 steps: 36), so possibly the marginal-episode effect again. Final numbers to follow.
- prereg/CONFIRMATION.md, prereg/confirm_manifest.csv (200 unused initial states), scripts/run_confirm.py.
- runner: --reset-fix (0 default = unchanged behaviour for the exploration tag; 1 = re-seed before every reset;
  2 = also a new environment per episode) and --noise-seed-offset. Neither has run on the real simulator yet.
- User decisions 12/21: no 96 px; minimal version = reset fix, confirmation, second task suite (calibration + main
  comparison). The second suite needs a --suite option in the runner, not written yet.
- The unpulled commit 'Step 63' (96 px queued) was dropped; history continues from Step 62.

## 2026-12-21 07:30 — confirmation set extended before its first episode (user decision)

5-bit simulated quantization and caching (21 blocks, steps 2 and 4) are run after A0n; H1 and H4 are extended to them in
prereg/CONFIRMATION.md. Speed table: read from the per-query latency already stored in every rollout, no separate run.
SteerQuant is not queued: it needs manual setup (clone, downloads, calibration) that has never been executed
(docs/steerquant_setup.md); calibration memory and time are unknown.

## 2026-12-21 07:35 — chaining

scripts/run_confirm.py starts scripts/run_suite2.py when the confirmation runs are done, if that file exists at that
moment. The second-suite stage is not written yet; it can be added by `git pull` while the confirmation runs are going.

## 2026-12-21 07:40 — second-suite stage written and chained

runner: --suite (default libero_10, unchanged). scripts/run_suite2.py: sanity run without perturbation, automatic shift
calibration (band 0.50-0.75 on 60 episodes, at most 6 shifts), then A0 / 128 px / 1 step / 48 px, 300 episodes each on
LIBERO-Goal. Control flow tested on synthetic outcomes only (four cases: accept at once, bisect up, bisect down, sanity
stop). Not verified on the simulator: that the checkpoint solves LIBERO-Goal, and the episode length there.

## 2026-12-21 09:15 — combined monitor, version 1: design script and hypotheses fixed before real data

scripts/design_monitor.py and the 'Combined monitor' section of prereg/CONFIRMATION.md. Candidates and the selection rule
were written from the diagnoses already logged, without running any of them on real data. Stated odds before running:
about 50% that a combination has higher AUROC than the value readout on confirmation, 25-35% that the gain is clear,
below 10% for a large gain. Tested on synthetic runs only (degenerate, control flow).

## 2026-12-21 20:20 — confirmation runs: reset fix outcome, combined monitor frozen, one interim look at success

- Reset fix (stage 1 of run_confirm.py). Level 1 (re-seed before every reset) FAILED: 9 of 29 first observations differ
  when the number of earlier resets differs (t03, t08, t09); 0 of 29 after full episodes. Level 2 (new environment per
  episode) passed: 0 of 29 and 0 of 29. Control with the old behaviour: 11 of 29 differ, in t02, t03, t05, t08, t09, the
  same five tasks as in the exploration runs. My explanation (random state consumed by earlier episodes) was only part
  of it: re-seeding repaired two tasks. All confirmation and second-suite runs use level 2; cost about 2 s per episode.
  The two 29-episode full runs (levels 1 and 2) gave the same success count, 17 of 29.
- Combined monitor v1 frozen at 09:13 (commit 782827a): B2P = mean of standardised value rise, imagined change and
  probe (probe through the check-then-repair rule). Exploration, eval split: AUROC 0.928 on A0 against 0.849 for the
  value-rise readout, mean gain +0.086 over seven settings; detection 0.61-0.69 against 0.43-0.53 at coverage
  0.86-0.94. The logistic candidate was the weakest combination. Selection and evaluation share the exploration data.
- Confirmation A0: 200 episodes, success 0.610 (exploration 0.643), 78 failures.
- Interim look, success only (no monitor quantity), 19:58: 128 px against A0 on the 94 episodes both had: 0.543 against
  0.649, 14 lost and 4 gained (two-sided sign test about 0.03); t03 alone 0.95 -> 0.65. Exploration had -1.3 points
  over 300 episodes with t03 at +13. Nothing was changed because of this look. H3 for 128 px is at risk.
- scripts/confirm_analysis.py written and run only on synthetic stand-ins.

## 2026-12-22 00:20 — confirmation: 128 px final success; first run of the analysis script (interim, crashed); fix

- 128 px, 200 confirmation episodes: success 0.500 against A0 0.610 (-11.0 points), 28 lost / 6 gained (two-sided sign
  test about 0.0003), lower or equal in 9 of 10 tasks. Exploration had -1.3 (21 / 22). H3 for 128 px will fail unless
  A0 with other sampling noise differs from A0 by more than 5.5 points. Cause of the discrepancy not identified
  (different initial states, reset procedure, or both); the drop also appears in tasks whose exploration pairing was clean.
- 00:14, user ran scripts/confirm_analysis.py --force with A0 and 128 px complete and 1 step at 14 episodes. The script
  intersected episodes over every started setting (14 episodes) and then crashed on the missing A0n run. Before the
  crash it printed section 0 (A0 coverage, detection and AUROC of six signals) on those 14 episodes, 7 successes and 7
  failures. These numbers carry no information at that size and were not used for anything.
- Fix: with --force, only complete settings are analysed, every setting-specific step is skipped when its setting is
  missing, and the verdict block is labelled as an interim look. Behaviour with all seven settings complete is unchanged.
- Nothing about the monitor, thresholds, hypotheses or the queue was changed.

## 2026-12-22 06:35 — second interim look at confirmation monitor numbers (00:16); success of 1 step; status of a possible version 2

- 00:16, scripts/confirm_analysis.py --force with A0 and 128 px complete (user decision; the protocol says the analysis
  runs once, at the end). Seen: all sections for these two settings. Main numbers: value coverage change +0.002 (M-V) and
  -0.016 (M-V2); probe -0.231 [-0.321, -0.137]; real change -0.131; H4 has two unflagged 'changed' cells (M-V and M-V2,
  detection lower by 0.14 with unchanged coverage); monitor v1 AUROC gain +0.070 [+0.014, +0.131] over two settings;
  HM2 at 128 px -0.135 [-0.231, -0.054], outside the +-0.10 band, so HM2 for 128 px will fail in the final analysis
  as well (same episodes); ablations for these two settings were printed too.
- Nothing was changed: monitor v1, thresholds, rules, hypotheses, queue. The registered analysis still runs once all seven
  settings are complete and is the one that is reported, together with the fact of this look.
- Consequence for a version 2. The idea 'drop the probe when the check flags it' was put forward after this look. It is
  therefore NOT independent of the confirmation data, even though the reason for it (built-in signals keep their scale)
  was logged before. Version 2 may be tested on the second suite only, and the paper must state when the idea arose.
- Success (no monitor quantity), 200 paired episodes: 1 step 0.555 against A0 0.610, -5.5 points, 18 lost / 7 gained
  (two-sided sign test 0.043). Exploration: -4.0, 28 / 16 (0.096). Same direction in both independent sets, so the
  12/20 statement 'not distinguishable from noise' should be read as 'not shown by that set alone'.
- 48 px interim at 55 episodes: 0.527 against 0.582, 8 lost / 5 gained.

## 2026-12-22 11:00 — version 2 draft and second-suite analysis written; two weaknesses found while writing

- wamaudit/combine.py (one implementation of v1 and v2), scripts/design_monitor_v2.py (draft: drop the probe when the check
  flags it; exploration runs only; --freeze needs the written diagnosis of v1), scripts/suite2_analysis.py. Run on
  synthetic stand-ins only.
- HM2 as registered has little power. Interval half-widths seen in the interim look imply that, with 100 evaluation
  episodes, even a monitor with no true shift would pass one setting only about 20-50% of the time and all three
  about 1-12% (normal approximation). HM2 failing is therefore weak evidence by itself; the 128 px result is not a power problem (its interval
  excludes 0). The rule is not changed. On the second suite (200 evaluation episodes) the same estimate for S2 is 63-92% per setting and 25-78% for all three.
- The probe's threshold is calibrated on the same A0 fit episodes the probe is trained on, so its scores there are
  optimistic. Likely reason why its A0 coverage is about 0.85 and not 0.90 in both sets (0.846 exploration, 0.861
  confirmation). Affects the base level for every setting, not the comparison between settings. Not changed.

## 2026-12-22 14:05 — latency table; reduced resolution is not an efficiency method; caching added to the second suite

- Median seconds per query on the confirmation runs (main sample only): A0 1.91, 1 step 1.23 (-36%), 128 px 1.96,
  48 px 1.95. A straight line through 5 and 1 steps gives about 0.17 s per step and 1.06 s independent of steps.
- Earlier text in this repository calls every setting an 'acceleration'. That was wrong for reduced resolution (scaled
  back up, same token count) and for 5 bit (simulated). Names fixed in prereg/CONFIRMATION.md. No data, threshold or
  hypothesis changes. Consequence for the reading: the probe's threshold shift is evidence about input changes, not
  about efficient inference.
- 48 px on the confirmation set: 0.495 against 0.610 (-11.5; exploration -14.7). At 140 episodes the gap was -17.1; the
  interim value overstated it. Success shows no dose-response between 128 and 48 px on this set (-11.0, -11.5).
- Second suite: caching added, efficient methods run first. The queue process reads scripts/run_suite2.py only when it
  starts it, so pulling this commit before the confirmation runs end is enough.

## 2026-12-22 16:00 — finished episodes in the readout at query 16; closest prior work

- Weakness found by reading wamaudit/monitors.py: T = 16 is the median length of successful A0 fit episodes, and an episode
  that ended earlier is read at its last query. So many successes are scored at the moment of completion, while failures
  run to the step limit. Part of every AUROC and detection rate reported so far may reflect 'already finished', not
  failure prediction. It affects all monitors (value readouts most directly), so its effect on WAM-Guard minus value rise can go either way.
- scripts/length_check.py measures it: only episodes still running at query H, only their first H queries, H = 4 to 16.
  Exploration runs only. Run so far on synthetic stand-ins only; no real result is known when this is written.
- The registered analysis of the confirmation set is not changed. If the clean comparison differs, it is reported next to
  the registered one, labelled as added later, and the second suite's analysis must fix the clean version before any
  second-suite monitor number is seen.
- Prior work. Yeung (CoRL 2026 EEAI workshop, full text read): a SmolVLA action-consistency monitor goes from 49% to 0%
  detection at 2 of 10 steps; re-tuning recovers 26%. Bysani (RoboPAD workshop, NeurIPS 2026): original text NOT read,
  known only through notes in Yeung's repository (open-loop replay, probe only, simulated int4/int8, AUC unchanged,
  coverage shifts, realignment repair). 'Monitors shift after efficiency changes' is therefore not a new claim here
  and is used as motivation only.

## 2026-12-22 17:15 — result of the length check (exploration runs); strongest single signal is not the value readout; Bysani read in full

- 37-48% of the successful evaluation episodes are over before query 16; 'still running at query 16' alone has AUROC
  0.68-0.74. So the earlier numbers were inflated, most of all for the value readouts (A0: M-V2 0.849 -> 0.784 at H = 16).
- With only running episodes, the unrepaired sum V2 + I + P against V2 at H = 16: AUROC gain +0.095 to +0.160 in all seven
  settings, every interval above 0; averaged over settings 0.735 -> 0.859, detection 0.41 -> 0.63, coverage 0.86 -> 0.92.
- The reference has to change. Among running episodes V2 is not the strongest single signal: averaged over settings,
  AUROC at H = 16 is V 0.708, V2 0.735, I 0.761, P 0.769; the best one differs by setting. Against the best single
  signal of each setting the gain is +0.040 to +0.104 at H = 16 and +0.043 to +0.080 at H = 12; about +0.02 at H = 8;
  at H = 4 imagined change alone is better (mean 0.694 against 0.670). Those comparisons have no intervals yet.
- The signals and the sum were chosen on these runs, so all of this is optimistic and none of it is a test.
- scripts/clean_analysis.py: clean comparison against every single signal, label-free repair included, and the
  explanation of why combining helps. Run so far on synthetic stand-ins only. Rules in prereg/CONFIRMATION.md.
- Bysani, full text read (the 16:00 entry relied on notes). SmolVLA, LIBERO-Spatial, 200 episodes, linear probe only,
  simulated 4/8-bit weights, activations from replayed trajectories. At one site and horizon AUC 0.766 -> 0.765 while
  coverage of failures goes 0.77 -> 0.41; over all 15 cells AUC moves by up to 0.19, so 'AUC unchanged' is not general.
  Repair: ridge map on paired activations (Duan 2606.15980). It also describes the episode-length leak (0.92 at
  termination) and evaluates at a fixed horizon on surviving episodes: cite it for the clean comparison used here.

## 2026-12-22 17:21 — first output of the clean comparison (exploration runs, H = 16)

- WAM-Guard v1 against every single signal, mean over the seven settings: AUROC +0.154 (V), +0.126 (V2), +0.100 (I),
  +0.093 (P), all intervals above 0; the same over the four efficient methods (+0.089 to +0.157). C1 holds. At H = 12 also;
  at H = 8 not against I (+0.031 [-0.029, +0.095]) and P (+0.037 [-0.024, +0.101]).
- C2 FAILS because of the probe: about the same detection (0.61 against 0.63, difference -0.019 [-0.111, +0.066]), but the
  probe's false alarms are far higher (coverage 0.78 against 0.94). C2 asks for more detection whatever the false alarms
  are. It is kept and will be reported. C3 (detection at 10% false alarms for everybody) is added next to it now,
  before the confirmation set or the second suite is analysed this way.
- Version 2 (drop the probe when flagged) is worse than version 1 on running episodes: 3 steps 0.858 -> 0.811, 5 bit
  0.835 -> 0.764, 128 px 0.852 -> 0.793, 48 px 0.875 -> 0.811; it fails C1 against the probe. Version 1's coverage is
  0.89-0.99 here. Reason to not put version 2 forward; decided on 12/23 with the written diagnosis of version 1.
- Why combining helps (descriptive): rank correlations between signals -0.23 to +0.23; d' of the sum 2.02 observed, 2.00
  if errors were independent (efficient methods 1.49 and 1.60). About 40% of failures raise exactly one of the three alarms.
  On A0 34% of successes raise at least one alarm, WAM-Guard alarms on 7%.
- The value signal adds little: without V2 the AUROC is 0.900 against 0.915 on A0 and 0.847 against 0.845 over the efficient
  methods. V2 stays in the monitor (frozen 12/21); the ablation is reported.
- Failure types (efficient methods, own thresholds): imagined change catches drops (78%) and collisions (86%), the probe
  failed grasps (66%), stalls (65%) and placements (52%). On A0 alone the counts are small and the split for drops is
  weak (67% against 60%). Predictions M1-M4 in scripts/clean_analysis.py test this on the new sets.

## 2026-12-22 18:10 — A0 with other sampling noise, 194 of 200 episodes (success only, no monitor quantity)

- Gap to A0 -3.1 points [-8.2, +1.5], 15 lost / 9 gained, 12.4% of episodes change outcome. 1 step: -5.5 [-10.5, -1.0],
  18 / 7, 12.5%. So the share of changed outcomes under 1 step is what sampling noise alone produces; its success is
  lower in both independent sets, but how much of the 5.5 points is noise cannot be separated here. The paper must
  give the noise comparison next to the cost of 1 step. 128 px (17.0%) and 48 px (25.5%) are clearly above it.
- H3 for 1 step sits on the edge of its rule (limit = twice the noise gap, 6.2 at this point) and can go either way with
  the last 6 episodes. It is not strong evidence in either direction.

## 2026-12-22 20:00 — A0n finished; an early look at the confirmation set is about to be taken (user decision)

- A0n, 200 episodes: 0.580 against 0.610, -3.0 [-8.0, +2.0], 16 lost / 10 gained, 13.0% of episodes change outcome. H3: the
  limit is 6.0 points, so 1 step (-5.5) holds narrowly, 128 px (-11.0) fails, 48 px (-11.5) holds; H3 as a whole fails.
- The user decided to look at clean monitor numbers tonight instead of waiting for all seven settings. Recommended against.
  To keep the main analysis untouched the look uses only the 100 label-free episodes and only finished settings (A0, A0n,
  1 step, 128 px, 48 px); the 100 evaluation episodes are not loaded (scripts/clean_analysis.py --set conf --peek).
- Consequences, written before the output is seen: (1) the main analysis (`--set conf`) keeps its status, no outcome of its
  episodes has been read in this form; (2) the secondary analysis on all 200 episodes contains the 100 seen here and is
  therefore no longer blind; the paper says so; (3) no rule, signal, threshold or monitor is changed because of it.

## 2026-12-22 20:03 — output of the early look (100 label-free confirmation episodes, 5 settings, H = 16)

- WAM-Guard v1 minus single signals, mean AUROC: +0.135 (V), +0.097 (V2), +0.136 (I), +0.127 (P), all intervals above 0
  (exploration: +0.154, +0.126, +0.100, +0.093). C1 holds over the five settings. C3 fails narrowly against I (+0.244
  [-0.010, +0.403]). For efficient methods only one setting (1 step) exists yet and C1 fails there against V2 and I.
- Differs from exploration: (1) at the inherited levels the probe catches clearly MORE failures than v1 (difference -0.197
  [-0.322, -0.087]) with far more false alarms (coverage 0.70 against 0.96); (2) leaving out value rise costs as much
  as leaving out the others (A0 0.878 -> 0.828), so 'value rise adds little' does not repeat; (3) at H = 8 the probe alone
  is as good as v1; (4) the split of failure types between I and P is not stable (M3b holds on A0, is reversed for 1 step);
  (5) one correlation is 0.47 (V2 and P, failures), M1 fails on A0. M2 (gain as expected for independent errors) repeats: 0.98, 0.99.
- Version 2 is worse than version 1 again in every flagged setting (0.826 / 0.794, 0.865 / 0.819, 0.863 / 0.819).
- Nothing is changed because of this. The sentences of the paper concerned are rewritten from the main analysis only.

## 2026-12-23 07:46 — confirmation set complete; outputs in paper/data (registered.txt, conf.txt, conf200.txt)

- Registered analysis: HM1 holds (+0.058 [+0.011, +0.115]); HM2 fails for 128 px, 1 step and caching; HM3 fails; H1 holds in all
  ten cells; H2 holds; H3 fails for 128 px (-11.0), holds for 1 step and 48 px; H4 fails (6 of 14 changed cells unflagged);
  H5 fails (7 of 9 cells closer after repair).
- Main clean analysis (100 evaluation episodes): C1 holds over all settings (+0.095, +0.070, +0.114, +0.138 against V, V2, I, P,
  all intervals above 0). C1 for the efficient methods alone fails against V2 (+0.062 [-0.008, +0.141]). C2 fails. C3 fails against
  V2 (+0.135 [-0.034, +0.242]).
- Secondary (200 episodes, half of them seen in the early look): C1 holds over all settings and for the efficient methods; C3 holds
  over all settings, fails for the efficient methods against V2.
- Mechanism: 5 of 12 predictions hold (M1 and M2 in both groups, M3a for the efficient methods). Not predicted: the best single
  signal changes from the probe (exploration) to value rise (confirmation).
- Version 2 is below version 1 in all three flagged settings again.

## 2026-12-23 16:40 — comparison with published detectors added; paper on arXiv submitted 07:54

- Rules in prereg/BASELINES.md, code in scripts/baselines.py. Run on synthetic data only so far. Second suite at this time: shift 0.247 m chosen
  automatically, A0 complete (success 0.683), 1 step running; no monitor number of it computed.

## 2026-12-24 07:00 — published detectors on the exploration runs; probe alarm level in arXiv version 1

- Exploration (WAM-Guard designed here, optimistic): mean AUROC WAM-Guard 0.862, SAFE-MLP 0.726, SAFE-LSTM 0.766, Mahalanobis 0.682, Future match
  0.616; differences +0.136 [+0.071, +0.206], +0.096 [+0.038, +0.155], +0.180 [+0.109, +0.250], +0.245 [+0.171, +0.322]. B1 and B2 hold there. Not a test.
- Correction of the alarm levels: prereg/BASELINES.md.
- The same flaw concerns arXiv version 1: the single probe's alarm level was set on its own training episodes, which makes its false alarms
  too high (32% in Fig. 3 and in 'Results at a glance'). AUROC and the comparison at 10% false alarms are not affected. Version 2 must use the
  held-out level or drop the row. (Noted for coverage on 12/22, not carried into the paper: my omission.)

## 2026-12-24 09:30 — published detectors on the confirmation runs (100 evaluation episodes); second suite not analysed yet

- Mean AUROC: WAM-Guard 0.795, SAFE-LSTM 0.720, SAFE-MLP 0.697, Future match 0.670, Mahalanobis 0.661. Differences: +0.075 [-0.016, +0.165],
  +0.098 [+0.001, +0.198], +0.125 [+0.027, +0.225], +0.134 [+0.039, +0.235]. B1 FAILS because of SAFE-LSTM; B2 fails. For 128 px three detectors
  (SAFE-MLP 0.780, SAFE-LSTM 0.765, Mahalanobis 0.754) are above WAM-Guard (0.735); for 1 step both SAFE versions are (0.774, 0.772 against 0.767).
- 'Better than published detectors' can therefore only rest on the second suite, as the rules say. No detector or rule is changed.
- Our probe with a held-out alarm level: coverage 0.865, detection 0.224 (arXiv version 1, in-sample level: 0.68 and 0.59). Version 1 overstated both
  its false alarms and the failures it catches. The sentence 'the probe catches somewhat more' and the unmet goal C2 rest on the flawed level.
  Version 2 corrects both; C2 stays reported as failed in the form in which it was fixed, with the corrected numbers next to it.

## 2026-12-24 14:10 — second suite (LIBERO-Goal), our own analyses; published detectors still running, no number of them seen

- Outputs: paper/data/goal_registered.txt, paper/data/goal.txt. T = 6, 200 evaluation episodes, 5 settings.
- C1 FAILS over all settings because of one signal, the feature probe P. Mean AUROC: WAM-Guard 0.840, P 0.838, V 0.757, V2 0.754, I 0.644.
  Differences: V +0.082 [+0.032, +0.130], V2 +0.085 [+0.039, +0.134], I +0.195 [+0.136, +0.260], P +0.001 [-0.037, +0.040].
  By the rule, 'better than the strongest single monitor' is not claimed in general and the paper names P.
- C3 fails: at 10% false alarms WAM-Guard detects 0.48, P 0.58, V2 0.36, I 0.34, V 0.26 (WAM-Guard - P: -0.091 [-0.255, +0.088]).
- C2 fails: at the inherited alarm levels WAM-Guard is the most cautious monitor (coverage 0.95 to 0.99) and detects less than V2, I and P
  (P: -0.235 [-0.327, -0.143]).
- Registered readout: v1 S1 holds (+0.091 [+0.046, +0.141] over V2), S2 holds, S3 fails; caching: threshold transfers, detection does not hold.
  H1 holds in all 8 cells; H2a holds; H2b holds for M-R, fails for M-P; H2c holds; H4 fails (3 changed cells flagged, 1 not flagged).
- Mechanism: 6 of 12 predictions hold (M2, M3b and M4 without P, in both groups). M1, M3a and M4 without I fail in both; M1 (V2 and P: +0.53 and +0.43 among successes).
- Success on the evaluation episodes: 1 step +1.5 [-1.5, +5.0], caching -4.0 [-9.0, +0.5], 128 px -4.5 [-10.0, +1.0], 48 px -14.0 [-20.0, -7.5].
- The best single signal changes with the task suite: value rise on LIBERO-Long (P is the weakest there, 0.658), P on LIBERO-Goal (0.838).
  WAM-Guard is first or level with the first on both. Averages across the two suites (P 0.748, V2 0.740, WAM-Guard 0.817) were computed
  after these results were seen; they were not planned and must be labelled so wherever they are used.

## 2026-12-24 14:30 — two more suites prepared (LIBERO-Object, LIBERO-Spatial); rules still a draft, no episode run

- Draft rules: prereg/NEW_SUITES.md. The runner refuses to start while the file says DRAFT. Reason for the suites: which single signal is best changed
  between LIBERO-Long and LIBERO-Goal; that WAM-Guard is the reliable choice across tasks is so far an observation made after the results.
- scripts/run_suite2.py, clean_analysis.py and baselines.py accept the new suites; baselines.py also saves its bootstrap draws. The printed output for the
  existing sets is identical before and after (checked on synthetic data). The published-detector run on LIBERO-Goal started at 14:10 with the version of Step 87.

## 2026-12-24 14:47 — published detectors on LIBERO-Goal; rules for the two new suites fixed

- Output: paper/data/baselines_goal.txt. Mean AUROC: WAM-Guard 0.839, our probe 0.838, SAFE-MLP 0.821, SAFE-LSTM 0.810, Mahalanobis 0.588, Future match 0.525.
  Differences: +0.018 [-0.026, +0.064], +0.029 [-0.018, +0.075], +0.251 [+0.179, +0.329], +0.314 [+0.221, +0.404].
- B1 FAILS because of SAFE-MLP and SAFE-LSTM; B2 fails (SAFE-MLP catches more at 10% false alarms, 0.534 against 0.483, difference -0.051 [-0.212, +0.117]).
  By the rule 'better than published detectors' is not claimed; both SAFE versions are named. Mahalanobis and Future match are clearly beaten on AUROC.
- Alarm levels: with a held-out level the probe catches 0.116 of failures at coverage 0.979 (in-sample level in goal.txt: 0.45 on average), WAM-Guard 0.213 at
  0.968, SAFE 0.107 and 0.131. The C2 comparison with the probe in goal.txt therefore rests on the probe's in-sample level, as on LIBERO-Long.
  C2 stays failed as fixed (value rise and imagined change also catch more). WAM-Guard's own level contains the probe's in-sample scores.
- prereg/NEW_SUITES.md set to FIXED before any episode of LIBERO-Object or LIBERO-Spatial. The four rules are those of the draft.

## 2026-12-24 14:57 — two notes written before the corresponding numbers

- Published detectors on all 200 LIBERO-Long confirmation episodes (`scripts/baselines.py --set conf --all200`) are run as a secondary analysis. The option was in
  the script from the start, but the rule file does not name it and the result on 100 of these episodes is known (B1 fails because of SAFE-LSTM, +0.075
  [-0.016, +0.165]). It is reported as secondary whatever it shows; B1 on the 100 episodes stays failed.
- Observation, not a test: the lead over SAFE is larger on LIBERO-Long (T = 16) than on LIBERO-Goal (T = 6). Task length is one explanation. Another is that
  on LIBERO-Long the detectors were fitted on an earlier batch of runs, on LIBERO-Goal on the same batch. Within a suite the harder settings do not show
  a larger lead. LIBERO-Object and LIBERO-Spatial have shorter step limits than LIBERO-Goal, so they cannot support the length explanation.

## 2026-12-24 15:01 — RoboCasa prepared: installation and a 15-episode trial only

- Purpose: a second set of long episodes (step limits mostly 500, as LIBERO-Long). scripts/robocasa_install.sh uses its own code copy and environment;
  scripts/robocasa_trial.sh waits for the verdicts of the two LIBERO suites. The trial answers whether it runs in 12 GB, how long an episode takes and how
  often it succeeds; no monitor number. Rules, settings and episode counts are fixed after the trial and before any other RoboCasa episode.

## 2026-12-24 15:36 — published detectors on all 200 LIBERO-Long confirmation episodes (secondary, announced as Step 91)

- Output: paper/data/baselines_conf200.txt. Mean AUROC: WAM-Guard 0.827, SAFE-LSTM 0.792, SAFE-MLP 0.745, our probe 0.706, Mahalanobis 0.659, Future match 0.634.
  Differences: SAFE-LSTM +0.035 [-0.017, +0.089], SAFE-MLP +0.082 [+0.026, +0.147], Mahalanobis +0.168 [+0.099, +0.240], Future match +0.194 [+0.120, +0.270].
- B1 fails here too, only because of SAFE-LSTM; the difference is half of that on the 100 evaluation episodes. B2 fails, only because of SAFE-LSTM:
  0.609 of failures caught at 10% false alarms against 0.439 (SAFE-MLP) and 0.434 (SAFE-LSTM, difference +0.175 [-0.014, +0.272]).
- 'Better than published detectors on long tasks' is therefore not supported against SAFE-LSTM and is not written.
- WAM-Guard's label-free realignment uses 100 of these 200 episodes, without outcomes.
- RoboCasa: installation stopped itself (20 GB free on the Windows drive). Nothing was downloaded.

- 2026-12-24 16:10: RoboCasa installation and trial queued again after disk space was freed; the decision about RoboCasa runs waits for the verdicts of the two LIBERO suites.

## 2026-12-24 16:50 — recorder and episode list for RoboCasa written; still no decision to run it

- runner/rollout_robocasa.py records what runner/rollout.py records. Two differences follow from the model: the imagined view is two queries ahead (32 predicted,
  16 executed actions), and there are three cameras. runner/rollout.py is unchanged.
- scripts/make_robocasa_manifest.py: 360 episodes, 24 tasks x 5 scenes x (1 fit, 2 evaluation). A seed is passed over only if its instruction has no stored
  text embedding, the task is solved before the start, or the scene cannot be built. Tested with stand-ins only; the real simulator is not available there.
- An episode that ends with a program error is not recorded and is tried again (the LIBERO recorder stores it with error = true).

## 2026-12-25 07:50 — all runs paused

- Reason: another project needs the GPU. It is not a stopping rule: no monitor number of LIBERO-Object has been computed. Known at the pause: success rates only
  (A0 0.717, 1 step 0.743, both 300 episodes; caching in progress).
- The remaining episodes run later with unchanged code and rules (RESUME.md, scripts/resume.sh). If they are never finished, the paper says so.
- On 2026-12-24 at about 20:00 all runs had stopped once because every WSL window was closed; they were continued at 20:25 at episode 79 of A0. No episode was lost
  or repeated in the records.
- The analysis scripts accept a set 'robocasa'. Their output for the existing sets is identical before and after (synthetic data).
