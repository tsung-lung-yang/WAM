# Two more task suites: LIBERO-Object and LIBERO-Spatial

Status: FIXED 2026-12-24 14:47, before any episode of either suite (drafted 14:20, before the published-detector result on LIBERO-Goal; the rules
themselves did not change after it)

## Why
On LIBERO-Long the feature probe is the weakest single signal, on LIBERO-Goal the strongest; WAM-Guard is first or level with the first on both.
That WAM-Guard is the safe choice when the task is new was read off these two results. It is an observation, not a test. These suites test it.

Known when written: every result on LIBERO-Long and every result on LIBERO-Goal, including the published detectors (B1 fails there: +0.018 [-0.026, +0.064]
over SAFE-MLP, +0.029 [-0.018, +0.075] over SAFE-LSTM). Not known: any episode of the two new suites.

## Protocol: as for LIBERO-Goal, nothing chosen again
- Same checkpoint, `scripts/run_suite2.py --suite object`, then `--suite spatial`: sanity check, automatic camera shift, then 300 episodes each for
  A0, 1 step, caching, 128 px, 48 px. The other 60 episodes per suite only choose the shift.
- WAM-Guard is version 1 without any change. Means, sds, probe and alarm levels are re-fitted on the 100 A0 fit episodes of each suite.
  200 evaluation episodes, only those still running at T, `scripts/clean_analysis.py`.
- Published detectors: prereg/BASELINES.md, unchanged.
- No monitor number is computed before all five settings of a suite have 300 episodes. No stopping rule.
- A suite is dropped only by the automatic rules of the runner (A0 without perturbation below 80%, or no usable shift). This is then reported and
  the rules apply to the remaining suite. With both dropped the paper stays with two suites.

## Rules (`scripts/new_suites_analysis.py`; AUROC, mean over the five settings of a suite, 95% paired bootstrap intervals)
- N1 level with the best everywhere: on EACH new suite the interval of WAM-Guard minus s lies above -0.05 for EVERY single signal s.
- N2 better on average: the interval of WAM-Guard minus s, averaged over the new suites, lies above 0 for EVERY single signal s.
- N3 and N4: the same two rules against every primary published detector.

## What the paper may say
- 'A reliable choice across tasks' needs N1. 'Better than every single signal on average over new tasks' needs N2.
- The same sentences about published detectors need N3 and N4. A signal or detector that breaks a rule is named.
- C1 to C3 and B1, B2 are reported per suite as before. LIBERO-Goal keeps its result: C1 failed there because of the probe.
- Averages over all four suites are shown as description, not as a test, because two of the suites were seen before these rules.
- Alarms at the inherited level are compared with the held-out levels of scripts/baselines.py (the probe's own level was set in-sample in
  scripts/clean_analysis.py). This is description; no rule uses it.
