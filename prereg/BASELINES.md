# Published failure detectors against WAM-Guard (written 2026-12-23 16:40)

Known when written: all WAM-Guard and single-signal results on the exploration and confirmation runs. Not known: any result of any
detector below on real episodes (dry runs on synthetic data only); any monitor number of the second suite (running, A0 finished,
success rates seen).

## Common ground
Same episodes, same reading time T (median length of successful A0 fit episodes), only episodes still running, same 100 labelled A0 fit
episodes, alarm levels from successful A0 fit episodes at 0.90. No detector is repaired after a change, as published. WAM-Guard is version 1.

## Primary detectors
| Detector | Follows | Differences from the paper |
|---|---|---|
| SAFE-MLP, SAFE-LSTM | 2506.09937: networks, losses, class weights, Adam, 1000 epochs, largest score so far; learning rate and penalty from their grid | input is the stored mean feature of block 14 (the layer our probe uses), rotated onto 256 principal directions for CPU time; 5-fold cross-validation inside the fit episodes instead of seen-task validation; mean of 3 seeds; one constant alarm level |
| Mahalanobis | feature-distance part of VLA-FAIL (2606.21386) | statistics from successful A0 fit queries, not the finetuning data; mean feature instead of one distance per token; Ledoit-Wolf shrinkage |
| Future match | consistency of Ruan et al. (2605.07514), exp(-0.1 MSE) between imagined and real next view in latent space, both cameras | mean over the transitions so far; no z-scoring per task, which needs data of the evaluated setting |

The action-consistency part of VLA-FAIL cannot be computed: this policy executes all 16 actions of a plan, so plans do not overlap.

## Secondary, not used in any rule
FIPER-like (2510.09459): random network distillation AND action uncertainty, both high. Their uncertainty score needs 30 to 256 action samples
per query; two are stored, so the published method is NOT reproduced and no claim about it is made.

## Rules
- B1 mean over settings of AUROC(WAM-Guard) - AUROC(d): 95% paired interval above 0 for EVERY primary detector d.
- B2 the same for failures caught when every monitor is set to 10% false alarms in each setting.
- Given over all settings and over the efficient methods alone. `--set goal` is the test. `--set conf` is reported as a comparison
  added after WAM-Guard's own result on that set was known. `--set explore` checks the implementation.
- After the exploration output only errors in the implementation may be corrected, and each correction is logged with its reason. Settings of a
  detector are never changed because of its score.
- 'Better than published detectors' is written only if B1 holds on the second suite over all settings. A detector that is not beaten is named.
- All are our re-implementations on stored data and are called that.

## Correction after the exploration output (2026-12-24 07:00)
- Error: the alarm levels of SAFE and Mahalanobis were set on the scores of their own training episodes. The papers calibrate on episodes not
  used for training. In-sample scores of successes are too low, so nearly every episode raised an alarm (coverage 0.25 for SAFE-MLP, 0.00 for
  Mahalanobis). Now: 5-fold held-out scores of the same fit episodes. FIPER-like is left as it was (secondary).
- Only the two tables 'at the inherited alarm level' change. B1 and B2 do not use these levels; detectors, their settings and scores are unchanged.
- Our own probe has the same flaw in scripts/clean_analysis.py. It is shown here with a held-out level, next to the others.

