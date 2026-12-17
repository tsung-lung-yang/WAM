# Day 1 literature check (2026-12-17)

Purpose: the Day 1 stop-loss. If any paper already compares monitor signals or
failure types of the same WAM before and after acceleration, stop or narrow scope.

**Result: no direct precedent found. Stop-loss not triggered.**
Caveat: one of the four papers could only be checked at abstract level (see table).

## The four required papers

| Paper | Read depth | Same model before/after acceleration? | Monitor signals? | Failure-type distribution? | Verdict |
|---|---|---|---|---|---|
| Diagnose Before You Distill (arXiv 2612.17052) | Full HTML, body and appendices | Yes (step reduction) | No | No | Not a precedent; closest neighbor on the acceleration side |
| Rank-Preserving, Threshold-Breaking (NeurIPS 2026 RoboPAD workshop poster) | **Abstract only**; no public PDF found | Yes (quantization) | Yes, external probes | No | Precedent for the P2/P2a phenomenon on a VLA, not on a WAM |
| Beyond Task Success (arXiv 2606.01095) | First ~100k of ~434k characters of HTML | No | No | Partly (behavioral metrics) | Not a precedent; useful metric definitions |
| RoboWorM (arXiv 2610.33807) | First ~100k of ~483k characters of HTML | Yes (9 acceleration methods) | No | No | Not a precedent; video world models, not policies |

### Diagnose Before You Distill
- Models: LingBot-VA, Motus, X-WAM, Fast-WAM (plus OpenWAM-alpha, LD4WAM, Easy-WAM for applicability). **Cosmos Policy is not included.**
- Benchmarks: RoboTwin 2.0 and LIBERO. Settings: two steps per denoiser and one step.
- Measures task success only. No value head, failure detector, calibration, AUROC or conformal coverage. No failure-type taxonomy; failures are success rates and occasional step-limit notes.
- Three mechanisms: video-to-action conditioning mismatch, excessive single-step guidance, velocity miscalibration at the pure-noise endpoint, each with a training-free correction.
- Closest items to our signals: variance of one-step vs four-step video predictions, and an appendix uncertainty probe reported as rank correlations. Imagined futures are never compared against real observations.
- Use for us: its corrections are a candidate extra acceleration setting. On LIBERO it reports losses of at most 1.4 points even at one step, which supports P0 being reachable for step reduction on other WAMs.

### Rank-Preserving, Threshold-Breaking
- **Correction to the plan: this is a workshop poster (RoboPAD at NeurIPS 2026), not a main-conference paper.**
- SmolVLA only, LIBERO-Spatial, fp32 vs simulated 4-bit quantization (8-bit in one finding).
- Monitors are lightweight probes on internal features with conformal thresholds. AUC 0.766 to 0.765; coverage 0.77 to 0.41. Label-free activation realignment restores coverage.
- No WAM, no built-in signals, no acceleration other than quantization, no failure types.
- Full text still needed before submission: exact conformal definition, calibration set, and the realignment method (our P3 baseline).

### Beyond Task Success
- Seven policies: pi0, pi0.5, X-VLA, **Cosmos Policy**, LingBot-VA, FastWAM, VLA-JEPA; LIBERO and RoboTwin 2.0.
- Compares model families. No variation of inference settings within a model; no monitoring or calibration analysis.
- Defines smoothness (delta, acceleration, jerk), low-motion failure share, boundary jump, wrong-object displacement, and manipulation-stage completion (grasp, lift, transport, place).
- Use for us: these overlap with our `timeout_stall`, `wrong_object` and grasp-stage rules. Consider aligning our definitions with theirs and citing them. It also gives a published Cosmos Policy LIBERO behavior baseline.

### RoboWorM
- Now on arXiv (2610.33807); the plan only had a ResearchGate page. Code: github.com/ltdoanhwork/RoboWorM.
- Three video world models (DreamGen, DreamDojo, Ctrl-World) and nine training-free acceleration methods (caching, sparse attention, token pruning), about 29k rollouts.
- Measures video quality and physical consistency (keypoint rigidity and jerk, multi-view geometry). No closed-loop policy success, no monitors, no failure types.
- Shares our framing: acceleration keeps surface quality while silently breaking something. Must cite; differentiate as policy-level and monitor-level.

## New neighbors found today (abstract/snippet level only)

| Paper | Why it matters |
|---|---|
| Calibrating World Action Models / JiL (arXiv 2611.30188) | Trains a calibrated failure-prediction token on a frozen WAM (Fast-WAM, RoboTwin 2.0), reports calibration error and miss rate. Fixed inference setting as far as seen. Closest work on the monitor side; read in full. |
| DyWAM (arXiv 2612.01719) | Applies caching-style acceleration to Cosmos Policy on LIBERO; reports success and cost only. Candidate acceleration setting and evidence that Cosmos Policy tolerates acceleration. |
| Q-WAM (arXiv 2609.33269) | 4-bit post-training quantization for WAMs. Candidate source for the A2 setting. |

## Open items
1. Obtain the full text of Rank-Preserving (ask the author or wait for OpenReview).
2. Read JiL in full: check whether it ever evaluates its monitor under a changed inference setting.
3. Skim the unread remainder of Beyond Task Success (appendix definitions) and RoboWorM (discussion section).
