# WAM-Guard: paused on 2026-12-25, how to continue

Paused for another project, not because of a result. No monitor number of LIBERO-Object or LIBERO-Spatial has been computed.

## 1. Start again (5 minutes)

    conda activate elevate
    cd /mnt/c/Users/Michael/WAM
    bash scripts/resume.sh check       # changes nothing; every line must say ok
    bash scripts/resume.sh suites      # LIBERO-Object, LIBERO-Spatial, analyses, verdicts
    # or: bash scripts/resume.sh all   # the same, then the RoboCasa trial and technical check

After 5 minutes `tail -2 logs/new_suites.log` must show a growing episode count. It continues with the first missing episode. Nothing has to be repeated.
Stop again at any time with `bash scripts/pause.sh`.

While it runs: no other GPU program (12 GB are not enough; an episode that runs out of memory would be stored as a failure), power supply connected,
no sleep, no `wsl --shutdown`, one WSL window left open.

## 2. State at the pause

| Suite | Setting | Episodes | Success |
|---|---|---|---|
| LIBERO-Object (camera shift 0.247 m) | original, 5 steps | 300/300 | 0.717 |
| | 1 step | 300/300 | 0.743 |
| | caching | 61/300 at 06:02, a few more at the pause | not comparable yet (easy tasks come first) |
| | 128 px, 48 px | 0/300 | |
| LIBERO-Spatial | nothing yet | 0 | |
| RoboCasa | installed, episode list of 360 made | 0 | |

`python scripts/run_suite2.py --suite object --status` shows the exact count.

## 3. What happens after the restart

| Time after the restart | What | You |
|---|---|---|
| 0 to about 16 h | Object: caching, 128 px, 48 px | nothing |
| + 1 to 2 h | Object monitor results (CPU, while Spatial already runs) | look at `logs/new_suites_outputs/object_clean.txt`, `object_baselines.txt` |
| about 16 h to 38-46 h | Spatial: test without shift, camera shift, five settings | nothing |
| + 1 to 2 h | verdicts of both suites | `cat logs/new_suites_outputs/verdicts.txt` |
| only with `all`, + 1 to 2 h | RoboCasa: 15 official episodes, 12 with our recorder | `logs/robocasa_trial.log`, `logs/robocasa_smoke.log` |

In short: two days of GPU. The Object result alone changes no rule and no method.

## 4. Then decide (rules: prereg/NEW_SUITES.md)

| Verdict | Paper |
|---|---|
| N1 holds | "A reliable choice across tasks" is a tested claim and stays the main message |
| N1 and N2 hold | also "better than every single signal on average over new tasks" |
| N3, N4 | the same sentences about published detectors |
| N1 fails | a study paper: when failure signals of world action models can be trusted; WAM-Guard is one recommendation. Name the signal |

RoboCasa: only if the verdicts are good and the trial runs in 12 GB. Before its first counted episode: write and commit the rules, settings and episode
counts. Rough cost 1 to 3 days of GPU. `scripts/clean_analysis.py --set robocasa` and `scripts/baselines.py --set robocasa` are ready.

## 5. Work that needs no GPU

**arXiv version 2.** Version 1 contains an error: the alarm level of the single probe was set on the episodes the probe was trained on.
- Version 1 says the probe catches 59% at 32% false alarms (Fig. 3, "Results at a glance" row 3, "the probe catches somewhat more", unmet goal C2).
  With a held-out level: 22% at about 14%, against 50% at 11% for WAM-Guard. AUROC and the comparisons at 10% false alarms are not affected.
- C2 stays reported as failed in its fixed form, with the corrected numbers beside it. State the correction in the version comment.
- Add LIBERO-Goal: C1 fails there because of the probe (0.838 against 0.840). "Above every single signal" holds on LIBERO-Long only.
- Add the published detectors. SAFE-LSTM is not clearly beaten on either suite, SAFE-MLP not on LIBERO-Goal; both are named.
- The title says "Three Weak Signals"; the probe is not weak on LIBERO-Goal. Reconsider it.
- The cost of 1 step depends on the task: -5.5 points on LIBERO-Long, no loss measured on LIBERO-Goal.
- Numbers: `paper/data/`, every step and every deviation: `logs/deviations.md`.

**Before IROS 2027 (deadline 2027-03-02):** check the rules on anonymity and preprints.

## 6. Latest dates for 2027-03-02

| Date | What |
|---|---|
| about 2027-02-01 | restart, if RoboCasa should be possible |
| about 2027-02-10 | restart without RoboCasa; after this date write the paper with two suites and say that the other two were not finished |
| about 2027-02-20 | all numbers final, only writing |

## 7. Do not touch during the pause

| What | Why |
|---|---|
| `~/wam-accel-work/runs` | the only copy of all recorded episodes (about 11 GB). Best: copy it to an external disk |
| `~/wam-accel-work/cosmos-policy` | model code 18a2acc with its environment. A new project gets its own folder and its own environment |
| `~/wam-accel-work/cosmos-policy-robocasa` | the RoboCasa installation (21 GB) |
| `~/.cache/huggingface` | model weights |
| conda environment `elevate` | starts the runs |
| `runner/`, `scripts/`, `wamaudit/`, `prereg/NEW_SUITES.md`, `prereg/BASELINES.md` | half of LIBERO-Object is recorded with them. No edits before the verdicts |
