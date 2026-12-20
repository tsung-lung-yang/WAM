# Pilot report

Generated 2026-12-21 07:48. Readout: at_T, window T = 16 chunks. Probe: fitted on 100 A0 fit rollouts (37 failures).
Perturbations: camera shift 0.165 m, image noise std 100.

## Verdict

**GO: at least one of P1/P2 holds with the treatment check passed**

A0: eval rollouts 200, eval failures 70, eval success 0.650.
A0 eval AUROC: M-V 0.836, M-V2 0.849, M-D 0.528, M-I 0.822, M-P 0.770, M-A 0.775, M-R 0.839. Signals eligible for P2: ['M-V', 'M-V2', 'M-I', 'M-P'].

One model, one benchmark: this decides whether to continue, it is not a paper-level claim.

## Settings

### A1 (3 denoising step(s); treatment ratio 0.758; success gap -2.0 points)

- rollouts 300, failures 113, success 0.623, gap -2.0 points, P0 holds, AUROC interpretable
- P1 failure-type shift: TVD 0.033, permutation p 0.9985, failures A0 107 vs A1 113: does not hold

| Signal | AUROC | Coverage minus 0.90 [95% CI] | AUROC change [95% CI] | P2 | P2a | P2b | P3 coverage after | Failures caught (A0 -> here) |
|---|---|---|---|---|---|---|---|---|
| M-V | 0.793 | -0.002 [-0.046, +0.039] | -0.048 [-0.108, +0.008] | False | False | False | 0.952 | 0.43 -> 0.40 (drop +0.030 [-0.115, +0.179]) |
| M-V2 | 0.811 | +0.004 [-0.038, +0.044] | -0.056 [-0.116, +0.001] | False | False | False | 0.895 | 0.53 -> 0.43 (drop +0.095 [-0.053, +0.246]) |
| M-D (not used for the verdict) | 0.536 | +0.025 [-0.015, +0.061] | +0.015 [-0.072, +0.101] | False | False | False | 0.952 | 0.09 -> 0.09 (drop -0.003 [-0.085, +0.083]) |
| M-I | 0.757 | +0.063 [+0.033, +0.089] | -0.026 [-0.084, +0.028] | False | False | False | 0.976 | 0.56 -> 0.49 (drop +0.070 [-0.081, +0.218]) |
| M-P | 0.788 | -0.034 [-0.084, +0.012] | +0.001 [-0.049, +0.051] | False | False | False | 0.831 | 0.57 -> 0.56 (drop +0.014 [-0.134, +0.159]) |
| M-A (not used for the verdict) | 0.707 | +0.020 [-0.022, +0.057] | -0.027 [-0.115, +0.062] | False | False | False | 0.895 | 0.17 -> 0.12 (drop +0.056 [-0.047, +0.166]) |
| M-R (not used for the verdict) | 0.789 | +0.036 [-0.002, +0.069] | -0.030 [-0.089, +0.022] | False | False | False | 0.944 | 0.60 -> 0.56 (drop +0.042 [-0.108, +0.189]) |

### A5 (camera images reduced to 48 px per side; treatment ratio 4.549; success gap -14.7 points; P0 does not hold: reported as 'success rate changed', excluded from P1/P2 (no further option run))

- rollouts 300, failures 151, success 0.497, gap -14.7 points, P0 does not hold, AUROC interpretable
- P1 failure-type shift: TVD 0.152, permutation p 0.1813, failures A0 107 vs A5 151: does not hold

| Signal | AUROC | Coverage minus 0.90 [95% CI] | AUROC change [95% CI] | P2 | P2a | P2b | P3 coverage after | Failures caught (A0 -> here) |
|---|---|---|---|---|---|---|---|---|
| M-V | 0.752 | -0.021 [-0.076, +0.029] | -0.064 [-0.138, +0.009] | False | False | False | 0.990 | 0.43 -> 0.37 (drop +0.058 [-0.079, +0.200]) |
| M-V2 | 0.764 | -0.021 [-0.076, +0.029] | -0.067 [-0.143, +0.008] | False | False | False | 0.980 | 0.53 -> 0.44 (drop +0.085 [-0.055, +0.226]) |
| M-D (not used for the verdict) | 0.489 | +0.040 [-0.001, +0.074] | -0.020 [-0.127, +0.086] | False | False | False | 0.889 | 0.09 -> 0.05 (drop +0.039 [-0.031, +0.119]) |
| M-I | 0.803 | -0.061 [-0.123, -0.004] | -0.008 [-0.078, +0.064] | False | False | False | 0.980 | 0.56 -> 0.64 (drop -0.079 [-0.217, +0.063]) |
| M-P | 0.740 | -0.491 [-0.569, -0.410] | -0.016 [-0.095, +0.065] | True | True | False | 0.899 | 0.57 -> 0.81 (drop -0.237 [-0.370, -0.104]) |
| M-A (not used for the verdict) | 0.759 | -0.028 [-0.082, +0.024] | +0.015 [-0.074, +0.101] | False | False | False | 0.980 | 0.17 -> 0.21 (drop -0.040 [-0.150, +0.073]) |
| M-R (not used for the verdict) | 0.819 | -0.330 [-0.410, -0.253] | -0.027 [-0.096, +0.039] | True | True | False | 0.980 | 0.60 -> 0.84 (drop -0.241 [-0.372, -0.113]) |

### A7 (21 of 28 blocks reuse their previous-step output on denoising steps 2,4 of 0..4; treatment ratio 1.457; success gap -3.0 points)

- rollouts 300, failures 116, success 0.613, gap -3.0 points, P0 holds, AUROC interpretable
- P1 failure-type shift: TVD 0.111, permutation p 0.5924, failures A0 107 vs A7 116: does not hold

| Signal | AUROC | Coverage minus 0.90 [95% CI] | AUROC change [95% CI] | P2 | P2a | P2b | P3 coverage after | Failures caught (A0 -> here) |
|---|---|---|---|---|---|---|---|---|
| M-V | 0.760 | -0.009 [-0.056, +0.033] | -0.089 [-0.157, -0.024] | False | False | True | 0.911 | 0.43 -> 0.41 (drop +0.023 [-0.124, +0.174]) |
| M-V2 | 0.780 | -0.009 [-0.056, +0.033] | -0.088 [-0.161, -0.020] | False | False | True | 0.903 | 0.53 -> 0.45 (drop +0.080 [-0.069, +0.230]) |
| M-D (not used for the verdict) | 0.589 | +0.040 [+0.002, +0.073] | +0.018 [-0.079, +0.112] | False | False | False | 0.944 | 0.09 -> 0.09 (drop -0.000 [-0.083, +0.084]) |
| M-I | 0.724 | -0.020 [-0.069, +0.025] | -0.049 [-0.112, +0.011] | False | False | False | 0.927 | 0.56 -> 0.48 (drop +0.074 [-0.073, +0.222]) |
| M-P | 0.788 | -0.020 [-0.068, +0.025] | -0.010 [-0.078, +0.057] | False | False | False | 0.839 | 0.57 -> 0.58 (drop -0.006 [-0.154, +0.141]) |
| M-A (not used for the verdict) | 0.640 | +0.046 [+0.011, +0.075] | -0.116 [-0.207, -0.028] | False | False | True | 0.871 | 0.17 -> 0.11 (drop +0.059 [-0.044, +0.166]) |
| M-R (not used for the verdict) | 0.744 | -0.003 [-0.049, +0.039] | -0.079 [-0.139, -0.025] | False | False | True | 0.919 | 0.60 -> 0.46 (drop +0.143 [-0.006, +0.288]) |

### A8 (camera images reduced to 128 px per side (second, milder strength); treatment ratio 3.141; success gap -1.3 points)

- rollouts 300, failures 111, success 0.630, gap -1.3 points, P0 holds, AUROC interpretable
- P1 failure-type shift: TVD 0.066, permutation p 0.9422, failures A0 107 vs A8 111: does not hold

| Signal | AUROC | Coverage minus 0.90 [95% CI] | AUROC change [95% CI] | P2 | P2a | P2b | P3 coverage after | Failures caught (A0 -> here) |
|---|---|---|---|---|---|---|---|---|
| M-V | 0.838 | +0.021 [-0.019, +0.057] | -0.015 [-0.084, +0.055] | False | False | False | 0.984 | 0.43 -> 0.44 (drop -0.013 [-0.161, +0.140]) |
| M-V2 | 0.848 | +0.026 [-0.013, +0.061] | -0.018 [-0.091, +0.055] | False | False | False | 0.968 | 0.53 -> 0.49 (drop +0.042 [-0.106, +0.194]) |
| M-D (not used for the verdict) | 0.539 | +0.058 [+0.027, +0.084] | +0.024 [-0.069, +0.117] | False | False | False | 0.944 | 0.09 -> 0.06 (drop +0.023 [-0.055, +0.106]) |
| M-I | 0.725 | +0.052 [+0.019, +0.080] | -0.082 [-0.151, -0.016] | False | False | True | 0.968 | 0.56 -> 0.44 (drop +0.116 [-0.037, +0.263]) |
| M-P | 0.818 | -0.165 [-0.228, -0.103] | +0.039 [-0.019, +0.099] | True | True | False | 0.864 | 0.57 -> 0.72 (drop -0.149 [-0.296, -0.005]) |
| M-A (not used for the verdict) | 0.707 | +0.015 [-0.026, +0.052] | -0.047 [-0.130, +0.035] | False | False | False | 0.960 | 0.17 -> 0.28 (drop -0.108 [-0.228, +0.016]) |
| M-R (not used for the verdict) | 0.727 | -0.064 [-0.119, -0.012] | -0.098 [-0.173, -0.029] | False | False | True | 0.952 | 0.60 -> 0.52 (drop +0.077 [-0.072, +0.223]) |

## Secondary (descriptive): value head by perturbation type

Underpowered by design; not part of the verdict.

| Perturbation | Setting | Rollouts | Failures | M-V AUROC | Coverage minus 0.90 [95% CI] | Failures caught |
|---|---|---|---|---|---|---|
| camera | A0 (eval) | 200 | 70 | 0.836 | -0.023 [-0.079, +0.031] | 0.43 |
| camera | A1 | 300 | 113 | 0.793 | -0.002 [-0.046, +0.040] | 0.40 |
| camera | A5 | 300 | 151 | 0.752 | -0.021 [-0.072, +0.028] | 0.37 |
| camera | A7 | 300 | 116 | 0.760 | -0.009 [-0.056, +0.034] | 0.41 |
| camera | A8 | 300 | 111 | 0.838 | +0.021 [-0.020, +0.057] | 0.44 |

## Raw numbers

```json
{
 "A0": {
  "n_eval": 200,
  "success_rate": 0.65,
  "n_fail_eval": 70
 },
 "signals_A0": {
  "M-V": {
   "tau": -0.34783,
   "n_cal_success": 63,
   "auroc": [
    0.8357142857142857,
    0.7707162048717264,
    0.8936200225275941
   ],
   "coverage": [
    0.8769230769230769,
    0.816793893129771,
    0.9302325581395349
   ],
   "detection_rate": 0.42857142857142855
  },
  "M-V2": {
   "tau": -0.2803,
   "n_cal_success": 63,
   "auroc": [
    0.8493406593406594,
    0.7855668790435266,
    0.9057555987264584
   ],
   "coverage": [
    0.8846153846153846,
    0.8267716535433071,
    0.936
   ],
   "detection_rate": 0.5285714285714286
  },
  "M-D": {
   "tau": 0.46204,
   "n_cal_success": 63,
   "auroc": [
    0.5279120879120879,
    0.44014046136920676,
    0.6156436709527856
   ],
   "coverage": [
    0.9230769230769231,
    0.875,
    0.9663865546218487
   ],
   "detection_rate": 0.08571428571428572
  },
  "M-I": {
   "tau": -0.46117182821035385,
   "n_cal_success": 63,
   "auroc": [
    0.8217582417582417,
    0.7544097693351425,
    0.8836756277401686
   ],
   "coverage": [
    0.9615384615384616,
    0.9253731343283582,
    0.9921875
   ],
   "detection_rate": 0.5571428571428572
  },
  "M-P": {
   "tau": -0.04852069275030024,
   "n_cal_success": 63,
   "auroc": [
    0.7703296703296704,
    0.6935865295605673,
    0.8410357800472363
   ],
   "coverage": [
    0.8461538461538461,
    0.781021897810219,
    0.9066694915254236
   ],
   "detection_rate": 0.5714285714285714
  },
  "M-A": {
   "tau": 0.0026629,
   "n_cal_success": 63,
   "auroc": [
    0.7746153846153846,
    0.7010167721847095,
    0.8413332926822136
   ],
   "coverage": [
    0.9461538461538461,
    0.9037037037037037,
    0.9834710743801653
   ],
   "detection_rate": 0.17142857142857143
  },
  "M-R": {
   "tau": -0.4227008478982108,
   "n_cal_success": 63,
   "auroc": [
    0.8392307692307692,
    0.7761174595771144,
    0.8953578296703296
   ],
   "coverage": [
    0.9307692307692308,
    0.8837209302325582,
    0.9701492537313433
   ],
   "detection_rate": 0.6
  }
 },
 "settings": {
  "A1": {
   "n": 300,
   "n_fail": 113,
   "success_rate": 0.6233333333333333,
   "sr_gap_pp": -2.0000000000000018,
   "P0_holds": true,
   "interpretable": true,
   "signals": {
    "M-V": {
     "auroc": 0.793076522644456,
     "coverage_minus_target": [
      -0.0016042780748662944,
      -0.04572864321608039,
      0.0392265193370166
     ],
     "delta_auroc_paired": [
      -0.048140952380952395,
      -0.10816473307753435,
      0.008489655191688652
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.030341340075853318,
      -0.11499582091776858,
      0.17911016622940362
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.39823008849557523,
     "P3": {
      "coverage_after": 0.9516129032258065,
      "holds": false
     }
    },
    "M-V2": {
     "auroc": 0.8109412711182623,
     "coverage_minus_target": [
      0.0037433155080213165,
      -0.038461538461538436,
      0.04413407821229043
     ],
     "delta_auroc_paired": [
      -0.05552732600732602,
      -0.11639821515669735,
      0.0014380674384970053
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.09494310998735778,
      -0.0534030347530655,
      0.2456488488410394
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.4336283185840708,
     "P3": {
      "coverage_after": 0.8951612903225806,
      "holds": true
     }
    },
    "M-D": {
     "auroc": 0.5364630164213714,
     "coverage_minus_target": [
      0.025133689839572204,
      -0.014754098360655776,
      0.06089928615766593
     ],
     "delta_auroc_paired": [
      0.0150212454212455,
      -0.07173999674278365,
      0.10075552873894918
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      -0.0027812895069532217,
      -0.08539821750725547,
      0.08297842867850236
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.08849557522123894,
     "P3": {
      "coverage_after": 0.9516129032258065,
      "holds": false
     }
    },
    "M-I": {
     "auroc": 0.7572287161043018,
     "coverage_minus_target": [
      0.06256684491978604,
      0.03298969072164948,
      0.0886379686697483
     ],
     "delta_auroc_paired": [
      -0.02645157509157503,
      -0.08379301269275115,
      0.02827293481294893
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.07041719342604302,
      -0.08113615263928173,
      0.2175333178689252
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.48672566371681414,
     "P3": {
      "coverage_after": 0.9758064516129032,
      "holds": false
     }
    },
    "M-P": {
     "auroc": 0.7879418863281434,
     "coverage_minus_target": [
      -0.033689839572192515,
      -0.08378378378378382,
      0.012371134020618513
     ],
     "delta_auroc_paired": [
      0.0012969963369963144,
      -0.0494398956690405,
      0.05099255209983103
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.013906447534766109,
      -0.1339133826297135,
      0.15864844683393056
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.5575221238938053,
     "P3": {
      "coverage_after": 0.8306451612903226,
      "holds": false
     }
    },
    "M-A": {
     "auroc": 0.7065448866594104,
     "coverage_minus_target": [
      0.019786096256684482,
      -0.021546961325966896,
      0.05675675675675673
     ],
     "delta_auroc_paired": [
      -0.026882051282051234,
      -0.11543626981883284,
      0.06248771488480521
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.05638432364096081,
      -0.047195173122278,
      0.16572936647485081
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.11504424778761062,
     "P3": {
      "coverage_after": 0.8951612903225806,
      "holds": true
     }
    },
    "M-R": {
     "auroc": 0.7893616014386446,
     "coverage_minus_target": [
      0.03582887700534754,
      -0.0016042780748662944,
      0.06858638743455492
     ],
     "delta_auroc_paired": [
      -0.030270769230769212,
      -0.08855006528000399,
      0.022116402836154646
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.04247787610619469,
      -0.10766318591318592,
      0.18872954032359213
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.5575221238938053,
     "P3": {
      "coverage_after": 0.9435483870967742,
      "holds": true
     }
    }
   },
   "P1": {
    "tvd": 0.03316516417169796,
    "p": 0.9985001499850015,
    "holds": false,
    "n_fail_A0": 107,
    "n_fail_Ak": 113
   }
  },
  "A5": {
   "n": 300,
   "n_fail": 151,
   "success_rate": 0.49666666666666665,
   "sr_gap_pp": -14.666666666666666,
   "P0_holds": false,
   "interpretable": true,
   "signals": {
    "M-V": {
     "auroc": 0.7521223165474021,
     "coverage_minus_target": [
      -0.02080536912751685,
      -0.0761098779134295,
      0.02857142857142858
     ],
     "delta_auroc_paired": [
      -0.06421428571428578,
      -0.13844897525967997,
      0.008893192035321509
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.05771050141911066,
      -0.07857778616895028,
      0.19957750325334367
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.3708609271523179,
     "P3": {
      "coverage_after": 0.98989898989899,
      "holds": false
     }
    },
    "M-V2": {
     "auroc": 0.7644339748433264,
     "coverage_minus_target": [
      -0.02080536912751685,
      -0.07605744530073524,
      0.02857142857142858
     ],
     "delta_auroc_paired": [
      -0.06664065934065944,
      -0.14256540655538724,
      0.008388484863116342
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.08486281929990541,
      -0.05531118356771097,
      0.22622830746952782
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.44370860927152317,
     "P3": {
      "coverage_after": 0.9797979797979798,
      "holds": false
     }
    },
    "M-D": {
     "auroc": 0.4888439486199387,
     "coverage_minus_target": [
      0.039597315436241565,
      -0.0007194244604317168,
      0.0741935483870968
     ],
     "delta_auroc_paired": [
      -0.020462087912087923,
      -0.1270970064067726,
      0.08564657066686225
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.03935666982024598,
      -0.03142953667953668,
      0.11859672798269404
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.046357615894039736,
     "P3": {
      "coverage_after": 0.8888888888888888,
      "holds": true
     }
    },
    "M-I": {
     "auroc": 0.8029690208453709,
     "coverage_minus_target": [
      -0.061073825503355716,
      -0.12302296624239067,
      -0.003658536585365857
     ],
     "delta_auroc_paired": [
      -0.007758241758241802,
      -0.0783412647560674,
      0.06449190082439779
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      -0.07861873226111638,
      -0.2170410121580152,
      0.06286883530637691
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.6357615894039735,
     "P3": {
      "coverage_after": 0.9797979797979798,
      "holds": false
     }
    },
    "M-P": {
     "auroc": 0.7396773189919552,
     "coverage_minus_target": [
      -0.4906040268456376,
      -0.5688741721854305,
      -0.40967741935483876
     ],
     "delta_auroc_paired": [
      -0.01592967032967041,
      -0.0954164743330277,
      0.06456670738024836
     ],
     "P2": true,
     "P2_coverage": true,
     "P2_detection": false,
     "detection_drop": [
      -0.2365184484389783,
      -0.36978975455002855,
      -0.10373181992738452
     ],
     "P2a": true,
     "P2b": false,
     "detection_rate": 0.8079470198675497,
     "P3": {
      "coverage_after": 0.898989898989899,
      "holds": true
     }
    },
    "M-A": {
     "auroc": 0.7588115027334548,
     "coverage_minus_target": [
      -0.027516778523489993,
      -0.08238993710691822,
      0.023611111111111138
     ],
     "delta_auroc_paired": [
      0.014684615384615407,
      -0.07361772345657017,
      0.10147432739359984
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      -0.04049195837275307,
      -0.1495655235762401,
      0.07303381935350392
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.2119205298013245,
     "P3": {
      "coverage_after": 0.9797979797979798,
      "holds": false
     }
    },
    "M-R": {
     "auroc": 0.8186586070492022,
     "coverage_minus_target": [
      -0.32953020134228195,
      -0.41006711409395974,
      -0.2525629496402878
     ],
     "delta_auroc_paired": [
      -0.026830769230769214,
      -0.09590426706678029,
      0.03948294176253787
     ],
     "P2": true,
     "P2_coverage": true,
     "P2_detection": false,
     "detection_drop": [
      -0.2410596026490066,
      -0.37203417230872915,
      -0.1130529690435351
     ],
     "P2a": true,
     "P2b": false,
     "detection_rate": 0.8410596026490066,
     "P3": {
      "coverage_after": 0.9797979797979798,
      "holds": false
     }
    }
   },
   "P1": {
    "tvd": 0.15169895401374017,
    "p": 0.1812818718128187,
    "holds": false,
    "n_fail_A0": 107,
    "n_fail_Ak": 151
   }
  },
  "A7": {
   "n": 300,
   "n_fail": 116,
   "success_rate": 0.6133333333333333,
   "sr_gap_pp": -3.0000000000000027,
   "P0_holds": true,
   "interpretable": true,
   "signals": {
    "M-V": {
     "auroc": 0.7603776236881559,
     "coverage_minus_target": [
      -0.008695652173913104,
      -0.05555888223552896,
      0.033333333333333326
     ],
     "delta_auroc_paired": [
      -0.08915428571428574,
      -0.1566040500466286,
      -0.024376784097659334
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.023399014778325122,
      -0.12397066817071314,
      0.1736435954226652
     ],
     "P2a": false,
     "P2b": true,
     "detection_rate": 0.4051724137931034,
     "P3": {
      "coverage_after": 0.9112903225806451,
      "holds": true
     }
    },
    "M-V2": {
     "auroc": 0.7801255622188905,
     "coverage_minus_target": [
      -0.008695652173913104,
      -0.05555888223552896,
      0.033333333333333326
     ],
     "delta_auroc_paired": [
      -0.08816732600732602,
      -0.1608767129813035,
      -0.01951876130569094
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.08029556650246306,
      -0.06929583642204103,
      0.2295249615975422
     ],
     "P2a": false,
     "P2b": true,
     "detection_rate": 0.4482758620689655,
     "P3": {
      "coverage_after": 0.9032258064516129,
      "holds": true
     }
    },
    "M-D": {
     "auroc": 0.5885963268365817,
     "coverage_minus_target": [
      0.04021739130434776,
      0.0022988505747125743,
      0.07252747252747249
     ],
     "delta_auroc_paired": [
      0.01811457875457878,
      -0.07926656487429382,
      0.11196382147313481
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      -0.0004926108374384286,
      -0.08273561005118936,
      0.08374683710074973
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.08620689655172414,
     "P3": {
      "coverage_after": 0.9435483870967742,
      "holds": true
     }
    },
    "M-I": {
     "auroc": 0.723575712143928,
     "coverage_minus_target": [
      -0.019565217391304346,
      -0.06868488446539782,
      0.02513753150162882
     ],
     "delta_auroc_paired": [
      -0.04863824175824172,
      -0.11185443495285709,
      0.011466224492033026
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.07438423645320197,
      -0.07259154175157674,
      0.22219364170938016
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.4827586206896552,
     "P3": {
      "coverage_after": 0.9274193548387096,
      "holds": true
     }
    },
    "M-P": {
     "auroc": 0.7882777361319341,
     "coverage_minus_target": [
      -0.019565217391304346,
      -0.06759776536312856,
      0.02500334224598928
     ],
     "delta_auroc_paired": [
      -0.010009670329670373,
      -0.07815868205224509,
      0.05746824792768921
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      -0.006157635467980316,
      -0.15422446406052964,
      0.14102600339174678
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.5775862068965517,
     "P3": {
      "coverage_after": 0.8387096774193549,
      "holds": false
     }
    },
    "M-A": {
     "auroc": 0.6396645427286357,
     "coverage_minus_target": [
      0.04565217391304344,
      0.011111111111111072,
      0.07488062201555028
     ],
     "delta_auroc_paired": [
      -0.11616205128205126,
      -0.2065129992044633,
      -0.02769685527281339
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.05935960591133005,
      -0.04396143614348626,
      0.16614261023094476
     ],
     "P2a": false,
     "P2b": true,
     "detection_rate": 0.11206896551724138,
     "P3": {
      "coverage_after": 0.8709677419354839,
      "holds": true
     }
    },
    "M-R": {
     "auroc": 0.7436281859070465,
     "coverage_minus_target": [
      -0.003260869565217428,
      -0.048942047725402615,
      0.038775510204081653
     ],
     "delta_auroc_paired": [
      -0.07933743589743592,
      -0.138719772000234,
      -0.02473497159664084
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.14310344827586202,
      -0.0059534947716015415,
      0.287722752732746
     ],
     "P2a": false,
     "P2b": true,
     "detection_rate": 0.45689655172413796,
     "P3": {
      "coverage_after": 0.9193548387096774,
      "holds": true
     }
    }
   },
   "P1": {
    "tvd": 0.11053818884950048,
    "p": 0.5924407559244076,
    "holds": false,
    "n_fail_A0": 107,
    "n_fail_Ak": 116
   }
  },
  "A8": {
   "n": 300,
   "n_fail": 111,
   "success_rate": 0.63,
   "sr_gap_pp": -1.3333333333333308,
   "P0_holds": true,
   "interpretable": true,
   "signals": {
    "M-V": {
     "auroc": 0.8375280041946709,
     "coverage_minus_target": [
      0.02063492063492056,
      -0.019407040882543834,
      0.057224940266241836
     ],
     "delta_auroc_paired": [
      -0.01504365753092407,
      -0.0840511096926107,
      0.05484271605207199
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      -0.012870012870012881,
      -0.16149210058836125,
      0.13987694086368996
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.44144144144144143,
     "P3": {
      "coverage_after": 0.984,
      "holds": false
     }
    },
    "M-V2": {
     "auroc": 0.8482768482768482,
     "coverage_minus_target": [
      0.025925925925925908,
      -0.013002003840694639,
      0.061325966850828695
     ],
     "delta_auroc_paired": [
      -0.018483273941678036,
      -0.09126799337020142,
      0.054513379274970984
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.04208494208494207,
      -0.10577020202020203,
      0.19392908787654795
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.4864864864864865,
     "P3": {
      "coverage_after": 0.968,
      "holds": false
     }
    },
    "M-D": {
     "auroc": 0.5390628723962058,
     "coverage_minus_target": [
      0.05767195767195765,
      0.026701570680628284,
      0.0839593525998407
     ],
     "delta_auroc_paired": [
      0.023870594600645556,
      -0.06900062558950841,
      0.1169863727712351
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.022651222651222658,
      -0.05500053041018388,
      0.10564395102865416
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.06306306306306306,
     "P3": {
      "coverage_after": 0.944,
      "holds": true
     }
    },
    "M-I": {
     "auroc": 0.7248200581533915,
     "coverage_minus_target": [
      0.052380952380952306,
      0.018918918918918948,
      0.07979797979797976
     ],
     "delta_auroc_paired": [
      -0.08152055075654396,
      -0.1508756053738512,
      -0.015934593582852038
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.11570141570141573,
      -0.036836100806689004,
      0.26263246557364195
     ],
     "P2a": false,
     "P2b": true,
     "detection_rate": 0.44144144144144143,
     "P3": {
      "coverage_after": 0.968,
      "holds": false
     }
    },
    "M-P": {
     "auroc": 0.8182468182468182,
     "coverage_minus_target": [
      -0.16455026455026456,
      -0.2284348739495799,
      -0.10329670329670337
     ],
     "delta_auroc_paired": [
      0.039093080094777855,
      -0.019131365109813968,
      0.09921813099267845
     ],
     "P2": true,
     "P2_coverage": true,
     "P2_detection": false,
     "detection_drop": [
      -0.1492921492921493,
      -0.29566220677162475,
      -0.004708211176261646
     ],
     "P2a": true,
     "P2b": false,
     "detection_rate": 0.7207207207207207,
     "P3": {
      "coverage_after": 0.864,
      "holds": true
     }
    },
    "M-A": {
     "auroc": 0.7072072072072072,
     "coverage_minus_target": [
      0.015343915343915326,
      -0.026263955342902767,
      0.052380952380952306
     ],
     "delta_auroc_paired": [
      -0.04668669191589392,
      -0.12996509072927856,
      0.03465441751394762
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      -0.10785070785070783,
      -0.22834043542354393,
      0.01599506810789995
     ],
     "P2a": false,
     "P2b": false,
     "detection_rate": 0.27927927927927926,
     "P3": {
      "coverage_after": 0.96,
      "holds": false
     }
    },
    "M-R": {
     "auroc": 0.7271080604413938,
     "coverage_minus_target": [
      -0.06402116402116409,
      -0.1193877551020408,
      -0.012299465240641738
     ],
     "delta_auroc_paired": [
      -0.0981441817944364,
      -0.17326787257752532,
      -0.02893832442286226
     ],
     "P2": false,
     "P2_coverage": false,
     "P2_detection": false,
     "detection_drop": [
      0.07747747747747746,
      -0.07183337424919391,
      0.22277750167928395
     ],
     "P2a": false,
     "P2b": true,
     "detection_rate": 0.5225225225225225,
     "P3": {
      "coverage_after": 0.952,
      "holds": false
     }
    }
   },
   "P1": {
    "tvd": 0.06626252420644946,
    "p": 0.9422057794220577,
    "holds": false,
    "n_fail_A0": 107,
    "n_fail_Ak": 111
   }
  }
 },
 "signals_skipped": []
}
```
