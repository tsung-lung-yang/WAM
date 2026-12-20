"""Compute P0 / P1 / P2 / P2a / P2b / P3 from a rollouts.jsonl file.

Usage: python scripts/analyze.py rollouts.jsonl [--n-boot 10000] [--out report.json]
Definitions follow prereg/PREREGISTRATION.md sections 8-9.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wamaudit import metrics as M  # noqa: E402
from wamaudit.schema import SIGNALS, load_rollouts  # noqa: E402

TARGET = 0.90
MIN_FAILURES = 60


def fmt(p, lo, hi):
    return f"{p:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def analyze(rows, n_boot=10000, seed=20261217, fit_rows=None):
    """fit_rows: optional A0 fit rollouts to calibrate thresholds on (used by interim peeks, where
    `rows` holds only the episodes finished so far but thresholds should match the final analysis)."""
    by = {}
    for r in rows:
        by.setdefault(r["setting"], {})[r["rollout_id"]] = r
    a0 = by["A0"]
    a0_fit = fit_rows if fit_rows is not None else [r for r in a0.values() if r["split"] == "fit"]
    a0_eval = [r for r in a0.values() if r["split"] == "eval"]
    eval_ids = sorted(r["rollout_id"] for r in a0_eval)
    report = {"A0": {"n_eval": len(a0_eval),
                     "success_rate": float(np.mean([r["success"] for r in a0_eval])),
                     "n_fail_eval": int(sum(not r["success"] for r in a0_eval))},
              "signals_A0": {}, "settings": {}}

    sigs = [s for s in SIGNALS if all(s in r["scores"] and not np.isnan(r["scores"][s]) for r in rows)]
    report["signals_skipped"] = [s for s in SIGNALS if s not in sigs]
    taus = {}
    for sig in sigs:
        cal = [r["scores"][sig] for r in a0_fit if r["success"]]
        taus[sig] = M.conformal_threshold(cal, TARGET)
        s = np.array([r["scores"][sig] for r in a0_eval])
        y = np.array([not r["success"] for r in a0_eval])
        report["signals_A0"][sig] = {
            "tau": taus[sig], "n_cal_success": len(cal),
            "auroc": M.bootstrap_ci(lambda i: M.auroc(s[i], y[i]), len(s), n_boot, seed),
            "coverage": M.bootstrap_ci(lambda i: M.coverage(s[i][~y[i]], taus[sig]), len(s), n_boot, seed),
            "detection_rate": float(np.mean(s[y] > taus[sig])) if y.any() else float("nan"),
        }

    for k in [x for x in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9") if x in by]:
        ak = list(by[k].values())
        sr0 = np.mean([r["success"] for r in a0.values()])
        srk = np.mean([r["success"] for r in ak])
        n_fail = int(sum(not r["success"] for r in ak))
        out = {"n": len(ak), "n_fail": n_fail, "success_rate": float(srk),
               "sr_gap_pp": float(100 * (srk - sr0)),
               "P0_holds": bool(abs(srk - sr0) <= 0.03 + 1e-9),
               "interpretable": bool(n_fail >= MIN_FAILURES and report["A0"]["n_fail_eval"] >= MIN_FAILURES),
               "signals": {}}

        fa = [r["failure_type"] for r in a0.values() if not r["success"]]
        fb = [r["failure_type"] for r in ak if not r["success"]]
        if fa and fb and all(fa) and all(fb):
            d, p = M.tvd_permutation_test(fa, fb, 10000, seed)
            out["P1"] = {"tvd": d, "p": p, "holds": bool(d >= 0.15 and p < 0.05),
                         "n_fail_A0": len(fa), "n_fail_Ak": len(fb)}

        paired = [(a0[i], by[k][i]) for i in eval_ids if i in by[k]]
        y0 = np.array([not a["success"] for a, _ in paired])
        yk = np.array([not b["success"] for _, b in paired])
        for sig in sigs:
            s = np.array([r["scores"][sig] for r in ak])
            y = np.array([not r["success"] for r in ak])
            cov = M.bootstrap_ci(lambda i: M.coverage(s[i][~y[i]], taus[sig]) - TARGET, len(s), n_boot, seed)
            s0 = np.array([a["scores"][sig] for a, _ in paired])
            sk = np.array([b["scores"][sig] for _, b in paired])
            dauc = M.bootstrap_ci(lambda i: M.auroc(sk[i], yk[i]) - M.auroc(s0[i], y0[i]),
                                  len(paired), n_boot, seed)
            p2_cov = abs(cov[0]) >= 0.15 and not (cov[1] <= 0 <= cov[2])
            # second direction (amended 2026-12-18): the inherited threshold catches fewer failures.
            # A0 eval and Ak failures are different rollouts, so the two sides are resampled independently.
            s0e = np.array([r["scores"][sig] for r in a0_eval])
            y0e = np.array([not r["success"] for r in a0_eval])
            rng = np.random.default_rng(seed)

            def det(sc, yy):
                return float(np.mean(sc[yy] > taus[sig])) if yy.any() else float("nan")

            draws = []
            for _ in range(n_boot):
                i, j = rng.integers(0, len(s0e), len(s0e)), rng.integers(0, len(s), len(s))
                draws.append(det(s0e[i], y0e[i]) - det(s[j], y[j]))
            dlo, dhi = np.nanquantile(draws, [0.025, 0.975]) if not np.all(np.isnan(draws)) else (np.nan, np.nan)
            drop = (det(s0e, y0e) - det(s, y), float(dlo), float(dhi))
            p2_det = drop[0] >= 0.15 and drop[1] > 0
            p2 = p2_cov or p2_det
            res = {"auroc": M.auroc(s, y), "coverage_minus_target": cov,
                   "delta_auroc_paired": dauc, "P2": bool(p2),
                   "P2_coverage": bool(p2_cov), "P2_detection": bool(p2_det), "detection_drop": drop,
                   "P2a": bool(p2 and abs(dauc[0]) < 0.05),
                   "P2b": bool(dauc[0] <= -0.05 and dauc[2] < 0),
                   "detection_rate": float(np.mean(s[y] > taus[sig])) if y.any() else float("nan")}
            # P3: quantile alignment fitted on 100 unlabeled Ak rollouts, tested on the rest
            order = np.random.default_rng(seed).permutation(len(s))
            ref, rest = order[:100], order[100:]
            if len(rest) and (~y[rest]).any():
                src = [r["scores"][sig] for r in a0_fit]
                g = M.quantile_align(s[ref], src)
                c = M.coverage(g(s[rest][~y[rest]]), taus[sig])
                res["P3"] = {"coverage_after": c, "holds": bool(abs(c - TARGET) <= 0.05)}
            out["signals"][sig] = res
        report["settings"][k] = out
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rollouts")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = analyze(load_rollouts(a.rollouts), a.n_boot)
    text = json.dumps(rep, indent=2, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text)
    print(text)
