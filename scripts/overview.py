"""What changed under an accelerated setting, beyond the success rate? One table per finished run, against A0.

Exploratory, CPU only, read-only. Facets:
  1. outcome per episode: flips in both directions (is the success gap more than run-to-run noise?), per task
  2. effort: queries needed by episodes that succeed under both
  3. action smoothness: mean step-to-step change inside the executed chunks
  4. sampling diversity: the two-sample action difference (the raw quantity behind M-A), all queries and first query
  5. world-model error: predicted next latent against the latent actually observed at the next query (M-D quantity)
  6. monitors: AUROC of every signal here against A0, with a bootstrap interval for the difference;
     coverage and detection at the threshold inherited from A0 (same definition as the pipeline)

    python scripts/overview.py                    # every finished run of the tag
    python scripts/overview.py --runs A1_1step A2_5bit --n-boot 2000

None of this is a registered test. Many numbers are printed; expect a few to look large by chance.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="*", default=None)
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--min-rollouts", type=int, default=30)
ap.add_argument("--fake", action="store_true", help="read the synthetic runs written by run_main.py --fake (testing)")
A = ap.parse_args()
sys.argv = [sys.argv[0]] + (["--fake"] if A.fake else [])  # run_main parses its own arguments on import
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_main as RM  # noqa: E402
from wamaudit import metrics as M  # noqa: E402

RNG = np.random.default_rng(20261219)
SIG = ["M-V", "M-V2", "M-I", "M-P", "M-D", "M-A", "M-R"]
LABEL = {"M-V": "value at T", "M-V2": "value rise", "M-I": "imagined change", "M-P": "probe", "M-D": "imagined-vs-real error",
         "M-A": "sample disagreement", "M-R": "real change (control)"}


def sd_shift(x0, x1):
    x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
    x0, x1 = x0[np.isfinite(x0)], x1[np.isfinite(x1)]
    return float((x1.mean() - x0.mean()) / (x0.std() + 1e-12)) if len(x0) > 4 and len(x1) > 4 else float("nan")


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2.0 ** n
    return min(1.0, 2 * p)


def q(x, ps=(10, 50, 90)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, p)) for p in ps] if len(x) else [float("nan")] * len(ps)


def per_episode(variant, r, T):
    """Raw per-episode quantities from the saved arrays."""
    z = RM.arrays(variant, r)
    out = dict(smooth=np.nan, pair_all=[], pair_first=np.nan, wm_err=np.nan)
    if z is None:
        return out
    try:
        a = np.asarray(z["actions"], np.float32)[:T]
        if a.ndim == 3 and a.shape[1] > 1:
            out["smooth"] = float(np.abs(np.diff(a[:, :, :6], axis=1)).mean())
    except Exception:
        pass
    try:
        pv = np.asarray(z["action_pair_var"], float)
        out["pair_all"] = list(pv[:T])
        out["pair_first"] = float(pv[0]) if len(pv) else np.nan
    except Exception:
        pass
    try:
        P, O = np.asarray(z["pred_latent"], np.float32), np.asarray(z["obs_latent"], np.float32)
        n = min(len(P), len(O) - 1, T)
        if n >= 1:
            out["wm_err"] = float(np.sqrt(np.mean(np.square(P[:n] - O[1:n + 1]))))
    except Exception:
        pass
    return out


runs = A.runs
if runs is None:
    runs = sorted(p.name[len(RM.TAG) + 1:] for p in RM.RUNS.glob(f"{RM.TAG}_A*")
                  if not p.name.endswith("_check") and p.name != f"{RM.TAG}_A0")
print(f"tag {RM.TAG}. EXPLORATORY overview; shift/sd = (here - A0) / sd of A0 across episodes.\n")

for run in runs:
    if len(RM.load(run)) < A.min_rollouts:
        print(f"=== {run}: fewer than {A.min_rollouts} rollouts, skipped ===\n")
        continue
    name = run[:2]
    rows, info = RM.scored({"A0": "A0", name: run})
    T = info["T"]
    a0 = {r["rollout_id"]: r for r in rows if r["setting"] == "A0"}
    b = {r["rollout_id"]: r for r in rows if r["setting"] == name and not r.get("first_chunk_only")}
    ids = sorted(set(a0) & set(b))
    print(f"=== {run}: {len(ids)} episodes shared with A0 (window T = {T} queries) ===")

    # 1. outcomes
    ss = sum(a0[i]["success"] and b[i]["success"] for i in ids)
    sf = sum(a0[i]["success"] and not b[i]["success"] for i in ids)
    fs = sum((not a0[i]["success"]) and b[i]["success"] for i in ids)
    ff = len(ids) - ss - sf - fs
    print(f"\n1. outcomes   success A0 {(ss + sf) / len(ids):.3f}, here {(ss + fs) / len(ids):.3f}, gap {100 * (fs - sf) / len(ids):+.1f} points")
    print(f"   both succeed {ss} | A0 only {sf} | here only {fs} | both fail {ff}")
    print(f"   flips: {sf} lost against {fs} gained; sign test on the {sf + fs} flipped episodes p = {binom_two_sided(min(sf, fs), sf + fs):.3f}")
    print("   (many flips in both directions = the same nominal episode is not reproducible run to run; the net gap is then partly noise)")
    tasks = sorted({a0[i]["task_id"] for i in ids})
    print("   per task  " + " ".join(f"t{int(t):02d}" for t in tasks))
    for lab, d in (("A0  ", a0), ("here", b)):
        print(f"   {lab}      " + " ".join(f"{100 * np.mean([d[i]['success'] for i in ids if a0[i]['task_id'] == t]):3.0f}" for t in tasks))
    print("   gap       " + " ".join(f"{100 * (np.mean([b[i]['success'] for i in ids if a0[i]['task_id'] == t]) - np.mean([a0[i]['success'] for i in ids if a0[i]['task_id'] == t])):+3.0f}" for t in tasks))

    # 2-5. raw quantities
    ea = {i: per_episode("A0", a0[i], T) for i in ids}
    eb = {i: per_episode(run, b[i], T) for i in ids}
    both = [i for i in ids if a0[i]["success"] and b[i]["success"]]
    na = np.array([len(a0[i].get("chunk_value", [])) for i in both], float)
    nb = np.array([len(b[i].get("chunk_value", [])) for i in both], float)
    if len(both) >= 10:
        d = nb - na
        boot = [d[RNG.integers(0, len(d), len(d))].mean() for _ in range(A.n_boot)]
        print(f"\n2. effort      queries to success, episodes that succeed under both (n = {len(both)}): A0 {na.mean():.2f}, here {nb.mean():.2f}, "
              f"difference {d.mean():+.2f} [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]")
    sa, sb = [ea[i]["smooth"] for i in ids], [eb[i]["smooth"] for i in ids]
    print(f"\n3. smoothness  mean step-to-step action change: A0 {np.nanmean(sa):.4f}, here {np.nanmean(sb):.4f}, shift/sd {sd_shift(sa, sb):+.2f}  (higher = jerkier)")

    pa = np.array([v for i in ids for v in ea[i]["pair_all"]], float)
    pb = np.array([v for i in ids for v in eb[i]["pair_all"]], float)
    if len(pa) and len(pb):
        qa, qb = q(pa), q(pb)
        fa, fb = [ea[i]["pair_first"] for i in ids], [eb[i]["pair_first"] for i in ids]
        la, lb = np.log10(np.asarray(fa, float) + 1e-12), np.log10(np.asarray(fb, float) + 1e-12)
        print(f"\n4. sampling diversity (two-sample action difference; first {T} queries)")
        print(f"   all queries   10/50/90th percentile: A0 {qa[0]:.2e} {qa[1]:.2e} {qa[2]:.2e} | here {qb[0]:.2e} {qb[1]:.2e} {qb[2]:.2e} | median ratio here/A0 {qb[1] / max(qa[1], 1e-30):.3f}")
        print(f"   exactly zero: A0 {np.mean(pa == 0):.3f}, here {np.mean(pb == 0):.3f}   (near 1.000 would mean the two samples are identical: an implementation problem, not a finding)")
        print(f"   first query   median A0 {np.nanmedian(fa):.2e}, here {np.nanmedian(fb):.2e}; shift of log10 in A0 sd units {sd_shift(la, lb):+.2f}"
              "   <- what a first-query scout with two samples would have seen")
    else:
        print("\n4. sampling diversity: not recorded for one of the runs")

    wa, wb = [ea[i]["wm_err"] for i in ids], [eb[i]["wm_err"] for i in ids]
    print(f"\n5. world-model error (predicted next latent vs the one observed): A0 {np.nanmean(wa):.4f}, here {np.nanmean(wb):.4f}, shift/sd {sd_shift(wa, wb):+.2f}")

    # 6. monitors
    ev = [i for i in ids if a0[i]["split"] == "eval"]
    fit_ok = [r for r in rows if r["setting"] == "A0" and r["split"] == "fit" and r["success"]]
    print(f"\n6. monitors on eval episodes (n = {len(ev)}; failures A0 {sum(not a0[i]['success'] for i in ev)}, here {sum(not b[i]['success'] for i in ev)})")
    print(f"   {'signal':<6}{'':<24}{'AUROC A0':>9}{'here':>7}{'diff [95% CI]':>26} | {'coverage A0':>11}{'here':>6} | {'detection A0':>12}{'here':>6}")
    eva = np.array(ev)
    for s in SIG:
        xa = np.array([a0[i]["scores"][s] for i in ev], float)
        xb = np.array([b[i]["scores"][s] for i in ev], float)
        ya = np.array([not a0[i]["success"] for i in ev])
        yb = np.array([not b[i]["success"] for i in ev])
        if not (np.isfinite(xa).all() and np.isfinite(xb).all()):
            print(f"   {s:<6}{LABEL[s]:<24} not available")
            continue
        au_a, au_b = M.auroc(xa, ya), M.auroc(xb, yb)
        diffs = []
        for _ in range(A.n_boot):
            k = RNG.integers(0, len(eva), len(eva))
            da, db_ = M.auroc(xa[k], ya[k]), M.auroc(xb[k], yb[k])
            if np.isfinite(da) and np.isfinite(db_):
                diffs.append(db_ - da)
        lo, hi = (np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)) if diffs else (float("nan"),) * 2
        fs_ = [r["scores"][s] for r in fit_ok if np.isfinite(r["scores"][s])]
        if len(fs_) >= 10:
            tau = M.conformal_threshold(fs_, 0.90)
            cov = lambda x, y: M.coverage(x[~y], tau) if (~y).any() else float("nan")
            det = lambda x, y: 1 - M.coverage(x[y], tau) if y.any() else float("nan")
            tail = f" | {cov(xa, ya):>11.3f}{cov(xb, yb):>6.3f} | {det(xa, ya):>12.3f}{det(xb, yb):>6.3f}"
        else:
            tail = ""
        flag = "  *" if np.isfinite(lo) and (lo > 0 or hi < 0) else ""
        print(f"   {s:<6}{LABEL[s]:<24}{au_a:>9.3f}{au_b:>7.3f}{au_b - au_a:>+9.3f} [{lo:+.3f}, {hi:+.3f}]{tail}{flag}")
    print("   * = interval for the AUROC difference excludes 0 (episodes resampled jointly; 7 signals, so one * by chance is unremarkable")
    print("   (eval-split episodes only; run_main.py --peek uses all rollouts of the accelerated run, so its numbers differ slightly)\n")
