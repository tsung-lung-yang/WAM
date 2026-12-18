"""Statistics registered in prereg/PREREGISTRATION.md. numpy only."""
import math

import numpy as np

FAILURE_TYPES = ["timeout_stall", "grasp_fail", "drop", "wrong_object",
                 "collision", "placement", "other"]


def _ranks(x):
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    return (cum - (counts - 1) / 2.0)[inv]


def auroc(scores, is_failure):
    """P(score of a failure > score of a success), ties count 0.5."""
    s = np.asarray(scores, float)
    y = np.asarray(is_failure, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _ranks(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auroc_within(scores, is_failure, groups):
    """AUROC using only failure/success pairs from the same group (e.g. same task and perturbation).
    Removes the part of a pooled AUROC that comes from telling groups apart. Returns (auroc, n_pairs)."""
    s, y, g = np.asarray(scores, float), np.asarray(is_failure, bool), np.asarray(groups)
    num, den = 0.0, 0
    for k in np.unique(g):
        m = g == k
        n1, n0 = int(y[m].sum()), int((~y[m]).sum())
        if n1 and n0:
            num += auroc(s[m], y[m]) * n1 * n0
            den += n1 * n0
    return (num / den if den else float("nan")), den


def conformal_threshold(success_scores, target=0.90):
    """Split-conformal threshold: ceil((n+1)*target)-th smallest calibration score."""
    s = np.sort(np.asarray(success_scores, float))
    k = math.ceil((len(s) + 1) * target)
    return float("inf") if k > len(s) else float(s[k - 1])


def coverage(success_scores, tau):
    """Fraction of successful rollouts that do not raise an alarm."""
    s = np.asarray(success_scores, float)
    return float(np.mean(s <= tau)) if len(s) else float("nan")


def tvd(labels_a, labels_b, categories=FAILURE_TYPES):
    pa = np.array([sum(l == c for l in labels_a) for c in categories], float)
    pb = np.array([sum(l == c for l in labels_b) for c in categories], float)
    return float(0.5 * np.abs(pa / pa.sum() - pb / pb.sum()).sum())


def tvd_permutation_test(labels_a, labels_b, n_perm=10000, seed=0,
                         categories=FAILURE_TYPES):
    """Returns (observed TVD, p-value). Permutes setting labels over pooled failures."""
    idx = {c: i for i, c in enumerate(categories)}
    a = np.array([idx[l] for l in labels_a])
    b = np.array([idx[l] for l in labels_b])
    pooled = np.concatenate([a, b])
    na, k = len(a), len(categories)

    def stat(x, y):
        return 0.5 * np.abs(np.bincount(x, minlength=k) / len(x)
                            - np.bincount(y, minlength=k) / len(y)).sum()

    obs = stat(a, b)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(pooled)
        hits += stat(p[:na], p[na:]) >= obs - 1e-12
    return float(obs), (1 + hits) / (1 + n_perm)


def bootstrap_ci(stat_fn, n, n_boot=10000, seed=0, alpha=0.05):
    """stat_fn(index_array) -> float. Returns (point, lo, hi); NaN draws are dropped."""
    rng = np.random.default_rng(seed)
    point = stat_fn(np.arange(n))
    draws = np.array([stat_fn(rng.integers(0, n, n)) for _ in range(n_boot)])
    draws = draws[~np.isnan(draws)]
    if len(draws) == 0:
        return float(point), float("nan"), float("nan")
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def quantile_align(ref_target, ref_source):
    """Label-free recalibration (P3): map target-setting scores onto the source
    (A0) score distribution by matching quantiles. Returns a function."""
    t = np.sort(np.asarray(ref_target, float))
    s = np.sort(np.asarray(ref_source, float))
    qt = (np.arange(len(t)) + 0.5) / len(t)
    qs = (np.arange(len(s)) + 0.5) / len(s)

    def f(x):
        return np.interp(np.interp(np.asarray(x, float), t, qt), qs, s)
    return f


def treatment_check(cross_l2, within_l2, min_ratio=0.10):
    """cross_l2: A0 vs Ak action chunks, same observation, same initial noise.
    within_l2: A0 vs A0, same observation, different noise seeds."""
    ratio = float(np.mean(cross_l2) / np.mean(within_l2))
    return ratio, ratio > min_ratio
