"""Rollout-level monitor scores (higher = more failure-like) from per-chunk recordings."""
import numpy as np

READOUTS = ("first_T_mean", "first_half_T_mean", "at_half_T", "at_T")


def readout(v, T, how):
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return float("nan")
    if how == "first_T_mean":
        return float(v[:T].mean())
    if how == "first_half_T_mean":
        return float(v[: max(1, T // 2)].mean())
    if how == "at_T":
        return float(v[min(T, len(v)) - 1])
    if how == "at_half_T":
        return float(v[min(max(1, T // 2), len(v)) - 1])
    raise ValueError(how)


def value_rise(v, T):
    v = np.asarray(v, dtype=float)[:T]
    return float(v[-1] - v[0]) if len(v) > 1 else float("nan")


def window_T(rows):
    """Median chunk count of successful rollouts (computed on A0 fit only by the caller)."""
    n = [r["n_chunks"] for r in rows if r["success"] and r["n_chunks"] > 0]
    return int(np.median(n)) if n else 16


def motion_chunks(z, cam=0):
    """Per-chunk latent change magnitudes for one camera (0 = wrist, 1 = third-person).
    imagined[c] = RMS(predicted next observation - current observation)   (length C)
    real[c]     = RMS(next observation - current observation)             (length C - 1)"""
    try:
        P = np.asarray(z["pred_latent"], dtype=np.float32)
        O = np.asarray(z["obs_latent"], dtype=np.float32)
        if P.ndim != 5 or len(P) == 0 or P.shape != O.shape:
            return [], []
        ax = (1, 2, 3)
        imag = np.sqrt(np.mean(np.square(P[:, :, cam] - O[:, :, cam]), axis=ax))
        real = np.sqrt(np.mean(np.square(O[1:, :, cam] - O[:-1, :, cam]), axis=ax)) if len(O) > 1 else np.zeros(0)
        return imag.tolist(), real.tolist()
    except Exception:
        return [], []


class Probe:
    """Standardise -> PCA -> L2 logistic regression (Newton). numpy only."""

    def __init__(self, n_pc=16, l2=1.0, iters=50):
        self.n_pc, self.l2, self.iters = n_pc, l2, iters

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        A = (X - self.mu) / self.sd
        _, _, vt = np.linalg.svd(A, full_matrices=False)
        self.vt = vt[: min(self.n_pc, len(vt))]
        A = A @ self.vt.T
        self.s = A.std(0) + 1e-6
        A = np.c_[A / self.s, np.ones(len(A))]
        w = np.zeros(A.shape[1])
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
            H = A.T @ (A * (p * (1 - p))[:, None]) + self.l2 * np.eye(len(w))
            w = w - np.linalg.solve(H, A.T @ (p - y) + self.l2 * w)
        self.w = w
        return self

    def score(self, X):
        A = ((np.asarray(X, float) - self.mu) / self.sd) @ self.vt.T
        return np.c_[A / self.s, np.ones(len(A))] @ self.w


def score_rows(rows, features, how="first_T_mean", n_pc=16, probe_window="T", motion_how="first_T_mean"):
    """rows: rollouts.jsonl dicts for all settings. features: key -> [C, D] array or None,
    key = (rollout_id, setting). Fits T and the probe on A0 fit only. Returns (T, info)
    and writes r["scores"] in place."""
    a0_fit = [r for r in rows if r["setting"] == "A0" and r["split"] == "fit"]
    T = window_T(a0_fit)

    W = T if probe_window == "T" else max(1, T // 2)

    def pooled(r):
        z = features.get((r["rollout_id"], r["setting"]))
        return None if z is None or np.ndim(z) != 2 or len(z) == 0 else np.asarray(z[:W], float).mean(0)

    probe, info = None, {"T": T, "readout": how, "probe": "not fitted", "probe_window_chunks": W}
    Xy = [(pooled(r), not r["success"]) for r in a0_fit]
    Xy = [(x, y) for x, y in Xy if x is not None]
    if len(Xy) >= 20 and 0 < sum(y for _, y in Xy) < len(Xy):
        probe = Probe(n_pc=n_pc).fit(np.stack([x for x, _ in Xy]), [y for _, y in Xy])
        info["probe"] = f"fitted on {len(Xy)} A0 fit rollouts ({sum(y for _, y in Xy)} failures)"
    for r in rows:
        x = pooled(r)
        r["scores"] = {
            "M-V": -readout(r.get("chunk_value", []), T, how),
            "M-D": readout(r.get("chunk_md", []), T, how),
            "M-A": readout(r.get("chunk_action_var", []), T, how),
            "M-P": float(probe.score(x[None])[0]) if probe is not None and x is not None else float("nan"),
            # value rise over the window (end minus start): a small rise is failure-like
            "M-V2": -value_rise(r.get("chunk_value", []), T),
            # little imagined change / little real change = more failure-like
            "M-I": -readout(r.get("chunk_imag", []), T, motion_how),
            "M-R": -readout(r.get("chunk_real", []), T, motion_how),
        }
    return T, info
