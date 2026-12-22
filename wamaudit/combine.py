"""Combined monitors (WAM-Guard v1 and v2) as one implementation used by the design and second-suite scripts.
All signals: higher = more failure-like. 'fit' = A0 fit split; 'u' = unlabeled episodes run under both settings."""
import numpy as np

from . import metrics as M

GATE = 0.07
QS = np.arange(5, 55, 5)
FULL, BUILTIN = ("M-V2", "M-I", "M-P"), ("M-V2", "M-I")


def lower_map(rt, rs):
    qt, qs = np.percentile(rt, QS), np.percentile(rs, QS)
    if np.ptp(qt) < 1e-12:
        return lambda x: np.asarray(x, float) + (np.median(rs) - np.median(rt))
    a = float(np.clip(np.polyfit(qt, qs, 1)[0], 0.5, 2.0))
    b = float(np.mean(qs - a * qt))
    return lambda x: a * np.asarray(x, float) + b


class Combined:
    def __init__(self, fit, success):
        """fit: {signal: scores on the A0 fit split}; success: bool array."""
        ok = np.asarray(success, bool)
        self.mu = {s: float(np.mean(fit[s])) for s in FULL}
        self.sd = {s: float(np.std(fit[s]) + 1e-9) for s in FULL}
        self.tau_probe = M.conformal_threshold(np.asarray(fit["M-P"])[ok], 0.90)
        self.tau = {p: M.conformal_threshold(self.mean(fit, p)[ok], 0.90) for p in (FULL, BUILTIN)}

    def mean(self, x, parts):
        return np.mean([(np.asarray(x[s], float) - self.mu[s]) / self.sd[s] for s in parts], 0)

    def flagged(self, probe_here, probe_a0):
        """Label-free check on the same unlabeled episodes: change of the probe's alarm rate."""
        t = self.tau_probe
        return abs(float(np.mean(np.asarray(probe_here) > t)) - float(np.mean(np.asarray(probe_a0) > t))) >= GATE

    def v1(self, x, u_here=None, u_a0=None):
        """probe repaired by lower-half alignment when flagged. Returns (scores, threshold, flagged)."""
        f = u_here is not None and self.flagged(u_here["M-P"], u_a0["M-P"])
        if f:
            x = dict(x, **{"M-P": lower_map(u_here["M-P"], u_a0["M-P"])(x["M-P"])})
        return self.mean(x, FULL), self.tau[FULL], f

    def v2(self, x, u_here=None, u_a0=None):
        """probe left out when flagged; the built-in pair has its own A0 threshold."""
        f = u_here is not None and self.flagged(u_here["M-P"], u_a0["M-P"])
        p = BUILTIN if f else FULL
        return self.mean(x, p), self.tau[p], f
