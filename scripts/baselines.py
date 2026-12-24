"""Published failure detectors against WAM-Guard, on the stored episodes. CPU only; the GPU is hidden from this script.

Rules: prereg/BASELINES.md (written before any baseline was run on real episodes). Same episodes, same reading time and same
100 labelled A0 fit episodes as WAM-Guard; everything WAM-Guard needs is taken from scripts/clean_analysis.py itself.

  safe_mlp    SAFE (2506.09937): 2-layer MLP, hidden 256, per-query sigmoid summed over time, their L1-type loss
  safe_lstm   SAFE: 1-layer LSTM, hidden 256, sigmoid, cross-entropy at every query
  maha        Mahalanobis distance of the features to successful A0 queries, largest so far (feature part of VLA-FAIL, 2606.21386)
  future      mismatch between imagined and real next view (Ruan et al., 2605.07514; their Cosmos Policy signal)
  fiper_like  secondary: random network distillation AND action uncertainty (FIPER, 2510.09459) with 2 action samples, not 30-256

    python scripts/baselines.py --set explore | conf | goal
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
from itertools import product
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the simulator queue owns the GPU
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import torch
except ImportError:
    if os.environ.get("BASELINES_REEXEC"):
        raise
    # use the interpreter of the policy environment, which has torch
    print("torch is not in this Python; using the policy environment", file=sys.stderr, flush=True)
    sys.exit(subprocess.run(["uv", "run", "--extra", "cu128", "--group", "libero", "--python", "3.10", "python", str(Path(__file__).resolve()), *sys.argv[1:]],
                            cwd=os.path.expanduser("~/wam-accel-work/cosmos-policy"), env=dict(os.environ, BASELINES_REEXEC="1")).returncode)
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--set", choices=("explore", "conf", "goal", "object", "spatial", "robocasa"), required=True)
ap.add_argument("--all200", action="store_true")
ap.add_argument("--fake", action="store_true")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--epochs", type=int, default=1000)
A = ap.parse_args()
torch.set_num_threads(min(6, os.cpu_count() or 1))
PRIMARY, SECONDARY = ("safe_mlp", "safe_lstm", "maha", "future"), () if A.set == "robocasa" else ("fiper_like",)
NAME = dict(v1="WAM-Guard", safe_mlp="SAFE-MLP", safe_lstm="SAFE-LSTM", maha="Mahalanobis", future="Future match", fiper_like="FIPER-like", **{"M-P": "(our probe)"})

if not A.fake:
    git = lambda *a: subprocess.run(["git", *a], cwd=HERE.parent, capture_output=True, text=True).stdout.strip()
    for f in ("prereg/BASELINES.md", "scripts/baselines.py"):
        if not git("log", "-1", "--format=%h", "--", f) or git("status", "--porcelain", "--", f):
            sys.exit(f"{f} is not committed: the rules come first.")
# ------------------------------------------------------- WAM-Guard, episodes and refusals: exactly those of clean_analysis.py
argv, sys.argv = sys.argv, [str(HERE / "clean_analysis.py"), "--set", A.set, "--boot", "20"] + ["--all200"] * A.all200 + ["--fake"] * A.fake
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path(sys.argv[0], run_name="clean")
sys.argv = argv
M, D, SETS, E, T, R, LABEL, EFF = (G[k] for k in ("M", "D", "SETS", "E", "T", "R", "LABEL", "EFF"))
FIT = G["FIT"]
if R is None:
    sys.exit("too few fit episodes")
rng = np.random.default_rng(0)


def extra(d, rows, have):
    """adds per-query future mismatch and two-sample action spread to the episodes clean_analysis kept"""
    for r in rows:
        q = have.get(r["rollout_id"])
        if q is None or "mis" in q:
            continue
        z = np.load(d / "arrays" / f"{r['rollout_id']}__{r['setting']}.npz")
        P, O = np.asarray(z["pred_latent"], np.float32), np.asarray(z["obs_latent"], np.float32)
        g = q["lag"] = int(r.get("future_lag", 1))  # the imagined view is seen this many queries later (LIBERO 1, RoboCasa 2)
        q["mis"] = np.mean((P[:-g] - O[g:]) ** 2, axis=tuple(range(1, P.ndim))) if len(P) > g else np.zeros(0)  # imagined vs real view
        q["spread"] = np.asarray(r["chunk_action_var"], float)


for n in SETS:
    extra(*G["raw"][n], D[n])
if A.set == "conf":
    fd, fr = G["load"](G["RM"].TAG, "A0")
    extra(fd, fr, FIT)
fit = [q for q in FIT.values()]
ok = np.array([q["ok"] for q in fit])
mu, sd = (f(np.concatenate([q["f"] for q in fit]), 0) for f in (np.mean, np.std))
norm = lambda f: ((f - mu) / (sd + 1e-6)).astype(np.float32)
# SAFE only: rotate the features onto their first 256 principal directions, for training time on a CPU
_X = norm(np.concatenate([q["f"] for q in fit]))
_s, _V = np.linalg.svd(_X - _X.mean(0), full_matrices=False)[1:]
ROT = _V[:256].T / np.sqrt(np.mean(_s[:256] ** 2) / len(_X))
print(f"SAFE input: 256 of {len(mu)} directions keep {np.sum(_s[:256] ** 2) / np.sum(_s ** 2):.1%} of the feature variance", flush=True)


# ----------------------------------------------------------------------------------------------------------------- detectors
def pad(qs, h=None):
    L = [q["n"] if h is None else min(q["n"], h) for q in qs]
    X, K = np.zeros((len(qs), max(L), ROT.shape[1]), np.float32), np.zeros((len(qs), max(L)), np.float32)
    for i, (q, l) in enumerate(zip(qs, L)):
        X[i, :l], K[i, :l] = norm(q["f"][:l]) @ ROT, 1
    return torch.from_numpy(X), torch.from_numpy(K)


class Mlp(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))

    def forward(self, x):
        return torch.cumsum(torch.sigmoid(self.net(x))[..., 0], 1)

    def loss(self, x, k, y, w):
        s, t = self(x), torch.arange(1, x.shape[1] + 1, dtype=x.dtype)
        return ((y[:, None] * (t - s) + (1 - y[:, None]) * s) * k * w[:, None]).sum() / k.sum()


class Lstm(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.rnn, self.out = torch.nn.LSTM(d, 256, batch_first=True), torch.nn.Linear(256, 1)

    def logit(self, x):
        return self.out(self.rnn(x)[0])[..., 0]

    def forward(self, x):
        return torch.sigmoid(self.logit(x))

    def loss(self, x, k, y, w):
        l = torch.nn.functional.binary_cross_entropy_with_logits(self.logit(x), y[:, None].expand(k.shape), reduction="none")
        return (l * k * w[:, None]).sum() / k.sum()


def train(cls, qs, lr, lam, seed=0):
    torch.manual_seed(seed)
    x, k = pad(qs)
    y = torch.tensor([0.0 if q["ok"] else 1.0 for q in qs])
    w = torch.where(y > 0, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
    m = cls(x.shape[2])
    opt = torch.optim.Adam(m.parameters(), lr=lr, eps=1e-8)
    for _ in range(A.epochs):
        opt.zero_grad()
        (m.loss(x, k, y, w) + lam * sum((p ** 2).sum() for p in m.parameters())).backward()
        opt.step()
    return m.eval()


def read(m, qs):
    """largest score so far at query T, as in SAFE's ROC evaluation"""
    if not qs:
        return np.zeros(0)
    with torch.no_grad():
        return m(pad(qs, T)[0]).max(1).values.numpy().astype(float)


HELD = {}


def safe(cls, tag):
    """learning rate and weight penalty by 5-fold cross-validation inside the A0 fit episodes; then trained on all of them"""
    key = f"{tag}-{T}-{A.epochs}-{hashlib.md5(np.concatenate([q['f'].mean(0) for q in fit]).round(4).tobytes() + ok.tobytes()).hexdigest()[:12]}"
    cache = G["RM"].RUNS / f"baselines_cv{'_fake' if A.fake else ''}.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    folds, best = np.random.default_rng(0).permutation(len(fit)) % 5, tuple(known[key]) if key in known else None
    for lr, lam in [] if best else product((1e-4, 3e-4, 1e-3), (1e-3, 1e-2, 1e-1)):
        if True:
            s, y = [], []
            for f in range(5):
                te = [q for q, g in zip(fit, folds) if g == f and q["n"] >= T]
                s.append(read(train(cls, [q for q, g in zip(fit, folds) if g != f], lr, lam), te))
                y.append([not q["ok"] for q in te])
            a = M.auroc(np.concatenate(s), np.concatenate(y).astype(bool))
            if best is None or a > best[0]:
                best = (a, lr, lam)
            print(f"   {tag} learning rate {lr:g}, penalty {lam:g}: {a:.3f}", file=sys.stderr, flush=True)
    cache.write_text(json.dumps({**known, key: best}))
    print(f"{tag}: cross-validated AUROC {best[0]:.3f} at learning rate {best[1]:g}, penalty {best[2]:g}", flush=True)
    ms = [train(cls, fit, best[1], best[2], seed=s) for s in range(3)]  # mean of three seeds
    print(f"{tag}: trained", file=sys.stderr, flush=True)
    HELD[tag] = lambda qs: (lambda m: lambda te: read(m, te))(train(cls, qs, best[1], best[2]))
    return lambda qs: np.mean([read(m, qs) for m in ms], 0) if qs else np.zeros(0)


def maha(src):
    """mean and covariance of successful A0 queries; shrinkage (Ledoit-Wolf) because there are fewer queries than dimensions"""
    X = np.concatenate([norm(q["f"]) for q in src if q["ok"]]).astype(float)
    X, m = X - X.mean(0), X.mean(0)
    n, d = X.shape
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    ev = s ** 2 / n
    t = ev.sum() / d
    d2 = (ev ** 2).sum() - d * t ** 2
    b2 = min(d2, max(0.0, ((np.sum(X ** 2, 1) ** 2).sum() / n - (ev ** 2).sum()) / n))
    r = b2 / d2 if d2 > 0 else 1.0

    def dist(f):
        z = norm(f).astype(float) - m
        c = z @ Vt.T
        return (c ** 2 / ((1 - r) * ev + r * t)).sum(1) + np.maximum((z ** 2).sum(1) - (c ** 2).sum(1), 0) / max(r * t, 1e-12)
    return lambda qs: np.array([dist(q["f"][:T]).max() for q in qs])


def future(qs):
    """1 - mean consistency exp(-0.1 * MSE) over the transitions seen so far"""
    return np.array([1 - np.exp(-0.1 * q["mis"][:T - q["lag"]]).mean() for q in qs])


def rnd():
    torch.manual_seed(0)
    d, L, out = len(mu), torch.nn.Linear, 128
    act, rel = torch.nn.LeakyReLU, torch.nn.ReLU
    g = torch.nn.Sequential(L(d, 1024), act(), L(1024, 2048), act(), L(2048, 4096), act(), L(4096, out))
    h = torch.nn.Sequential(L(d, 1024), rel(), L(1024, 2048), rel(), L(2048, 4096), rel(), L(4096, 2048), rel(), L(2048, 1024), rel(), L(1024, out))
    X = torch.from_numpy(np.concatenate([norm(q["f"]) for q in fit if q["ok"]]))
    with torch.no_grad():
        Y = g(X)
    ep = min(250, A.epochs)
    opt = torch.optim.AdamW(h.parameters(), lr=1e-4, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ep)
    for _ in range(ep):
        for b in torch.randperm(len(X)).split(256):
            opt.zero_grad()
            ((h(X[b]) - Y[b]) ** 2).mean().backward()
            opt.step()
        sch.step()

    def f(qs):
        with torch.no_grad():
            return np.array([((h(x) - g(x)) ** 2).mean(1).sqrt().sum().item() for x in (torch.from_numpy(norm(q["f"][:T])) for q in qs)])
    return f


det = {"safe_mlp": safe(Mlp, "SAFE-MLP"), "safe_lstm": safe(Lstm, "SAFE-LSTM"), "maha": maha(fit), "future": future}
if SECONDARY:  # needs a second action sample per query, which the RoboCasa runs do not store
    print("training the secondary detector, a few minutes without output", file=sys.stderr, flush=True)
r_, spread = rnd() if SECONDARY else (lambda qs: np.zeros(len(qs))), lambda qs: np.array([q["spread"][:T].sum() for q in qs])
on_fit = [q for q in fit if q["n"] >= T]
good = [q for q in on_fit if q["ok"]]
ref = (np.sort(r_(good)), np.sort(spread(good))) if SECONDARY else None
cdf = lambda s, v: np.searchsorted(s, v, side="right") / len(s) + 1e-6 * np.argsort(np.argsort(v)) / max(len(v), 1)
# both must be high: the smaller of the two ranks among successful A0 episodes
if SECONDARY:
    det["fiper_like"] = lambda qs: np.minimum(cdf(ref[0], r_(qs)), cdf(ref[1], spread(qs))) if qs else np.zeros(0)
B_ = PRIMARY + SECONDARY
for n in SETS:
    s = R["S"][n]
    qs = [D[n][i] for i in E[s["on"]]]
    for b in B_:
        s[b] = np.full(len(E), np.nan)
        s[b][s["on"]] = det[b](qs)


def held_out(make):
    """scores of the successful fit episodes from detectors that were not trained on them (5 folds)"""
    fold, out = np.random.default_rng(1).permutation(len(fit)) % 5, []
    for f in range(5):
        te = [q for q, g in zip(fit, fold) if g == f and q["ok"] and q["n"] >= T]
        if te:
            out.append(make([q for q, g in zip(fit, fold) if g != f])(te))
    return np.concatenate(out)


def probe(src):
    src = [q for q in src if q["n"] >= T]
    p = G["Probe"](G["CFG"].get("probe_pcs", 16)).fit(np.stack([q["f"][:T].mean(0) for q in src]), [not q["ok"] for q in src])
    return lambda qs: p.score(np.stack([q["f"][:T].mean(0) for q in qs]))


tau = {"safe_mlp": M.conformal_threshold(held_out(HELD["SAFE-MLP"]), 0.90), "safe_lstm": M.conformal_threshold(held_out(HELD["SAFE-LSTM"]), 0.90),
       "maha": M.conformal_threshold(held_out(maha), 0.90), "M-P": M.conformal_threshold(held_out(probe), 0.90),
       "future": M.conformal_threshold(future(good), 0.90)}
if SECONDARY:
    tau["fiper_like"] = M.conformal_threshold(det["fiper_like"](good), 0.90)
for n in SETS:
    R["TH"][n].update(tau)
print(f"scored {len(SETS)} settings", file=sys.stderr, flush=True)

# ------------------------------------------------------------------------------------------------------------------- report
stat, ALL = G["stat"], np.arange(len(E))
SHOW = ("v1", *B_, "M-P")
print({"explore": "EXPLORATION RUNS: WAM-Guard was designed here, so its numbers are optimistic.", "conf": "CONFIRMATION RUNS",
       "goal": "SECOND SUITE", "object": "LIBERO-OBJECT", "spatial": "LIBERO-SPATIAL", "robocasa": "ROBOCASA"}[A.set] + (" (secondary: all 200 episodes)" if A.all200 else ""))
print("alarm levels of the trained detectors and of our probe come from episodes they were not trained on (5 folds)")
print(f"T = {T}; {len(fit)} labelled A0 fit episodes ({ok.sum()} successes); {len(E)} evaluation episodes, only those still running\n")
P = {(n, m): stat(R, n, m, ALL) for n in SETS for m in SHOW}
for j, t in ((0, "AUROC"), (3, "failures caught at 10% false alarms"), (1, "failures caught at the inherited alarm level"), (2, "coverage at the inherited alarm level (intended 0.90)")):
    print(t + "\n   " + " " * 11 + "".join(f"{NAME[m]:>13}" for m in SHOW))
    for n in SETS:
        print(f"   {LABEL[n]:<11}" + "".join(f"{P[(n, m)][j]:>13.3f}" for m in SHOW))
    print(f"   {'mean':<11}" + "".join(f"{np.mean([P[(n, m)][j] for n in SETS]):>13.3f}" for m in SHOW) + "\n")
idx = [rng.integers(0, len(E), len(E)) for _ in range(A.boot)]
Q = {(n, m): np.array([stat(R, n, m, k) for k in idx]) for n in SETS for m in SHOW}
verdict = {}
for name, ss in (("all settings", SETS), ("efficient methods", [n for n in SETS if n in EFF])):
    if not ss:
        continue
    print(f"mean over {name}: WAM-Guard minus each detector [95% CI]")
    win = [[], []]
    for b in B_:
        pt = np.mean([np.subtract(P[(n, "v1")], P[(n, b)]) for n in ss], 0)
        bs = np.mean([Q[(n, "v1")] - Q[(n, b)] for n in ss], 0)
        lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
        if b in PRIMARY:
            win[0].append(lo[0] > 0), win[1].append(lo[3] > 0)
        print(f"   {NAME[b]:<13} AUROC {pt[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]   at 10% false alarms {pt[3]:+.3f} [{lo[3]:+.3f}, {hi[3]:+.3f}]"
              + ("   (secondary: not the published method)" if b in SECONDARY else ""))
    verdict[f"B1 AUROC above every primary detector, {name}"] = all(win[0])
    verdict[f"B2 failures caught at 10% false alarms above every primary detector, {name}"] = all(win[1])
print("\nRules B1 and B2" + (" (exploration: not a test)" if A.set == "explore" else ""))
for k, v in verdict.items():
    print(f"   {'HOLDS' if v else 'fails':<6} {k}")
# everything a comparison over several suites needs (scripts/new_suites_analysis.py); nothing printed above depends on it
keep = ("v1", "M-V", "M-V2", "M-I", "M-P", *PRIMARY)
for n in SETS:
    for m in keep:
        if (n, m) not in P:
            P[(n, m)] = stat(R, n, m, ALL)
            Q[(n, m)] = np.array([stat(R, n, m, k) for k in idx])
out = G["RM"].RUNS / f"draws_{A.set}{'_all200' * A.all200}{'_fake' * A.fake}.npz"
np.savez(out, settings=np.array(SETS), monitors=np.array(keep), point=np.array([[P[(n, m)] for m in keep] for n in SETS]),
         boot=np.array([[Q[(n, m)] for m in keep] for n in SETS]))
print(f"\nsaved {out}", file=sys.stderr)
