"""WAM-Guard version 2 (draft): leave the probe out whenever the label-free check flags it. EXPLORATION runs only.

v1: mean z(value rise, imagined, probe), probe realigned when flagged.
v2: same three when the probe is not flagged; mean z(value rise, imagined) with its own A0 threshold when it is.
The rule applies to the probe only: it is the one bolt-on component; the built-in ones are never dropped.

Without --freeze: prints the exploration cost of v2 (what is given up when the probe is dropped).
With --freeze: also writes prereg/monitor_v2.json. Requires prereg/monitor_v1_diagnosis.md (written after the
registered confirmation analysis). v2 is frozen only if on every exploration run (a) coverage is within 0.06 of A0's and
(b) detection is not below the value readout's. The exploration runs cannot show that v2 repairs v1: v1's threshold did
not fail there.

    python scripts/design_monitor_v2.py [--freeze]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

FAKE, FREEZE = "--fake" in sys.argv, "--freeze" in sys.argv
sys.argv = [sys.argv[0]] + (["--fake"] if FAKE else [])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_main as RM  # noqa: E402
from wamaudit import metrics as M  # noqa: E402
from wamaudit.combine import BUILTIN, FULL, GATE, Combined  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SIG, BAND = list(FULL), 0.06
runs = sorted(p.name[len(RM.TAG) + 1:] for p in RM.RUNS.glob(f"{RM.TAG}_A*")
              if not p.name.endswith("_check") and p.name != f"{RM.TAG}_A0")
runs = [r for r in runs if len(RM.load(r)) >= 250]
rows0, _ = RM.scored({"A0": "A0"})
col = lambda rs: {s: np.array([r["scores"][s] for r in rs], float) for s in SIG}
suc = lambda rs: np.array([bool(r["success"]) for r in rs])
fit0, ev0 = [r for r in rows0 if r["split"] == "fit"], [r for r in rows0 if r["split"] == "eval"]
C = Combined(col(fit0), suc(fit0))
tau_v = M.conformal_threshold(col(fit0)["M-V2"][suc(fit0)], 0.90)


def stats(x, t, ok):
    return M.auroc(x, ~ok), float(np.mean(x[ok] <= t)), float(np.mean(x[~ok] > t))


res = {}
x0, k0 = col(ev0), suc(ev0)
res["A0"] = dict(value=stats(x0["M-V2"], tau_v, k0), v1=stats(*C.v1(x0)[:2], k0), v2=stats(*C.v2(x0)[:2], k0), flagged=False)
for run in runs:
    name = run[:2]
    rows, _ = RM.scored({"A0": "A0", name: run})
    a = {r["rollout_id"]: r for r in rows if r["setting"] == "A0"}
    b = {r["rollout_id"]: r for r in rows if r["setting"] == name and not r.get("first_chunk_only")}
    ids = sorted(set(a) & set(b))
    u, e = [i for i in ids if a[i]["split"] == "fit"], [i for i in ids if a[i]["split"] == "eval"]
    x, k = col([b[i] for i in e]), suc([b[i] for i in e])
    uh, ua = col([b[i] for i in u]), col([a[i] for i in u])
    s1, t1, f = C.v1(x, uh, ua)
    s2, t2, _ = C.v2(x, uh, ua)
    res[run] = dict(value=stats(x["M-V2"], tau_v, k), v1=stats(s1, t1, k), v2=stats(s2, t2, k), flagged=f)

print("EXPLORATION ONLY. AUROC  coverage/detection at the threshold inherited from A0 (eval split).")
print(f"{'':12}{'value rise':>20}{'v1':>20}{'v2':>20}   probe flagged")
for n, r in res.items():
    print(f"{n:<12}" + "".join(f"{r[m][0]:>9.3f}  {r[m][1]:.2f}/{r[m][2]:.2f}" for m in ("value", "v1", "v2")) + f"   {'yes: dropped in v2' if r['flagged'] else 'no'}")
f_json = REPO / "prereg" / "monitor_v1.json"
if f_json.exists() and not FAKE:
    s = json.loads(f_json.read_text())
    print(f"check against the frozen v1: threshold differs by {abs(s['threshold'] - C.tau[FULL]):.1e}")
bad = [n for n in runs if abs(res[n]["v2"][1] - res["A0"]["v2"][1]) > BAND or res[n]["v2"][2] < res[n]["value"][2]]
print(f"rule (coverage within {BAND} of A0's, detection not below the value readout's, every run): {'met' if not bad else 'NOT met in ' + ', '.join(bad)}")
if FREEZE and not FAKE:
    out, diag = REPO / "prereg" / "monitor_v2.json", REPO / "prereg" / "monitor_v1_diagnosis.md"
    if out.exists():
        sys.exit(f"{out.name} exists already and is not overwritten.")
    if not diag.exists():
        sys.exit("prereg/monitor_v1_diagnosis.md is missing: write the diagnosis of version 1 first.")
    if bad:
        sys.exit("rule not met: version 2 is not frozen.")
    goal = {p.name: sum(1 for l in open(p / "rollouts.jsonl") if l.strip()) for p in sorted(RM.RUNS.glob("goal_*")) if (p / "rollouts.jsonl").exists()}
    out.write_text(json.dumps(dict(version="monitor_v2", frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), full=FULL, builtin=BUILTIN, gate=GATE,
        rule="probe flagged by the alarm-rate check -> mean z of the built-in pair with its own A0 threshold; else mean z of all three, no repair",
        second_suite_episodes_on_disk_at_freeze=goal, exploration=res), indent=1, default=float))
    print(f"frozen: {out}. Commit and push it now, before any second-suite monitor number is computed.")
elif not FREEZE:
    print("draft only: nothing written.")
