import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from wamaudit import metrics as M  # noqa: E402
from wamaudit.failures import classify_failure  # noqa: E402
import analyze  # noqa: E402
import make_manifest  # noqa: E402


def test_auroc():
    assert M.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert M.auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert M.auroc([1, 1, 1, 1], [0, 0, 1, 1]) == 0.5
    assert np.isnan(M.auroc([1, 2], [0, 0]))


def test_conformal():
    s = np.arange(1, 100)  # n=99 -> k=ceil(100*0.9)=90
    assert M.conformal_threshold(s, 0.9) == 90
    assert M.conformal_threshold([1, 2, 3], 0.9) == float("inf")
    rng = np.random.default_rng(0)
    cov = [M.coverage(rng.normal(size=2000), M.conformal_threshold(rng.normal(size=100)))
           for _ in range(200)]
    assert abs(np.mean(cov) - 0.9) < 0.02


def test_tvd_permutation():
    a = ["drop"] * 50 + ["grasp_fail"] * 50
    assert M.tvd(a, a) == 0.0
    b = ["drop"] * 20 + ["grasp_fail"] * 50 + ["timeout_stall"] * 30
    d, p = M.tvd_permutation_test(a, b, 2000)
    assert abs(d - 0.3) < 1e-9 and p < 0.01
    _, p_null = M.tvd_permutation_test(a, a[::-1], 2000)
    assert p_null > 0.5


def test_quantile_align_and_treatment():
    rng = np.random.default_rng(1)
    src, tgt = rng.normal(0, 1, 2000), rng.normal(1.5, 2, 2000)
    g = M.quantile_align(tgt[:100], src)
    tau = M.conformal_threshold(src[:500])
    assert M.coverage(tgt[100:], tau) < 0.6
    assert abs(M.coverage(g(tgt[100:]), tau) - 0.9) < 0.06
    assert M.treatment_check([0.05] * 10, [1.0] * 10)[1] is False
    assert M.treatment_check([0.5] * 10, [1.0] * 10)[1] is True


def _record(target_lift=None, release_closed=False, near_close=False, knock=0.0, stall=False, wrong=False):
    T = 300
    names = ["mug_1_pos", "mug_1_to_robot0_eef_pos", "bowl_1_pos", "bowl_1_to_robot0_eef_pos"]
    pos = np.zeros((T, 4, 3), np.float32)
    pos[:, 1] = [0.3, 0, 0]
    pos[:, 3] = [0.3, 0, 0]
    cmd = -np.ones(T, np.float32)
    eef = np.cumsum(np.full((T, 3), 0.001, np.float32), axis=0)
    if stall:
        eef[-120:] = eef[-121]
    if near_close:
        pos[50:60, 1] = [0.02, 0, 0]
        cmd[52:60] = 1
    if target_lift:
        pos[100:150, 0, 2] = target_lift
        pos[100:150, 1] = [0.01, 0, 0]
        cmd[95:150] = 1
        if release_closed:
            cmd[150:160] = 1
    if wrong:
        pos[100:150, 2, 2] = 0.1
        pos[100:150, 3] = [0.01, 0, 0]
        cmd[95:150] = 1
    pos[-1, 2, 0] += knock
    goal = {"goal_state": [["on", "mug_1", "plate_region"]], "goal_satisfied": [False]}
    return goal, dict(obj_names=np.array(names), obj_pos=pos, gripper_cmd=cmd, eef_pos=eef)


def test_failure_rules_priority():
    from wamaudit.failures import extract_features
    cls = lambda **k: classify_failure(extract_features(*_record(**k)))
    assert cls(wrong=True) == "wrong_object"
    assert cls(target_lift=0.1, release_closed=True) == "drop"
    assert cls(target_lift=0.1) == "placement"
    assert cls(near_close=True) == "grasp_fail"
    assert cls(knock=0.2) == "collision"
    assert cls(stall=True) == "timeout_stall"
    assert cls() == "timeout_stall"  # never approached the target
    assert cls(near_close=True, wrong=True) == "wrong_object"
    assert classify_failure({"has_state": False}) == "other"


def test_manifest():
    rows = make_manifest.build()
    assert rows == make_manifest.build()
    assert len(rows) == 300 and len({r["rollout_id"] for r in rows}) == 300
    assert sum(r["split"] == "fit" for r in rows) == 100
    assert len({(r["env_seed"]) for r in rows}) == 300


def _synthetic(shift, scramble, seed):
    """A0 plus one accelerated setting whose M-V scores are shifted and/or scrambled."""
    rng = np.random.default_rng(seed)
    rows = []
    types = ["drop", "grasp_fail", "timeout_stall"]
    for m in make_manifest.build():
        for setting in ("A0", "A1"):
            fail = rng.random() < 0.4
            acc = setting == "A1"
            sep = 0.0 if (acc and scramble) else 1.5
            sc = {s: float(rng.normal(sep * fail, 1)) for s in ("M-D", "M-P", "M-A")}
            sc["M-V"] = float(rng.normal(sep * fail, 1) + (shift if acc else 0))
            ft = None
            if fail:
                ft = types[rng.choice(3, p=[.2, .2, .6] if acc else [.4, .4, .2])]
            rows.append({**m, "setting": setting, "success": not fail, "scores": sc,
                         "failure_type": ft})
    return rows


def test_analyze_detects_shift_vs_scramble():
    rep = analyze.analyze(_synthetic(shift=1.5, scramble=False, seed=0), n_boot=300)
    r = rep["settings"]["A1"]
    assert r["P1"]["holds"]
    assert r["signals"]["M-V"]["P2"] and r["signals"]["M-V"]["P2a"]
    assert not r["signals"]["M-V"]["P2b"]
    assert r["signals"]["M-V"]["P3"]["holds"]
    assert not r["signals"]["M-D"]["P2"]
    rep = analyze.analyze(_synthetic(shift=0.0, scramble=True, seed=1), n_boot=300)
    assert rep["settings"]["A1"]["signals"]["M-V"]["P2b"]


def test_runner_pure_functions():
    sys.path.insert(0, str(ROOT / "runner"))
    import rollout as R
    row_c, row_n = {"perturbation": "camera"}, {"perturbation": "sensor_noise"}
    assert R.perturbation_for(row_c, 0.1, 40) == (0.1, 0.0)
    assert R.perturbation_for(row_n, 0.1, 40) == (0.0, 40)
    d = R.camera_delta(123, 0.1)
    assert abs(np.linalg.norm(d) - 0.1) < 1e-9 and np.allclose(d, R.camera_delta(123, 0.1))
    img = np.full((8, 8, 3), 128, np.uint8)
    assert R.add_noise(img, 0, 1, 2, 0) is not None and (R.add_noise(img, 0, 1, 2, 0) == img).all()
    a, b = R.add_noise(img, 20, 1, 2, 0), R.add_noise(img, 20, 1, 2, 0)
    assert (a == b).all() and (a != img).any() and (a != R.add_noise(img, 20, 1, 3, 0)).any()
    try:
        import torch
    except ImportError:
        return
    net = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.LayerNorm(16))
    w0 = net[0].weight.detach().clone()
    n, _ = R.fake_quantize_weights_(net, 4)
    assert n == 1 and len(torch.unique(net[0].weight[0])) <= 16
    assert 0 < (net[0].weight - w0).abs().max() < w0.abs().max()


def test_auroc_within_removes_group_effect():
    # scores only encode the group; outcome differs by group -> pooled high, within-group 0.5
    g = np.array([0] * 20 + [1] * 20)
    y = np.array([1] * 15 + [0] * 5 + [1] * 5 + [0] * 15, bool)
    s = np.where(g == 0, 1.0, 0.0)
    assert M.auroc(s, y) > 0.7
    a, n = M.auroc_within(s, y, g)
    assert a == 0.5 and n == 150
