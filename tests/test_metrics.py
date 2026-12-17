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


def test_failure_rules_priority():
    base = dict(nontarget_lifted_steps=0, target_ever_lifted=False, dropped_far_from_goal=False,
                close_attempts_near_target=0, max_nontarget_disp_m=0.0, max_arm_contact_force_n=0.0,
                target_released=False, final_goal_dist_m=1.0, last100_ee_path_m=0.5,
                min_ee_target_dist_m=0.01)
    assert classify_failure(base) == "other"
    assert classify_failure({**base, "last100_ee_path_m": 0.001}) == "timeout_stall"
    assert classify_failure({**base, "close_attempts_near_target": 2}) == "grasp_fail"
    assert classify_failure({**base, "target_ever_lifted": True, "dropped_far_from_goal": True}) == "drop"
    assert classify_failure({**base, "target_ever_lifted": True, "target_released": True,
                             "final_goal_dist_m": 0.04}) == "placement"
    assert classify_failure({**base, "close_attempts_near_target": 2,
                             "nontarget_lifted_steps": 30}) == "wrong_object"


def test_manifest():
    rows = make_manifest.build()
    assert rows == make_manifest.build()
    assert len(rows) == 300 and len({r["rollout_id"] for r in rows}) == 300
    assert sum(r["split"] == "fit" for r in rows) == 150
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
