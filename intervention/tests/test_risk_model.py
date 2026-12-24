#!/usr/bin/env python3
"""Check the risk model's loss, training and files on fake logs. CPU only, under a minute.

Run from the repo root in the act env (meow3: act-rocm), with no GPU visible:
    CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= python intervention/tests/test_risk_model.py
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import risk_model  # noqa: E402
from risk_model import auc, by_step, class_mean_loss, make_folds  # noqa: E402

DIM, STEP_LIM, CKPT = 6, 30, "base-0"


def fake_run(run_dir: Path, first_seed: int, n: int = 30) -> None:
    """Rollouts whose first feature tells failures (step limit) from successes (short)."""
    rng = np.random.default_rng(first_seed)
    (run_dir / "steps").mkdir(parents=True)
    rows = []
    for i in range(n):
        failed, seed = i % 3 == 0, first_seed + i
        length = STEP_LIM if failed else 8 + i % 4
        features = rng.normal(size=(length, DIM)).astype(np.float32)
        features[:, 0] += 4 if failed else -4
        np.savez(run_dir / "steps" / f"{seed}.npz", features=features, s=rng.random(length))
        rows.append({"seed": seed, "steps_act": length, "outcome": "fail" if failed else "success",
                     "stop_cause": "step_lim" if failed else "success", "checkpoint": CKPT})
    (run_dir / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_each_class_weighs_half_however_many_steps_it_has() -> None:
    logits = torch.tensor([0.0, 0.0, 0.0, 2.0])
    failed = torch.tensor([True, True, True, False])

    expected = -math.log(0.5) - math.log(1 - 1 / (1 + math.exp(-2.0)))

    assert math.isclose(float(class_mean_loss(logits, failed)), expected, rel_tol=1e-6)


def test_auc_is_the_share_of_pairs_ranked_right() -> None:
    assert auc(np.array([0.9, 0.4]), np.array([0.5, 0.1])) == 0.75
    assert auc(np.array([0.3]), np.array([0.3])) == 0.5


def test_folds_split_both_outcomes_evenly() -> None:
    failed = np.arange(50) < 10

    folds = make_folds(failed, 5, seed=0)

    for k in range(5):
        assert (folds[failed] == k).sum() == 2 and (folds[~failed] == k).sum() == 8


def test_a_clock_shows_rising_p_on_successes_but_no_same_step_auc() -> None:
    lengths, failed = [4, 4, 2], np.array([True, False, False])
    clock = [np.arange(n) / 10 for n in lengths]

    rows = by_step(clock, failed)

    assert [r["n_success"] for r in rows] == [2, 2, 1, 1]
    assert np.allclose([r["p_success"] for r in rows], [0, 0.1, 0.2, 0.3])
    assert all(r["auc"] == 0.5 for r in rows)


def test_trains_on_A_scores_T_and_loads_back_the_same_scores() -> None:
    with tempfile.TemporaryDirectory() as d:
        run_dir = Path(d)
        fake_run(run_dir / "A", 300)
        fake_run(run_dir / "T", 400)

        risk_model.run(run_dir, l2_grid=(1e-3, 1e-2), splits=1)

        out = run_dir / "risk_model"
        model = risk_model.load(out / "model.pt", f"/somewhere/{CKPT}")
        with np.load(out / "T_p.npz") as p, np.load(run_dir / "T/steps/400.npz") as steps:
            assert len(p.files) == 30 and p["400"].shape == (STEP_LIM,)
            assert p["400"].min() > 0.5 > p["401"].max(), "separable data must be learned"
            online = [model.prob(steps["features"][t], float(steps["s"][t]), t) for t in range(5)]
            assert np.allclose(online, p["400"][:5], atol=1e-5), "online and offline p must agree"
        with np.load(run_dir / "T/steps/400.npz") as steps:
            assert "p" not in steps, "the logs are never edited"
        assert json.loads((out / "cv.json").read_text())["l2"] in (1e-3, 1e-2)
        assert (out / "cv_by_step.csv").exists()


def test_refuses_another_checkpoints_risk_model() -> None:
    with tempfile.TemporaryDirectory() as d:
        run_dir = Path(d)
        fake_run(run_dir / "A", 300)
        risk_model.run(run_dir, l2_grid=(1e-3,), splits=1)  # no T yet: trains, scores nothing

        assert not (run_dir / "risk_model" / "T_p.npz").exists()
        try:
            risk_model.load(run_dir / "risk_model" / "model.pt", "other-0")
        except ValueError:
            return
        raise AssertionError("must refuse")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
