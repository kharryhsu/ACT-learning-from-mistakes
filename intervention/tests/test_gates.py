#!/usr/bin/env python3
"""Check the gates' firing rule and the threshold sweep on fake logs. No simulator, torch or GPU:
runs on the Mac.

    python3 intervention/tests/test_gates.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gates import ThresholdGate, trigger_step  # noqa: E402
from sweep_thresholds import (Rollout, add_risk, best_threshold, detection_curve, gate_plan,  # noqa: E402
                              load_rollouts, uniform_plan)


def rollouts(*specs) -> list[Rollout]:
    return [Rollout(seed, failed, len(s), {"s": np.asarray(s, float)})
            for seed, (failed, s) in enumerate(specs)]


def test_fires_on_the_kth_consecutive_step_above_theta() -> None:
    scores = [0, 2, 2, 0, 2, 2, 2, 2]

    assert trigger_step(scores, 1, 1) == 1
    assert trigger_step(scores, 1, 3) == 6, "a dip restarts the count"
    assert trigger_step(scores, 1, 5) is None
    assert trigger_step(scores, 2, 1) is None, "above theta, not equal"
    assert trigger_step([2], 1, 3) is None, "shorter than K"


def test_the_online_gate_fires_where_the_replay_does() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        scores, theta, K = rng.random(30), rng.random(), int(rng.integers(1, 6))
        gate = ThresholdGate("s", theta, K)
        online = next((t for t, s in enumerate(scores) if gate(t, {"s": s})), None)
        assert online == trigger_step(scores, theta, K)


def test_sweep_finds_the_best_balanced_accuracy() -> None:
    # one-step spikes in the successes: only K = 2 separates
    runs = rollouts((False, [0, 9, 0, 0]), (False, [0, 0, 9, 0]),
                    (True, [0, 5, 5, 5]), (True, [0, 0, 5, 5]))

    best = best_threshold(runs, "s", max_K=3)

    assert (best["K"], best["tpr"], best["fpr"]) == (2, 1.0, 0.0)
    assert best["triggers"] == [None, None, 2, 3]


def test_sweep_matches_brute_force_and_breaks_ties_early() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        runs = rollouts(*[(i % 2 == 0, rng.integers(0, 6, 12)) for i in range(8)])
        options = []
        for K in range(1, 5):
            for theta in np.arange(-0.5, 6, 0.5):
                fired = [trigger_step(r.scores["s"], theta, K) for r in runs]
                hits = [t is not None for t in fired]
                j = np.mean(hits[::2]) - np.mean(hits[1::2])
                options.append((-j, np.mean([12 if t is None else t for t in fired[::2]])))
        best = best_threshold(runs, "s", max_K=4)
        got = (best["fpr"] - best["tpr"],
               np.mean([12 if t is None else t for t in best["triggers"][::2]]))
        assert np.allclose(got, min(options)), (got, min(options))


def test_ties_go_to_the_earlier_mean_over_failures() -> None:
    # Tied: theta 3 catches one failure (mean step (1 + 8) / 2); theta 0 catches both (mean
    # (1 + 7) / 2) with one false alarm. Averaged over every rollout that fires, theta 3 would win.
    runs = rollouts((True, [0, 5, 0, 0, 0, 0, 0, 0]), (True, [0, 0, 0, 0, 0, 0, 0, 3]),
                    (False, [3, 0]), (False, [0, 0]))

    best = best_threshold(runs, "s", max_K=1)

    assert best["tpr"] - best["fpr"] == 0.5
    assert best["triggers"] == [1, 7, 0, None], "failures only, a miss counting as the full length"


def test_detection_curve_counts_what_has_fired_by_each_step() -> None:
    runs = rollouts((True, [0] * 4), (True, [0] * 4), (False, [0] * 3))

    assert detection_curve(runs, [1, None, 2]) == [(0, 0.0, 0.0), (1, 0.5, 0.0), (2, 0.5, 1.0),
                                                   (3, 0.5, 1.0)]


def test_plans_estimate_takeover_rate_and_expert_frames() -> None:
    runs = rollouts((True, [0] * 10), (False, [0] * 2))

    gate = gate_plan([8, None], l_demo=5, step_lim=10)
    uniform = uniform_plan(runs, l_act=4, l_demo=5, step_lim=6)

    assert (gate["r"], gate["f"]) == (0.5, 2.0)
    assert gate["r_ci95"][0] < 0.5 < gate["r_ci95"][1]
    assert uniform["r"] == 0.75  # (4/4 + 2/4) / 2
    assert np.isclose(uniform["f"], (5 + 5 + 4 + 3 + 5 + 5) / 6)


def test_loading_reads_outcomes_and_scores_and_drops_crashed_rollouts() -> None:
    with tempfile.TemporaryDirectory() as d:
        Path(d, "steps").mkdir()
        rows = [{"seed": 1, "steps_act": 2, "outcome": "success", "stop_cause": "success"},
                {"seed": 2, "steps_act": 3, "outcome": "fail", "stop_cause": "step_lim"},
                {"seed": 3, "steps_act": 1, "outcome": "fail", "stop_cause": "error"}]
        Path(d, "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        for r in rows:
            np.savez(Path(d, "steps", f"{r['seed']}.npz"), s=np.zeros(r["steps_act"]))

        runs = load_rollouts(Path(d))

        assert [(r.seed, r.failed, r.length) for r in runs] == [(1, False, 2), (2, True, 3)]
        assert set(runs[0].scores) == {"s"}, "no p until there is a risk model"


def test_risk_scores_come_from_the_risk_models_file_and_must_cover_T() -> None:
    with tempfile.TemporaryDirectory() as d:
        path, runs = Path(d, "T_p.npz"), rollouts((True, [0, 0]), (False, [0]))
        add_risk(runs, path)
        assert "p" not in runs[0].scores, "not scored yet: the risk gate is left out"

        np.savez(path, **{"0": np.array([0.2, 0.9]), "1": np.array([0.1])})
        add_risk(runs, path)
        assert runs[0].scores["p"].tolist() == [0.2, 0.9]

        try:
            add_risk(rollouts((True, [0]), (False, [0]), (True, [0])), path)
        except SystemExit:
            return
        raise AssertionError("a T that grew must be rescored")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")
