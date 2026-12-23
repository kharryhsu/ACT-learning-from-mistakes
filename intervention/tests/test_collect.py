#!/usr/bin/env python3
"""Check collect.py with the episode core's fake env and client. No simulator, torch or GPU: runs on
the Mac.

    python3 intervention/tests/test_collect.py
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from test_episodes import FakeEnv, make_sim  # noqa: E402  (also stubs upstream's eval script)
from collect import collect, parse_args, uniform_step  # noqa: E402
from episodes import RunLog  # noqa: E402

SEEDS = [11, 12, 13, 14, 15, 16]
GATE = {"method": "disagreement", "theta": 0.4, "K": 3, "L_ACT": None, "checkpoint": "ckpt"}
UNIFORM = {"method": "uniform", "theta": None, "K": None, "L_ACT": 6.0, "checkpoint": "ckpt"}
MORE_DEMOS = {"method": "moredemos", "theta": None, "K": None, "L_ACT": None, "checkpoint": None}


class RecordingEnv(FakeEnv):
    """Its expert takes `pictures` pictures, then has solved the task unless the seed is in expert_fails."""

    def __init__(self, pictures=5, **kwargs):
        super().__init__(**kwargs)
        self.expert_pictures = pictures

    def setup_demo(self, **kwargs):
        super().setup_demo(**kwargs)
        self.save_data, self.solved = False, False

    def _take_picture(self):
        self.FRAME_IDX += 1

    def play_once(self):
        for _ in range(self.expert_pictures):
            self._take_picture()
        self.plan_success = self.seed not in self.expert_fails
        self.solved = self.plan_success

    def check_success(self):
        return self.solved

    def merge_pkl_to_hdf5_video(self, instructions=None):
        path = Path(self.save_dir, "data", f"episode_{self.ep_num:07d}.hdf5")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(self.seed))

    def remove_data_cache(self):
        pass


def run(env, d, settings, **levels) -> tuple[RunLog, bool]:
    """Every seed's fake disagreement score is 0.5, so GATE fires at step 2."""
    log = RunLog(d)
    return log, collect(make_sim(env), log, SEEDS, settings, levels)


def corrections(d) -> dict[str, str]:
    return {p.name: p.read_text() for p in sorted(Path(d, "corrections", "data").glob("*"))}


def test_uniform_step_is_repeatable_and_covers_the_range() -> None:
    steps = [uniform_step(seed, 6.0) for seed in range(500000, 500300)]
    assert steps == [uniform_step(seed, 6.0) for seed in range(500000, 500300)]
    assert set(steps) == set(range(6))


def test_gate_hands_over_and_the_correction_is_logged() -> None:
    with tempfile.TemporaryDirectory() as d:
        env = RecordingEnv()
        log, reached = run(env, d, GATE, rollouts=1)

        row = {k: v for k, v in log.rows[0].items() if k != "commit"}
        assert reached and row == {
            "seed": 11, "steps_act": 2, "trigger_step": 2, "frames": 4, "outcome": "success",
            "stop_cause": "success", "failed": False, "correction": 0, **GATE}
        assert corrections(d) == {"episode_0000000.hdf5": "11"}
        assert Path(d, "steps", "11.npz").exists() and not env.is_open


def test_rollout_without_a_takeover() -> None:
    with tempfile.TemporaryDirectory() as d:
        log, _ = run(RecordingEnv(succeed_at={11: 2}), d, {**GATE, "theta": 0.6}, rollouts=2)

        assert [(r["trigger_step"], r["frames"], r["failed"], r["correction"]) for r in log.rows] == [
            (None, 0, None, None)] * 2
        assert [(r["outcome"], r["stop_cause"]) for r in log.rows] == [
            ("success", "success"), ("fail", "step_lim")]


def test_uniform_hands_over_at_the_seed_s_step() -> None:
    with tempfile.TemporaryDirectory() as d:
        log, _ = run(RecordingEnv(), d, UNIFORM, rollouts=6)
        assert [r["trigger_step"] for r in log.rows] == [uniform_step(s, 6.0) for s in SEEDS]


def test_failed_correction_is_kept_and_counts() -> None:
    with tempfile.TemporaryDirectory() as d:
        log, reached = run(RecordingEnv(expert_fails={11}), d, GATE, takeovers=2, frames=8)

        assert reached and len(log.rows) == 2
        first = log.rows[0]
        assert (first["failed"], first["outcome"], first["stop_cause"]) == (True, "fail", "no_plan")
        assert (first["frames"], first["correction"]) == (4, 0) and len(corrections(d)) == 2


def test_takeover_without_frames_counts_but_has_no_file() -> None:
    with tempfile.TemporaryDirectory() as d:
        env = RecordingEnv(pictures=0, expert_fails=SEEDS)
        log, reached = run(env, d, GATE, takeovers=1)

        assert reached and len(log.rows) == 1
        assert log.rows[0]["trigger_step"] == 2 and log.rows[0]["failed"] is True
        assert log.rows[0]["correction"] is None and corrections(d) == {}


def test_extended_log_equals_one_longer_run() -> None:
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as once:
        first, _ = run(RecordingEnv(), d, UNIFORM, frames=4)
        n = len(first.rows)
        run(RecordingEnv(), d, UNIFORM, frames=4, takeovers=3, rollouts=5)
        run(RecordingEnv(), once, UNIFORM, frames=4, takeovers=3, rollouts=5)

        assert n < 5 and RunLog(d).rows == RunLog(once).rows
        assert corrections(d) == corrections(once)


def test_running_out_of_seeds_is_reported() -> None:
    with tempfile.TemporaryDirectory() as d:
        log, reached = run(RecordingEnv(), d, {**GATE, "theta": 0.6}, takeovers=1)
        assert not reached and len(log.rows) == len(SEEDS)


def test_resuming_with_other_settings_is_refused() -> None:
    for change in ({"theta": 0.45}, {"K": 2}, {"checkpoint": "other"}):
        with tempfile.TemporaryDirectory() as d:
            run(RecordingEnv(), d, GATE, rollouts=1)
            try:
                run(RecordingEnv(), d, {**GATE, **change}, rollouts=2)
            except SystemExit:
                continue
            raise AssertionError(f"{change} must not extend the same log")


def test_more_demos_are_takeovers_at_step_0_without_a_server() -> None:
    with tempfile.TemporaryDirectory() as d:
        env = RecordingEnv()
        sim = make_sim(env)
        sim.client = None
        log = RunLog(d)
        assert collect(sim, log, SEEDS, MORE_DEMOS, {"frames": 8})

        assert [(r["seed"], r["steps_act"], r["trigger_step"], r["frames"]) for r in log.rows] == [
            (11, 0, 0, 4), (12, 0, 0, 4)]
        assert not Path(d, "steps").exists() and not env.is_open


def test_risk_gate_needs_a_server_with_a_risk_model() -> None:
    with tempfile.TemporaryDirectory() as d:
        try:
            run(RecordingEnv(), d, {**GATE, "method": "risk"}, rollouts=1)
        except SystemExit:
            assert not RunLog(d).rows and not RunLog(d).skipped
            return
        raise AssertionError("a missing p must stop the run, not count as low risk")


def test_arguments_must_fit_the_method() -> None:
    act = ["--checkpoint", "c", "--port", "1"]
    good = [["--method", "disagreement", *act, "--theta", "1.05", "--K", "20", "--frames", "9"],
            ["--method", "uniform", *act, "--l_act", "52", "--takeovers", "9"],
            ["--method", "moredemos", "--frames", "9"]]
    bad = [["--method", "disagreement", *act, "--theta", "1.05", "--frames", "9"],  # no K
           ["--method", "uniform", *act, "--l_act", "52"],  # no level to stop at
           ["--method", "uniform", *act, "--l_act", "52", "--K", "20", "--frames", "9"],
           ["--method", "moredemos", *act, "--frames", "9"]]
    for argv in good:
        parse_args(["t", *argv])
    for argv in bad:
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                parse_args(["t", *argv])
        except SystemExit:
            continue
        raise AssertionError(f"accepted {argv}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
