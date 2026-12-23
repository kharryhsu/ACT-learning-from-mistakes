#!/usr/bin/env python3
"""Check the takeover hook with a fake env that records as upstream's Base_Task does. No simulator,
torch or GPU: runs on the Mac.

    python3 intervention/tests/test_takeover.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from takeover import Takeover, record_takeover  # noqa: E402

STEP_LIM = 10


class FakeEnv:
    """ACT has taken `act_steps`; the task is solved once `succeed_at` pictures have been taken."""

    def __init__(self, act_steps=4, succeed_at=None):
        self.take_action_cnt, self.step_lim = act_steps, STEP_LIM
        self.succeed_at = succeed_at
        self.plan_success, self.save_data = True, False
        self.pictures = 0
        self.merged, self.cache_removed = [], 0

    def _take_picture(self):
        if not self.save_data:
            return
        self.pictures += 1
        self.FRAME_IDX += 1

    def move(self, pictures):
        if not self.plan_success:
            return
        for _ in range(pictures):
            self._take_picture()

    def check_success(self):
        return self.succeed_at is not None and self.pictures >= self.succeed_at

    def merge_pkl_to_hdf5_video(self, instructions=None):
        assert self.save_data, "upstream writes nothing when save_data is off"
        if self.FRAME_IDX < 2:
            raise ValueError("At least two frames are required to create state/action pairs")
        self.merged.append((self.save_dir, self.ep_num, self.FRAME_IDX))

    def remove_data_cache(self):
        self.cache_removed += 1


def run(env, expert) -> Takeover:
    return record_takeover(env, expert, Path("corrections"), episode=7)


def test_stops_at_success_mid_move_and_saves() -> None:
    env = FakeEnv(succeed_at=4)
    reached_end = []

    def expert(env):
        env.move(6)
        reached_end.append(True)

    assert run(env, expert) == Takeover(frames=3, stop_cause="success", saved=True)
    assert env.pictures == 4 and not reached_end, "nothing is recorded after success"
    assert env.merged == [("corrections", 7, 4)] and env.cache_removed == 1


def test_stops_when_act_steps_plus_frames_reach_step_lim() -> None:
    env = FakeEnv(act_steps=4)
    result = run(env, lambda env: env.move(50))
    assert result == Takeover(frames=6, stop_cause="step_lim", saved=True)
    assert env.take_action_cnt + result.frames == STEP_LIM


def test_expert_catching_exception_does_not_swallow_the_stop() -> None:
    def expert(env):
        for _ in range(2):
            try:
                env.move(50)
            except Exception:
                pass

    assert run(FakeEnv(), expert).stop_cause == "step_lim"


def test_failed_plan_keeps_the_frames_recorded_before_it() -> None:
    def expert(env):
        env.move(3)
        env.plan_success = False
        env.move(3)

    env = FakeEnv()
    assert run(env, expert) == Takeover(frames=2, stop_cause="no_plan", saved=True)
    assert len(env.merged) == 1


def test_script_that_ends_without_success_fails() -> None:
    assert run(FakeEnv(), lambda env: env.move(3)) == Takeover(2, "script_end", True)


def test_success_that_appears_only_after_the_last_picture_counts() -> None:
    env = FakeEnv()

    def expert(env):
        env.move(3)
        env.succeed_at = 0

    assert run(env, expert) == Takeover(2, "success", True)


def test_no_pictures_means_zero_frames_and_no_file() -> None:
    def expert(env):
        env.plan_success = False

    env = FakeEnv()
    assert run(env, expert) == Takeover(frames=0, stop_cause="no_plan", saved=False)
    assert not env.merged and env.cache_removed == 0, "no picture, so no cache folder to remove"


def test_one_picture_is_no_training_pair() -> None:
    env = FakeEnv()
    assert run(env, lambda env: env.move(1)) == Takeover(0, "script_end", False)
    assert not env.merged and env.cache_removed == 1


def test_expert_exception_is_a_failed_correction_not_a_crash() -> None:
    def expert(env):
        env.move(3)
        raise AssertionError("target_pose cannot be None for move action.")

    assert run(FakeEnv(), expert) == Takeover(2, "error", True)


def test_env_is_restored_after_every_kind_of_end() -> None:
    def crash(env):
        raise RuntimeError("planner")

    for expert in (lambda env: env.move(3), lambda env: env.move(50), crash):
        env = FakeEnv()
        run(env, expert)
        assert "_take_picture" not in vars(env), "the env is reused for the next seed"
        assert env.save_data is False


def test_failed_write_stops_the_run_but_restores_the_env() -> None:
    env = FakeEnv()

    def full_disk(instructions=None):
        raise OSError("No space left on device")

    env.merge_pkl_to_hdf5_video = full_disk
    try:
        run(env, lambda env: env.move(3))
    except OSError:
        assert "_take_picture" not in vars(env) and env.save_data is False
    else:
        raise AssertionError("a lost correction must not be logged as saved")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
