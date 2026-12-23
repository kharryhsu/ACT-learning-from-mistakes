"""The takeover hook: the task's expert finishes an episode ACT started, recorded as a correction in
the demo format (docs/DECISIONS.md#control-units, #failed-corrections). Import only.

Writes <save_dir>/data/episode_<N>.hdf5 and <save_dir>/video/episode_<N>.mp4, failed ones too.
"""
from __future__ import annotations

import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class ExpertStop(BaseException):
    """Ends the expert mid-move. A BaseException, so an expert's `except Exception` lets it through."""

    def __init__(self, cause: str):
        super().__init__(cause)
        self.cause = cause


@dataclass(frozen=True)
class Takeover:
    frames: int  # state-action pairs, as the demo files store them: pictures - 1
    stop_cause: str  # "success" | "step_lim" | "no_plan" | "script_end" | "error" (the expert raised)
    saved: bool  # False without a single frame: there is no file


def record_takeover(env: Any, expert: Callable[[Any], None], save_dir: str | Path,
                    episode: int) -> Takeover:
    """Run expert(env) from the live env's current state until success or step_lim. The caller closes
    the env."""
    take_picture = env._take_picture

    def frames() -> int:
        return max(env.FRAME_IDX - 1, 0)

    def picture_then_check() -> None:
        take_picture()
        if env.check_success():
            raise ExpertStop("success")
        if env.take_action_cnt + frames() >= env.step_lim:
            raise ExpertStop("step_lim")

    env.save_data, env.save_dir, env.ep_num, env.FRAME_IDX = True, str(save_dir), episode, 0
    env._take_picture = picture_then_check  # every recorded picture passes through it
    try:
        cause = _run(env, expert)
        saved = frames() > 0
        if saved:
            env.merge_pkl_to_hdf5_video()
        if env.FRAME_IDX > 0:
            env.remove_data_cache()
        return Takeover(frames(), cause, saved)
    finally:  # the env object is reused for the next seed
        del env._take_picture
        env.save_data = False


def _run(env: Any, expert: Callable[[Any], None]) -> str:
    try:
        expert(env)
    except ExpertStop as stop:
        return stop.cause
    except Exception:  # upstream's planner helpers can raise instead of clearing plan_success
        traceback.print_exc()
        return "error"
    if not env.plan_success:
        return "no_plan"
    return "success" if env.check_success() else "script_end"
