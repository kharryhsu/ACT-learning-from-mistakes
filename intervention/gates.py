"""The gates' firing rule (docs/DECISIONS.md#gates). Import only.

ThresholdGate is the online form, for Sim.run_act's should_stop; trigger_step replays it on logged
scores.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

SCORE_KEYS = {"disagreement": "s", "risk": "p"}  # gate -> its score in step_info and steps/*.npz


class ThresholdGate:
    """Fires once the score has been above theta for K consecutive steps. One instance per rollout."""

    def __init__(self, key: str, theta: float, K: int):
        self.key, self.theta, self.K = key, theta, K
        self.above = 0

    def __call__(self, t: int, info: dict) -> bool:
        self.above = self.above + 1 if info[self.key] > self.theta else 0
        return self.above >= self.K


def window_min(scores: Sequence[float], K: int) -> np.ndarray:
    """Lowest score of each K consecutive steps: the gate fires at the first one above theta."""
    scores = np.asarray(scores, float)
    if len(scores) < K:
        return np.empty(0)
    return np.lib.stride_tricks.sliding_window_view(scores, K).min(axis=1)


def trigger_step(scores: Sequence[float], theta: float, K: int) -> int | None:
    """The step at which the gate fires, or None."""
    above = np.flatnonzero(window_min(scores, K) > theta)
    return int(above[0]) + K - 1 if len(above) else None
