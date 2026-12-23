#!/usr/bin/env python3
"""Pick each gate's (theta, K) by replaying set T's logged scores; also L_ACT and planning estimates.

From the repo root (numpy only, no GPU):
    python intervention/sweep_thresholds.py <task> --l_demo <mean base demo length>
The disagreement score is in T's logs; the risk gate's p comes from risk_model.py's T_p.npz, and
without that file the risk gate is left out.

Writes runs/<task>/sweep/: sweep.json (theta, K, TPR, FPR and trigger steps per gate, L_ACT,
estimates) and curves.csv (per gate, the fraction of failures and successes fired on by each step).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from gates import SCORE_KEYS, trigger_step, window_min

REPO_ROOT = Path(__file__).resolve().parents[1]
FRAME_LEVEL_DEMOS = 20  # docs/DECISIONS.md#budget-levels
MAX_K = 20  # fixed for every task and gate, docs/DECISIONS.md#gates
Z95 = 1.96


@dataclass(frozen=True)
class Rollout:
    seed: int
    failed: bool
    length: int
    scores: dict[str, np.ndarray]


def load_rollouts(run_dir: Path, keys: Iterable[str] = tuple(SCORE_KEYS.values())) -> list[Rollout]:
    """The run's rollouts with these per-step fields, where logged; one that crashed is dropped, since its outcome is not ACT's."""
    rollouts = []
    for line in (run_dir / "rollouts.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["stop_cause"] == "error":
            print(f"seed {row['seed']} crashed: left out", file=sys.stderr)
            continue
        with np.load(run_dir / "steps" / f"{row['seed']}.npz") as steps:
            scores = {k: steps[k] for k in keys if k in steps}
        rollouts.append(Rollout(row["seed"], row["outcome"] != "success", row["steps_act"], scores))
    return rollouts


def add_risk(rollouts: list[Rollout], path: Path) -> None:
    """Give each rollout its p, if the risk model has scored T."""
    if not path.exists():
        return
    with np.load(path) as p:
        missing = [r.seed for r in rollouts if str(r.seed) not in p]
        if missing:
            sys.exit(f"{path} lacks seeds {missing}: rerun risk_model.py")
        for r in rollouts:
            r.scores["p"] = p[str(r.seed)]


def best_threshold(rollouts: list[Rollout], key: str, max_K: int = MAX_K) -> dict:
    """The (theta, K) with the highest TPR - FPR, ties to the earlier mean trigger step on failures.

    A missed failure counts as its full length, so missing one never looks early.
    """
    failed = np.array([r.failed for r in rollouts])
    best, best_rank = None, None
    for K in range(1, max_K + 1):
        # A rollout fires iff its peak is above theta, so only the peaks change which rollouts fire,
        # and the lowest theta that fires on a given set (a peak itself) fires on it earliest.
        peaks = np.array([window_min(r.scores[key], K).max(initial=-np.inf) for r in rollouts])
        for theta in {-np.inf, *peaks}:
            fires = peaks > theta
            tpr, fpr = fires[failed].mean(), fires[~failed].mean()
            if best_rank is not None and fpr - tpr > best_rank[0] + 1e-12:
                continue
            triggers = [trigger_step(r.scores[key], theta, K) for r in rollouts]
            rank = (round(fpr - tpr, 12), np.mean([r.length if t is None else t
                                                     for r, t in zip(rollouts, triggers) if r.failed]))
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best = {"theta": float(theta), "K": K, "tpr": float(tpr), "fpr": float(fpr),
                        "triggers": triggers}
    return best


def detection_curve(rollouts: list[Rollout], triggers: list[int | None]) -> list[tuple]:
    """(step, TPR, FPR) counting only triggers up to that step."""
    steps = np.array([np.inf if t is None else t for t in triggers])
    failed = np.array([r.failed for r in rollouts])
    return [(t, float((steps[failed] <= t).mean()), float((steps[~failed] <= t).mean()))
            for t in range(max(r.length for r in rollouts))]


def binomial_ci95(k: int, n: int) -> list[float]:
    """Wilson interval."""
    p, z2 = k / n, Z95 ** 2
    half = Z95 * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return [float((p + z2 / (2 * n) + sign * half) / (1 + z2 / n)) for sign in (-1, 1)]


def gate_plan(triggers: list[int | None], l_demo: float, step_lim: int) -> dict:
    """Estimated takeovers per rollout (r) and expert frames per takeover (f), #planning-estimates."""
    fired = [t for t in triggers if t is not None]
    return {"r": len(fired) / len(triggers), "r_ci95": binomial_ci95(len(fired), len(triggers)),
            "f": float(np.mean([min(l_demo, step_lim - t) for t in fired]))}


def uniform_plan(rollouts: list[Rollout], l_act: float, l_demo: float, step_lim: int) -> dict:
    """The same for uniform takeover, averaged over its draws."""
    reached = [min(r.length, l_act) for r in rollouts]
    frames = [min(l_demo, step_lim - u) for n in reached for u in range(int(n))]
    return {"r": float(np.mean(reached) / l_act), "f": float(np.mean(frames))}


def add_amounts(plans: dict[str, dict], l_demo: float) -> dict:
    """Rollouts each method needs for the frame level; the other levels once all methods are in."""
    F = FRAME_LEVEL_DEMOS * l_demo
    for plan in plans.values():
        plan["rollouts_for_F"] = F / (plan["r"] * plan["f"])
    if set(plans) != {*SCORE_KEYS, "uniform"}:
        return {"F": F}
    return {"F": F, "N_take": F / np.mean([p["f"] for p in plans.values()]),
            "N_roll": F / np.mean([p["r"] * p["f"] for p in plans.values()])}


def sweep(rollouts: list[Rollout], l_demo: float) -> tuple[dict, dict]:
    """sweep.json's content, and each gate's detection curve."""
    lengths = {failed: [r.length for r in rollouts if r.failed == failed] for failed in (True, False)}
    if not lengths[True] or not lengths[False]:
        sys.exit("T needs both failures and successes")
    step_lim, l_act = max(lengths[True]), float(np.median([r.length for r in rollouts]))
    gates, curves, plans = {}, {}, {}
    for gate, key in SCORE_KEYS.items():
        if any(key not in r.scores for r in rollouts):
            print(f"{gate}: no {key} in the logs, left out", file=sys.stderr)
            continue
        gates[gate] = best = best_threshold(rollouts, key)
        curves[gate] = detection_curve(rollouts, best["triggers"])
        plans[gate] = gate_plan(best["triggers"], l_demo, step_lim)
        best["triggers"] = {r.seed: t for r, t in zip(rollouts, best["triggers"])}
    plans["uniform"] = uniform_plan(rollouts, l_act, l_demo, step_lim)
    return {"L_ACT": l_act, "step_lim": step_lim, "longest_success": max(lengths[False]),
            "gates": gates, "levels": add_amounts(plans, l_demo),
            "plans": plans}, curves


def report(result: dict, rollouts: list[Rollout]) -> None:
    last = result["longest_success"]
    print(f"L_ACT {result['L_ACT']:g}, longest success {last} steps")
    for gate, g in result["gates"].items():
        hits = [g["triggers"][r.seed] for r in rollouts if r.failed]
        hits = [t for t in hits if t is not None]
        late = sum(t >= last for t in hits)
        print(f"{gate}: theta {g['theta']:.4g}, K {g['K']}, TPR {g['tpr']:.2f}, FPR {g['fpr']:.2f}; "
              f"fires on failures at step {np.percentile(hits, [10, 50, 90]).round()} (10/50/90%), "
              f"{late}/{len(hits)} after every success has ended")
    for method, plan in result["plans"].items():
        print(f"{method}: r {plan['r']:.2f}, f {plan['f']:.0f}, "
              f"about {plan['rollouts_for_F']:.0f} rollouts for F")
    print("levels: " + ", ".join(f"{k} {v:.0f}" for k, v in result["levels"].items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("--l_demo", type=float, required=True)
    args = parser.parse_args()

    run_dir = REPO_ROOT / "runs" / args.task
    rollouts = load_rollouts(run_dir / "T")
    add_risk(rollouts, run_dir / "risk_model" / "T_p.npz")
    result, curves = sweep(rollouts, args.l_demo)
    out = run_dir / "sweep"
    out.mkdir(exist_ok=True)
    (out / "sweep.json").write_text(json.dumps(result, indent=1) + "\n")
    with open(out / "curves.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gate", "step", "tpr", "fpr"])
        writer.writerows((gate, *point) for gate, curve in curves.items() for point in curve)
    report(result, rollouts)


if __name__ == "__main__":
    main()
