#!/usr/bin/env python3
"""Collect one method's corrections on the task's frozen collection list.

Except for moredemos, start intervention/policy_server.py for the base checkpoint first. Then from
the repo root in the RoboTwin env:
    python intervention/collect.py <task> --method disagreement --checkpoint <ckpt> --port <port> \\
        --theta <theta> --K <K> --frames <F>
    python intervention/collect.py <task> --method uniform --checkpoint <ckpt> --port <port> \\
        --l_act <L_ACT> --frames <F>
    python intervention/collect.py <task> --method moredemos --frames <F>
risk takes the same arguments as disagreement and needs a server with a risk model.
Stops once every level given (--frames, --takeovers, --rollouts) is reached. Rerun the same command
to resume; higher or further levels extend the log.

Writes runs/<task>/collect_<method>/, in episodes.py's format.
"""
from __future__ import annotations

import argparse
import sys
from typing import Callable, Sequence

import numpy as np

from episodes import REPO_ROOT, RunLog, Sim, git_commit, open_sim, walk
from gates import SCORE_KEYS, ThresholdGate

ACT_ARGS = ("checkpoint", "port")
METHOD_ARGS = {"disagreement": (*ACT_ARGS, "theta", "K"), "risk": (*ACT_ARGS, "theta", "K"),
               "uniform": (*ACT_ARGS, "l_act"), "moredemos": ()}
LEVELS = {"frames": lambda rows: sum(r["frames"] for r in rows),
          "takeovers": lambda rows: sum(r["trigger_step"] is not None for r in rows),
          "rollouts": len}


def uniform_step(seed: int, l_act: float) -> int:
    """Uniform takeover's step, in [0, L_ACT) (docs/DECISIONS.md#random-control)."""
    return int(np.random.default_rng(seed).uniform(0, l_act))


def make_trigger(settings: dict, seed: int) -> Callable[[int, dict], bool]:
    """run_act's should_stop for one rollout."""
    method = settings["method"]
    if method == "uniform":
        step = uniform_step(seed, settings["L_ACT"])
        return lambda t, info: t == step
    key = SCORE_KEYS[method]
    gate = ThresholdGate(key, settings["theta"], settings["K"])

    def fires(t: int, info: dict) -> bool:
        if info[key] is None:
            sys.exit(f"the policy server serves no {key}: the {method} gate cannot run")
        return gate(t, info)
    return fires


def rollout(sim: Sim, log: RunLog, settings: dict) -> Callable[[int], dict]:
    """walk's run_one: one episode, handed to the expert when the method says so."""
    save_dir, commit = log.dir / "corrections", git_commit()

    def run_one(seed: int) -> dict:
        episode, steps_act, takeover = log.next_correction(), 0, None
        if settings["method"] == "moredemos":
            takeover = sim.run_demo(seed, save_dir, episode)
        else:
            act = sim.run_act(seed, make_trigger(settings, seed))
            steps_act, end = act.steps, act.end
            log.save_steps(seed, act.records)
            if end == "stopped":
                takeover = sim.run_takeover(save_dir, episode)
        if takeover is not None:
            end = takeover.stop_cause
        return {"steps_act": steps_act, "trigger_step": steps_act if takeover else None,
                "frames": takeover.frames if takeover else 0,
                "outcome": "success" if end == "success" else "fail", "stop_cause": end,
                "failed": end != "success" if takeover else None,
                "correction": episode if takeover and takeover.saved else None,
                **settings, "commit": commit}
    return run_one


def collect(sim: Sim, log: RunLog, seeds: Sequence[int], settings: dict,
            levels: dict[str, int]) -> bool:
    """Extend the log until every level is reached; False if the seeds ran out first."""
    for row in log.rows:
        logged = {k: row[k] for k in settings}
        if logged != settings:
            sys.exit(f"{log.dir} was collected with {logged}, not {settings}")
    return walk(seeds, log, rollout(sim, log, settings),
                lambda rows: all(LEVELS[unit](rows) >= level for unit, level in levels.items()))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("--method", choices=METHOD_ARGS, required=True)
    parser.add_argument("--checkpoint", help="the folder the policy server loaded, for the log")
    parser.add_argument("--port", type=int)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--theta", type=float, help="the gate's threshold, from the sweep")
    parser.add_argument("--K", type=int, help="the gate's patience, from the sweep")
    parser.add_argument("--l_act", type=float, help="L_ACT, from the sweep")
    for unit in LEVELS:
        parser.add_argument(f"--{unit}", type=int, help=f"collect at least this many {unit}")
    args = parser.parse_args(argv)

    needed = METHOD_ARGS[args.method]
    for name in sorted({name for names in METHOD_ARGS.values() for name in names}):
        if (getattr(args, name) is not None) != (name in needed):
            parser.error(f"--method {args.method} {'needs' if name in needed else 'takes no'} --{name}")
    if all(getattr(args, unit) is None for unit in LEVELS):
        parser.error(f"give a level to stop at: {', '.join('--' + unit for unit in LEVELS)}")
    return args


def main() -> None:
    args = parse_args()
    settings = {"method": args.method, "theta": args.theta, "K": args.K, "L_ACT": args.l_act,
                "checkpoint": args.checkpoint}
    levels = {unit: getattr(args, unit) for unit in LEVELS if getattr(args, unit) is not None}
    seed_list = REPO_ROOT / "intervention" / "seed_lists" / f"{args.task}_collection.txt"
    seeds = [int(line) for line in seed_list.read_text().split()]

    log = RunLog(REPO_ROOT / "runs" / args.task / f"collect_{args.method}")
    reached = collect(open_sim(args.task, args.host, args.port), log, seeds, settings, levels)
    counts = ", ".join(f"{count(log.rows)} {unit}" for unit, count in LEVELS.items())
    failed = sum(r["failed"] is True for r in log.rows)
    print(f"{args.task} {args.method}: {counts}, {failed} failed corrections, "
          f"{len(log.skipped)} seeds skipped; log in {log.dir}")
    if not reached:
        sys.exit(f"the collection list ran out before {levels}: the method hit the rollout cap")


if __name__ == "__main__":
    main()
