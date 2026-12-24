#!/usr/bin/env python3
"""Cut the collection logs into one training dataset per method at one budget unit's level.

From the repo root on meow3 (act-rocm env, no GPU), after collect.py:
    python intervention/cut_budget.py <task> frames [--methods uniform moredemos]
    python intervention/cut_budget.py <task> takeovers
    python intervention/cut_budget.py <task> rollouts
The last two need all three interactive logs; if one is too short, nothing is written and the level
to extend it to with collect.py is printed. Rerunning keeps datasets already cut.
Then, per dataset, process_data.sh and train_act.py with cut_<method>_<unit> as the dataset.

Writes data/cut_<method>_<unit>/<task>/: cut.json (the cut and its counts) and aloha_agilex/data/
(base demos, then the corrections). A cut equal to one of the method's others gets only a cut.json
naming that dataset. Also rebuilds runs/<task>/cuts.csv, the counts of every cut so far.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FRAME_LEVEL_DEMOS = 20  # docs/DECISIONS.md#budget-levels
INTERACTIVE = ("disagreement", "risk", "uniform")
UNITS = ("frames", "takeovers", "rollouts")
BASE, ENV_CFG = "demo_clean", "aloha_agilex"
FRAME_KEY = "action/left_arm_joint_states"  # one row per frame in every demo file
COUNTS = ("level", "rollouts", "takeovers", "frames", "failed", "failed_frames")


class ShortLog(Exception):
    """The log ends before the level."""

    def __init__(self, have: int):
        super().__init__(f"the log ends at {have}")
        self.have = have


@dataclass(frozen=True)
class Cut:
    """A log's prefix up to a level: what it cost, and the corrections it trains on."""
    level: int
    rollouts: int
    takeovers: int
    frames: int  # failed corrections included
    failed: int
    failed_frames: int
    episodes: tuple[tuple[int, int], ...]  # (correction, its first frames kept), successful ones


def cut_log(rows: Sequence[dict], unit: str, level: int) -> Cut:
    """Walk the log until `level` units are spent (docs/DECISIONS.md#budget-unit)."""
    spent = dict.fromkeys(UNITS, 0)
    failed, failed_frames, episodes = 0, 0, []
    for row in rows:
        if spent[unit] >= level:
            break
        spent["rollouts"] += 1
        if row["trigger_step"] is None:
            continue
        frames = row["frames"]
        if unit == "frames":
            frames = min(frames, level - spent["frames"])
        spent["takeovers"] += 1
        spent["frames"] += frames
        if row["failed"]:
            failed, failed_frames = failed + 1, failed_frames + frames
        else:
            episodes.append((row["correction"], frames))
    if spent[unit] < level:
        raise ShortLog(spent[unit])
    return Cut(level, spent["rollouts"], spent["takeovers"], spent["frames"], failed, failed_frames,
               tuple(episodes))


def budget_levels(logs: dict[str, list[dict]], F: int) -> dict[str, int]:
    """Every unit's level, from the interactive methods' frame cuts (docs/DECISIONS.md#budget-levels)."""
    cuts = [cut_log(logs[method], "frames", F) for method in INTERACTIVE]
    return {"frames": F, "takeovers": round(F / np.mean([c.frames / c.takeovers for c in cuts])),
            "rollouts": round(F / np.mean([c.frames / c.rollouts for c in cuts]))}


def num_frames(path: Path) -> int:
    with h5py.File(path, "r") as f:
        return len(f[FRAME_KEY])


def copy_first_frames(source: Path, target: Path, frames: int) -> None:
    """A demo file with only its first frames; `shape` and the metadata are not per frame."""
    def copy(name: str, item: h5py.Group | h5py.Dataset) -> None:
        if isinstance(item, h5py.Group):
            made = dst.require_group(name)
        else:
            per_frame = name.split("/")[0] in ("action", "state", "vision") and not name.endswith("/shape")
            made = dst.create_dataset(name, data=item[:frames] if per_frame else item[()], dtype=item.dtype)
        made.attrs.update(item.attrs)

    with h5py.File(source, "r") as src, h5py.File(target, "w") as dst:
        dst.attrs.update(src.attrs)
        src.visititems(copy)


def write_episodes(base: Sequence[Path], corrections: Path, cut: Cut, out: Path) -> None:
    """out/: the base demos, then the cut's corrections, numbered on."""
    out.mkdir(parents=True)
    for i, demo in enumerate(base):
        shutil.copyfile(demo, out / f"episode_{i:07d}.hdf5")
    for i, (correction, frames) in enumerate(cut.episodes, start=len(base)):
        source = corrections / f"episode_{correction:07d}.hdf5"
        target = out / f"episode_{i:07d}.hdf5"
        if frames == num_frames(source):
            shutil.copyfile(source, target)
        else:
            copy_first_frames(source, target, frames)


def check_files(method: str, rows: Sequence[dict], cut: Cut, corrections: Path) -> None:
    logged = {r["correction"]: r["frames"] for r in rows if r["correction"] is not None}
    for correction, _ in cut.episodes:
        path = corrections / f"episode_{correction:07d}.hdf5"
        if not path.exists():
            sys.exit(f"{method}: {path} is missing; rsync the whole collection log")
        if num_frames(path) != logged[correction]:
            sys.exit(f"{method}: {path} has {num_frames(path)} frames, its log says {logged[correction]}")


def load_log(run_dir: Path, method: str) -> list[dict]:
    path = run_dir / f"collect_{method}" / "rollouts.jsonl"
    if not path.exists():
        sys.exit(f"{path} is missing: collect {method} first (or leave it out with --methods)")
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_same_base(logs: dict[str, list[dict]]) -> None:
    bases = {m: sorted({r["checkpoint"] for r in rows}) for m, rows in logs.items() if m in INTERACTIVE}
    if len({c for found in bases.values() for c in found}) > 1:
        sys.exit(f"the logs were collected with different base models: {bases}")


def cut_all(logs: dict[str, list[dict]], methods: Sequence[str], unit: str, F: int) -> dict[str, Cut]:
    """Each method's cut; exits naming every log that is too short."""
    def attempt(names: Sequence[str], unit: str, level: int) -> dict[str, Cut]:
        cuts, short = {}, []
        for method in names:
            try:
                cuts[method] = cut_log(logs[method], unit, level)
            except ShortLog as e:
                short.append(f"  {method}: has {e.have} of {level} {unit}; "
                             f"extend it with collect.py --{unit} {level}")
        if short:
            sys.exit("nothing written, these logs are too short:\n" + "\n".join(short))
        return cuts

    if unit == "frames":
        return attempt(methods, unit, F)
    attempt(INTERACTIVE, "frames", F)  # the levels are read off these cuts
    levels = budget_levels(logs, F)
    print("levels: " + ", ".join(f"{u} {n}" for u, n in levels.items()))
    return attempt(methods, unit, levels[unit])


def save_cut(data: Path, task: str, method: str, unit: str, cut: Cut, base: Sequence[Path],
             corrections: Path) -> None:
    """Write the cut's dataset, or only its cut.json if another of the method's cuts is the same data."""
    name = f"cut_{method}_{unit}"
    folder = data / name / task
    # through JSON, so it compares equal to what a cut.json holds
    record = json.loads(json.dumps({"method": method, "unit": unit, **asdict(cut), "base_demos": len(base)}))
    if (folder / "cut.json").exists():
        old = json.loads((folder / "cut.json").read_text())
        if {k: v for k, v in old.items() if k != "dataset"} != record:
            sys.exit(f"{folder} holds a different cut; delete it, and any model trained on it, to cut again")
        print(f"{name}: already cut")
        return

    dataset = name
    for other in UNITS:
        path = data / f"cut_{method}_{other}" / task / "cut.json"
        if path.exists():
            old = json.loads(path.read_text())
            if (old["episodes"], old["base_demos"]) == (record["episodes"], record["base_demos"]):
                dataset = old["dataset"]
    partial = folder.with_name(f"{task}.partial")  # renamed when complete, so a kill leaves no short dataset
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    if dataset == name:
        write_episodes(base, corrections, cut, partial / ENV_CFG / "data")
    (partial / "cut.json").write_text(json.dumps({**record, "dataset": dataset}) + "\n")
    partial.rename(folder)
    print(f"{name}: {cut.rollouts} rollouts, {cut.takeovers} takeovers ({cut.failed} failed), "
          f"{cut.frames} frames ({cut.failed_frames} failed)"
          + (f"; same data as {dataset}, train that one only" if dataset != name else ""))


def write_table(data: Path, run_dir: Path) -> None:
    records = [json.loads(p.read_text()) for p in sorted(data.glob(f"cut_*/{run_dir.name}/cut.json"))]
    with open(run_dir / "cuts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ("method", "unit", *COUNTS, "dataset"), extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main(argv: Sequence[str] | None = None, root: Path = REPO_ROOT) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("unit", choices=UNITS)
    parser.add_argument("--methods", nargs="+", choices=(*INTERACTIVE, "moredemos"),
                        help="default: every method the unit applies to")
    args = parser.parse_args(argv)
    methods = args.methods or (*INTERACTIVE, *(["moredemos"] if args.unit == "frames" else []))
    if args.unit != "frames" and "moredemos" in methods:
        parser.error("moredemos is cut by frames only (docs/DECISIONS.md#method-set)")

    data, run_dir = root / "data", root / "runs" / args.task
    base = sorted((data / BASE / args.task / ENV_CFG / "data").glob("episode_*.hdf5"))
    if not base:
        sys.exit(f"no base demos in {data / BASE / args.task / ENV_CFG / 'data'}")
    F = round(FRAME_LEVEL_DEMOS * np.mean([num_frames(p) for p in base]))
    needed = methods if args.unit == "frames" else INTERACTIVE
    logs = {method: load_log(run_dir, method) for method in needed}
    check_same_base(logs)

    cuts = cut_all(logs, methods, args.unit, F)
    folders = {method: run_dir / f"collect_{method}" / "corrections" / "data" for method in methods}
    for method, cut in cuts.items():
        check_files(method, logs[method], cut, folders[method])
    for method, cut in cuts.items():
        save_cut(data, args.task, method, args.unit, cut, base, folders[method])
    write_table(data, run_dir)


if __name__ == "__main__":
    main()
