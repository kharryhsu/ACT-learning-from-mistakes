"""What train_act.py saves next to a checkpoint about how it was trained, and its resume check. Import
only.

Writes to the checkpoint folder:
train_log.csv   step, loss, l1, kl (means since the previous row) and seconds of training so far
run.json        settings, dataset (hash, episodes, frames) and one entry per session: machine, GPU,
                commits and uncommitted changes, first and last step, seconds
A session's last step and seconds are those of its last resume.pt.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py

LOSSES = ("loss", "l1", "kl")
COLUMNS = ("step", *LOSSES, "seconds")


def dataset_hash(dataset_dir: str | Path, num_episodes: int) -> str:
    """Hash of every episode's qpos and actions. Not the images: a different cut changes the joints
    too, and the images are gigabytes."""
    digest = hashlib.sha256()
    for i in range(num_episodes):
        with h5py.File(Path(dataset_dir) / f"episode_{i}.hdf5", "r") as f:
            for key in ("observations/qpos", "action"):
                data = f[key][()]
                digest.update(str(data.shape).encode())
                digest.update(data.tobytes())
    return digest.hexdigest()[:16]


def source_state(repo: Path) -> dict:
    """The repo's commit and its tracked files with uncommitted changes."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              check=True).stdout
    # A submodule's own edits are not listed here: call this on the submodule.
    changed = git("diff", "HEAD", "--name-only", "--ignore-submodules=dirty")
    return {"commit": git("rev-parse", "HEAD").strip(), "changed": changed.splitlines()}


def check_fingerprint(saved: dict, now: dict, path: Path) -> None:
    """Exit if a resume point comes from other data or settings."""
    if "dataset_hash" not in saved:
        print(f"WARNING: {path} does not say what data it was trained on; make sure the dataset has "
              "not changed since", file=sys.stderr)
        now = {k: v for k, v in now.items() if k != "dataset_hash"}
    if saved != now:
        sys.exit(f"{path} was written with different data or settings:\n  {saved}\n"
                 f"now:\n  {now}\nUse another --ckpt_dir or delete it.")


class RunRecord:
    """train_log.csv and run.json of one checkpoint folder, continued from start_step."""

    def __init__(self, ckpt_dir: str | Path, start_step: int, settings: dict, dataset: dict, session: dict):
        self.log_path, self.run_path = Path(ckpt_dir) / "train_log.csv", Path(ckpt_dir) / "run.json"
        self.started = time.time()
        past = []
        if start_step and self.run_path.exists():
            past = json.loads(self.run_path.read_text())["sessions"]
        self.seconds_before = sum(s["seconds"] for s in past)
        self.session = {**session, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "from_step": start_step, "to_step": start_step, "seconds": 0}
        self.run = {"settings": settings, "dataset": dataset, "sessions": [*past, self.session]}
        self._keep_rows_until(start_step)
        self._write_run()

    def _keep_rows_until(self, step: int) -> None:
        """Later rows are of steps about to be redone."""
        rows = []
        if self.log_path.exists():
            with open(self.log_path, newline="") as f:
                rows = [r for r in csv.DictReader(f) if int(r["step"]) <= step]
        with open(self.log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def _write_run(self) -> None:
        tmp = self.run_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.run, indent=1) + "\n")
        os.replace(tmp, self.run_path)

    def log(self, step: int, losses: dict[str, float]) -> None:
        seconds = self.seconds_before + time.time() - self.started
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f, lineterminator="\n").writerow(
                [step, *(f"{losses[k]:.6g}" for k in LOSSES), round(seconds)])

    def checkpoint(self, step: int) -> None:
        """Call with every resume.pt."""
        self.session.update(to_step=step, seconds=round(time.time() - self.started))
        self._write_run()
