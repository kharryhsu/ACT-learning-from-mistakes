#!/usr/bin/env python3
"""Check train_act.py's records on fake runs. Needs h5py; no torch or GPU.

    python intervention/tests/test_train_records.py
"""
import contextlib
import csv
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_records import RunRecord, check_fingerprint, dataset_hash, source_state  # noqa: E402

SETTINGS, DATASET = {"steps": 400, "lr": 1e-5}, {"hash": "abc", "episodes": 2, "frames": 9}


def write_episode(d: str, i: int, frames: int, value: float = 0, pixel: int = 0) -> None:
    with h5py.File(Path(d) / f"episode_{i}.hdf5", "w") as f:
        f["action"] = np.full((frames, 14), value, np.float32)
        f["observations/qpos"] = np.zeros((frames, 14), np.float32)
        f["observations/images/cam_head"] = np.full((frames, 2, 2, 3), pixel, np.uint8)


def hash_of(*episodes: tuple) -> str:
    with tempfile.TemporaryDirectory() as d:
        for i, episode in enumerate(episodes):
            write_episode(d, i, *episode)
        return dataset_hash(d, len(episodes))


def log_rows(ckpt_dir: str) -> list[dict]:
    with open(Path(ckpt_dir) / "train_log.csv") as f:
        return list(csv.DictReader(f))


def sessions(ckpt_dir: str) -> list[dict]:
    return json.loads((Path(ckpt_dir) / "run.json").read_text())["sessions"]


def test_hash_follows_joint_data_order_and_episode_boundaries() -> None:
    base = hash_of((3, 1.0), (2, 1.0))
    assert base == hash_of((3, 1.0), (2, 1.0))
    assert base != hash_of((3, 1.0), (2, 2.0)), "changed action"
    assert base != hash_of((2, 1.0), (3, 1.0)), "same frames, split differently"
    assert base != hash_of((3, 1.0)), "missing episode"


def test_resume_drops_the_rows_it_redoes_and_keeps_counting_time() -> None:
    with tempfile.TemporaryDirectory() as d:
        first = RunRecord(d, 0, SETTINGS, DATASET, {"host": "a"})
        first.started -= 100
        first.log(200, {"loss": 2.0, "l1": 1.0, "kl": 0.1})
        first.checkpoint(200)
        first.log(400, {"loss": 1.0, "l1": 0.5, "kl": 0.05})  # then killed before its resume.pt
        second = RunRecord(d, 200, SETTINGS, DATASET, {"host": "b"})
        assert [r["step"] for r in log_rows(d)] == ["200"]
        second.log(400, {"loss": 1.5, "l1": 0.7, "kl": 0.05})
        second.checkpoint(400)
        rows = log_rows(d)
        assert [(r["step"], float(r["loss"])) for r in rows] == [("200", 2.0), ("400", 1.5)]
        assert float(rows[1]["seconds"]) >= 100, "time restarted at the resume"
        assert [(s["host"], s["from_step"], s["to_step"]) for s in sessions(d)] == [("a", 0, 200), ("b", 200, 400)]


def test_a_fresh_run_discards_records_of_one_killed_before_its_first_resume_point() -> None:
    with tempfile.TemporaryDirectory() as d:
        RunRecord(d, 0, SETTINGS, DATASET, {"host": "a"}).log(200, {"loss": 2.0, "l1": 1.0, "kl": 0.1})
        RunRecord(d, 0, SETTINGS, DATASET, {"host": "b"})
        assert log_rows(d) == [] and [s["host"] for s in sessions(d)] == ["b"]


def test_a_checkpoint_older_than_the_records_can_be_extended() -> None:
    with tempfile.TemporaryDirectory() as d:
        RunRecord(d, 18750, SETTINGS, DATASET, {"host": "a"}).checkpoint(20000)
        assert [(s["from_step"], s["to_step"]) for s in sessions(d)] == [(18750, 20000)]


def test_changed_data_or_settings_stop_a_resume() -> None:
    now = {"setting": "x", "lr": 1e-5, "dataset_hash": "abc"}
    check_fingerprint(now, now, Path("resume.pt"))
    for changed in ({"dataset_hash": "def"}, {"lr": 1e-4}):
        try:
            check_fingerprint({**now, **changed}, now, Path("resume.pt"))
        except SystemExit as e:
            assert next(iter(changed)) in str(e.code)
        else:
            raise AssertionError(f"resumed despite {changed}")


def test_resume_point_without_a_hash_warns_but_still_checks_the_settings() -> None:
    now, old = {"lr": 1e-5, "dataset_hash": "abc"}, {"lr": 1e-5}
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        check_fingerprint(old, now, Path("resume.pt"))
    assert "dataset" in err.getvalue()
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            check_fingerprint({"lr": 1e-4}, now, Path("resume.pt"))
    except SystemExit:
        return
    raise AssertionError("resumed with another learning rate")


def test_source_state_names_uncommitted_changes() -> None:
    with tempfile.TemporaryDirectory() as d:
        def git(*args: str) -> None:
            subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *args],
                           check=True, capture_output=True)
        git("init")
        (Path(d) / "a.py").write_text("1")
        git("add", "a.py")
        git("commit", "-m", "x")
        clean = source_state(Path(d))
        (Path(d) / "a.py").write_text("2")
        assert clean["commit"] and clean["changed"] == []
        assert source_state(Path(d)) == {"commit": clean["commit"], "changed": ["a.py"]}


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
