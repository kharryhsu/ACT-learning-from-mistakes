#!/usr/bin/env python3
"""Check the budget cutter on fake logs and demo files. Needs h5py; no simulator, torch or GPU.

    python intervention/tests/test_cut_budget.py
"""
import contextlib
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cut_budget import ShortLog, budget_levels, cut_log, main  # noqa: E402

TASK, ENV_CFG, L_DEMO = "click_bell", "aloha_agilex", 10  # so F = 200


def row(frames: int | None, failed: bool = False, correction: int | None = None) -> dict:
    """A rollout; frames None = no takeover."""
    took_over = frames is not None
    return {"trigger_step": 5 if took_over else None, "frames": frames or 0,
            "failed": failed if took_over else None, "correction": correction, "checkpoint": "base-0"}


def number(rows: list[dict]) -> list[dict]:
    """Give each correction with a file its episode number, as RunLog does."""
    n = 0
    for r in rows:
        if r["frames"]:
            r["correction"], n = n, n + 1
    return rows


def write_demo(path: Path, frames: int, value: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["source_format"] = "RoboTwin"
        f["action/left_arm_joint_states"] = np.full((frames, 6), value, np.float32)
        f["state/left_arm_joint_states"] = np.arange(frames * 6, dtype=np.float32).reshape(frames, 6)
        f["vision/cam_head/colors"] = np.array([b"jpg%d" % i for i in range(frames)], dtype="S9")
        f["vision/cam_head/shape"] = np.array([480, 640, 3], np.int32)
        f["instructions"] = "click the bell"


def fake_repo(root: Path, logs: dict[str, list[dict]]) -> None:
    for i in range(3):
        write_demo(root / "data/demo_clean" / TASK / ENV_CFG / "data" / f"episode_{i:07d}.hdf5", L_DEMO)
    for method, rows in logs.items():
        write_log(root, method, rows)


def write_log(root: Path, method: str, rows: list[dict]) -> None:
    log_dir = root / "runs" / TASK / f"collect_{method}"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in number(rows)))
    for r in rows:
        if r["correction"] is not None:
            write_demo(log_dir / "corrections/data" / f"episode_{r['correction']:07d}.hdf5",
                       r["frames"], value=100 + r["correction"])


def run(root: Path, *argv: str) -> tuple[str, str | None]:
    """main's printed output, and its exit message if it refused."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            main([TASK, *argv], root)
        except SystemExit as e:
            return out.getvalue(), str(e.code)
    return out.getvalue(), None


def lengths(root: Path, dataset: str) -> list[int]:
    out = []
    for path in sorted((root / "data" / dataset / TASK / ENV_CFG / "data").iterdir()):
        with h5py.File(path) as f:
            out.append(len(f["action/left_arm_joint_states"]))
    return out


def test_frame_cut_ends_exactly_at_the_level_inside_a_takeover() -> None:
    cut = cut_log(number([row(30), row(None), row(30), row(30)]), "frames", 50)
    assert (cut.frames, cut.takeovers, cut.rollouts) == (50, 2, 3)
    assert cut.episodes == ((0, 30), (1, 20))


def test_failed_corrections_are_charged_but_not_trained_on() -> None:
    cut = cut_log(number([row(30, failed=True), row(0, failed=True), row(30)]), "frames", 40)
    assert (cut.frames, cut.takeovers, cut.failed, cut.failed_frames) == (40, 3, 2, 30)
    assert cut.episodes == ((1, 10),)


def test_takeover_and_rollout_cuts_keep_whole_corrections() -> None:
    rows = number([row(30), row(None), row(25), row(None), row(30)])
    takeovers, rollouts = cut_log(rows, "takeovers", 2), cut_log(rows, "rollouts", 4)
    assert (takeovers.frames, takeovers.rollouts) == (55, 3)
    assert (rollouts.frames, rollouts.takeovers, rollouts.rollouts) == (55, 2, 4)


def test_short_log_is_refused_with_what_it_has() -> None:
    try:
        cut_log(number([row(30), row(None)]), "frames", 50)
    except ShortLog as e:
        assert e.have == 30
    else:
        raise AssertionError("a log short of its level was cut")


def test_levels_give_the_average_method_F_frames_and_ignore_extensions() -> None:
    logs = {"disagreement": number([row(None), row(50)] * 4), "risk": number([row(50)] * 4),
            "uniform": number([row(25)] * 8)}
    # f = 50, 50, 25 and r f = 25, 50, 25 frames
    expected = {"frames": 200, "takeovers": round(200 / (125 / 3)), "rollouts": round(200 / (100 / 3))}
    assert budget_levels(logs, 200) == expected
    logs["uniform"] += number([row(99)] * 5)
    assert budget_levels(logs, 200) == expected


def test_dataset_is_base_demos_plus_clipped_corrections() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        fake_repo(root, {"uniform": [row(150), row(80)]})
        _, refused = run(root, "frames", "--methods", "uniform")
        assert refused is None, refused
        assert lengths(root, "cut_uniform_frames") == [10, 10, 10, 150, 50]
        clipped = root / "data/cut_uniform_frames" / TASK / ENV_CFG / "data/episode_0000004.hdf5"
        with h5py.File(clipped) as f:
            assert (f["action/left_arm_joint_states"][()] == 101).all()
            assert f["state/left_arm_joint_states"][-1, -1] == 50 * 6 - 1
            assert len(f["vision/cam_head/colors"]) == 50 and f["vision/cam_head/colors"][49] == b"jpg49"
            assert f["vision/cam_head/shape"][()].tolist() == [480, 640, 3]
            assert f["instructions"][()] == b"click the bell" and f.attrs["source_format"] == "RoboTwin"
        source = root / "runs" / TASK / "collect_uniform/corrections/data/episode_0000001.hdf5"
        with h5py.File(source) as f:
            assert len(f["action/left_arm_joint_states"]) == 80, "the log's own file was changed"


def test_short_logs_are_all_named_and_nothing_is_written() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        # N_take = 200 / mean(50, 50, 25) = 5; both gates stop at 4
        fake_repo(root, {"disagreement": [row(50) for _ in range(4)],
                         "risk": [row(50) for _ in range(4)], "uniform": [row(25) for _ in range(8)]})
        _, refused = run(root, "takeovers")
        assert "disagreement" in refused and "risk" in refused and "uniform" not in refused
        assert "--takeovers 5" in refused
        assert not list((root / "data").glob("cut_*"))


def test_identical_cut_points_to_the_first_dataset() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        fake_repo(root, {m: [row(50) for _ in range(4)] for m in ("disagreement", "risk", "uniform")})
        assert run(root, "frames", "--methods", "disagreement", "risk", "uniform")[1] is None
        out, refused = run(root, "takeovers")
        assert refused is None, refused
        assert "cut_risk_frames" in out
        assert not (root / "data/cut_risk_takeovers" / TASK / ENV_CFG).exists()
        with open(root / "runs" / TASK / "cuts.csv") as f:
            table = {(r["method"], r["unit"]): r for r in csv.DictReader(f)}
        assert len(table) == 6
        assert table["risk", "takeovers"]["dataset"] == "cut_risk_frames"
        assert table["risk", "takeovers"]["frames"] == "200"


def test_rerun_keeps_the_same_cut_and_refuses_a_different_one() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        fake_repo(root, {"uniform": [row(150), row(80)]})
        run(root, "frames", "--methods", "uniform")
        assert run(root, "frames", "--methods", "uniform")[1] is None
        write_log(root, "uniform", [row(120), row(90)])
        assert "cut_uniform_frames" in run(root, "frames", "--methods", "uniform")[1]
        assert lengths(root, "cut_uniform_frames") == [10, 10, 10, 150, 50]


def test_correction_file_that_disagrees_with_the_log_is_refused() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        fake_repo(root, {"uniform": [row(150), row(80)]})
        write_demo(root / "runs" / TASK / "collect_uniform/corrections/data/episode_0000000.hdf5", 149)
        assert "149" in run(root, "frames", "--methods", "uniform")[1]
        assert not (root / "data/cut_uniform_frames" / TASK / ENV_CFG).exists()


def test_logs_from_different_base_models_are_refused() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        other = [{**row(50), "checkpoint": "base-1"} for _ in range(4)]
        fake_repo(root, {"disagreement": [row(50) for _ in range(4)], "risk": other,
                         "uniform": [row(50) for _ in range(4)]})
        assert "base-1" in run(root, "takeovers")[1]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
