#!/usr/bin/env python3
"""Smoke test for train_act.py: about a minute of one GPU.

Trains 10 steps, reruns with a 20-step budget (which must resume from step 10), checks the records and
that a resume point from other data is refused, then loads policy_last.ckpt the way the XPolicyLab
policy server does. Needs the demo_clean dataset
converted by process_data.sh. Run from the repo root in the act env:
    CUDA_VISIBLE_DEVICES=3 python intervention/tests/test_train_act.py
"""
import json
import os
import subprocess
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ACT_DIR = REPO_ROOT / "XPolicyLab" / "policy" / "ACT"
TRAIN = [sys.executable, str(REPO_ROOT / "intervention" / "train_act.py"),
         "demo_clean", "beat_block_hammer", "aloha_agilex", "joint",
         "--resume_every", "5", "--log_every", "5", "--val_every", "5", "--save_every", "0"]


def run_training(ckpt_dir: str, steps: int) -> str:
    result = subprocess.run(TRAIN + ["--steps", str(steps), "--ckpt_dir", ckpt_dir],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


def check_records(ckpt_dir: Path) -> None:
    steps = [line.split(",")[0] for line in (ckpt_dir / "train_log.csv").read_text().splitlines()]
    assert steps == ["step", "5", "10", "15", "20"], steps
    run = json.loads((ckpt_dir / "run.json").read_text())
    assert [(s["from_step"], s["to_step"]) for s in run["sessions"]] == [(0, 10), (10, 20)], run
    assert run["sessions"][0]["repo"]["commit"] and run["dataset"]["episodes"] == 50, run


def check_other_data_is_refused(ckpt_dir: Path) -> None:
    resume, stats = ckpt_dir / "resume.pt", ckpt_dir / "dataset_stats.pkl"
    good, stats_time = resume.read_bytes(), stats.stat().st_mtime_ns
    state = torch.load(resume, map_location="cpu", weights_only=True)
    state["fingerprint"]["dataset_hash"] = "other"
    torch.save(state, resume)
    result = subprocess.run(TRAIN + ["--steps", "30", "--ckpt_dir", str(ckpt_dir)], capture_output=True, text=True)
    assert result.returncode != 0 and "different data" in result.stderr, result.stderr[-2000:]
    assert stats.stat().st_mtime_ns == stats_time, "a refused run replaced the norm stats"
    resume.write_bytes(good)


def load_like_policy_server(ckpt_dir: str) -> None:
    sys.path[:0] = [str(ACT_DIR), str(REPO_ROOT)]
    from detr.act_policy import ACT
    from XPolicyLab.utils.process_data import get_action_dim

    cfg = yaml.safe_load((ACT_DIR / "deploy.yml").read_text())
    cfg.update(ckpt_dir=ckpt_dir, env_cfg_type="aloha_agilex", action_type="joint",
               action_dim=get_action_dim("aloha_agilex", "joint"))
    os.environ["ACT_ACTION_DIM"] = str(cfg["action_dim"])
    ACT(cfg, Namespace(**cfg))  # loads dataset_stats.pkl and policy_last.ckpt, strict


def main() -> None:
    with tempfile.TemporaryDirectory(dir=ACT_DIR) as ckpt_dir:  # same disk as real checkpoints
        first = run_training(ckpt_dir, 10)
        assert "step 10/10" in first and "val_loss" in first, first
        second = run_training(ckpt_dir, 20)
        assert "Resuming from step 10" in second and "step 20/20" in second, second
        assert "step 5/" not in second, "resumed run repeated finished steps"
        check_records(Path(ckpt_dir))
        check_other_data_is_refused(Path(ckpt_dir))
        load_like_policy_server(ckpt_dir)
    print("OK: trains, validates, resumes, records, refuses other data, and loads like the policy server")


if __name__ == "__main__":
    main()
