#!/usr/bin/env python3
"""Train the risk gate's failure predictor on set A and score set T with it.

From the repo root in the act env on meow3 (CPU only, about a minute):
    CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= python intervention/risk_model.py <task>
Rerun it once T's logs exist or grow: training is seeded, so the model stays the same. Then rerun
sweep_thresholds.py.

Writes runs/<task>/risk_model/: model.pt (for policy_server.py --risk_model), T_p.npz (seed -> p per
step), cv.json (held-out loss per L2 weight) and cv_by_step.csv (per step, held-out mean p of each
outcome and the AUC between rollouts still running). Mean p climbing on successes means the model
acts as a timer.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import softplus

from sweep_thresholds import load_rollouts

REPO_ROOT = Path(__file__).resolve().parents[1]
HIDDEN = 64
LR, EPOCHS = 1e-3, 200  # full batch
L2_GRID = (1e-2, 3e-2, 1e-1, 3e-1, 1.0)
FOLDS = 5
WORKERS, WORKER_THREADS = 8, 2  # meow3 is shared: 16 of its 64 cores


class RiskModel(torch.nn.Module):
    """p_t from ACT's features, s_t and t / step_lim (docs/DECISIONS.md#gates)."""

    def __init__(self, feature_dim: int, step_lim: int):
        super().__init__()
        self.step_lim = step_lim
        self.register_buffer("mean", torch.zeros(feature_dim + 2))
        self.register_buffer("std", torch.ones(feature_dim + 2))
        self.net = torch.nn.Sequential(torch.nn.Linear(feature_dim + 2, HIDDEN), torch.nn.ReLU(),
                                       torch.nn.Linear(HIDDEN, 1))

    def inputs(self, features, s, t) -> torch.Tensor:
        columns = (np.atleast_2d(features), np.atleast_1d(s), np.atleast_1d(t) / self.step_lim)
        return torch.from_numpy(np.column_stack(columns).astype(np.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)[:, 0]

    @torch.no_grad()
    def prob(self, features, s, t):
        """p of one step (a float), or of every step of a rollout (an array)."""
        p = torch.sigmoid(self(self.inputs(features, s, t))).numpy()
        return float(p[0]) if np.ndim(s) == 0 else p


def class_mean_loss(logits: torch.Tensor, failed: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on the episode's outcome, averaged over each outcome's steps, then added."""
    return softplus(-logits[failed]).mean() + softplus(logits[~failed]).mean()


def train(rollouts: list, l2: float, seed: int, step_lim: int) -> RiskModel:
    torch.manual_seed(seed)
    model = RiskModel(rollouts[0].scores["features"].shape[1], step_lim)
    x = torch.cat([model.inputs(r.scores["features"], r.scores["s"], np.arange(r.length))
                   for r in rollouts])
    failed = torch.cat([torch.full((r.length,), r.failed) for r in rollouts])
    model.mean, std = x.mean(0), x.std(0)
    model.std = torch.where(std > 1e-6, std, torch.ones_like(std))
    weights = [layer.weight for layer in model.net if hasattr(layer, "weight")]
    optimizer = torch.optim.Adam(model.parameters(), LR)
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        (class_mean_loss(model(x), failed) + l2 * sum((w ** 2).sum() for w in weights)).backward()
        optimizer.step()
    return model


def score(model: RiskModel, rollout) -> np.ndarray:
    return model.prob(rollout.scores["features"], rollout.scores["s"], np.arange(rollout.length))


def make_folds(failed: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Each rollout's fold, both outcomes spread evenly."""
    rng, folds = np.random.default_rng(seed), np.empty(len(failed), int)
    for outcome in (True, False):
        members = rng.permutation(np.flatnonzero(failed == outcome))
        folds[members] = np.arange(len(members)) % n_folds
    return folds


def _start_worker(rollouts: list, step_lim: int) -> None:
    global _data
    torch.set_num_threads(WORKER_THREADS)
    _data = rollouts, step_lim


def _held_out(job: tuple) -> dict[int, np.ndarray]:
    """p of the held-out rollouts, by index."""
    l2, seed, folds, k = job
    rollouts, step_lim = _data
    model = train([r for r, f in zip(rollouts, folds) if f != k], l2, seed, step_lim)
    return {i: score(model, rollouts[i]) for i in np.flatnonzero(folds == k)}


def cross_validate(rollouts: list, step_lim: int, l2_grid: tuple, splits: int) -> dict:
    """Per L2 weight and split, every rollout's held-out p; a rollout's steps share one fold."""
    failed = np.array([r.failed for r in rollouts])
    n_folds = min(FOLDS, failed.sum(), (~failed).sum())
    if n_folds < 2:
        sys.exit("A needs at least two failures and two successes")
    jobs = [(l2, split, make_folds(failed, n_folds, split), k)
            for l2 in l2_grid for split in range(splits) for k in range(n_folds)]
    with ProcessPoolExecutor(WORKERS, multiprocessing.get_context("spawn"), _start_worker,
                             (rollouts, step_lim)) as pool:
        results = list(pool.map(_held_out, jobs))
    held_out = {l2: [{} for _ in range(splits)] for l2 in l2_grid}
    for (l2, split, _, _), part in zip(jobs, results):
        held_out[l2][split].update(part)
    return {l2: [[p[i] for i in range(len(rollouts))] for p in parts]
            for l2, parts in held_out.items()}


def held_out_loss(ps: list[np.ndarray], failed: np.ndarray) -> float:
    p = np.clip(np.concatenate(ps), 1e-7, 1 - 1e-7)
    y = np.repeat(failed, [len(x) for x in ps])
    return float(-np.log(p[y]).mean() - np.log(1 - p[~y]).mean())


def auc(failures: np.ndarray, successes: np.ndarray) -> float:
    """The chance that a random failure scores above a random success."""
    pairs = failures[:, None] - successes
    return float((pairs > 0).mean() + 0.5 * (pairs == 0).mean())


def by_step(ps: list[np.ndarray], failed: np.ndarray) -> list[dict]:
    """Per step up to the longest success, over the rollouts still running."""
    rows = []
    for t in range(max(len(p) for p, f in zip(ps, failed) if not f)):
        fail = np.array([p[t] for p, f in zip(ps, failed) if f and len(p) > t])
        succ = np.array([p[t] for p, f in zip(ps, failed) if not f and len(p) > t])
        rows.append({"step": t, "n_fail": len(fail), "n_success": len(succ),
                     "p_fail": float(fail.mean()), "p_success": float(succ.mean()),
                     "auc": auc(fail, succ)})
    return rows


def load(path: str | Path, checkpoint: str) -> RiskModel:
    """The saved model; refuses one trained on another ACT checkpoint's features."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if Path(checkpoint).name != Path(saved["checkpoint"]).name:
        raise ValueError(f"{path} was trained on {saved['checkpoint']}, not {checkpoint}")
    model = RiskModel(saved["feature_dim"], saved["step_lim"])
    model.load_state_dict(saved["state"])
    return model


def run(run_dir: Path, l2_grid: tuple = L2_GRID, splits: int = 3) -> None:
    rollouts = load_rollouts(run_dir / "A", ("features", "s"))
    failed = np.array([r.failed for r in rollouts])
    rows = [json.loads(line) for line in (run_dir / "A" / "rollouts.jsonl").read_text().splitlines()]
    checkpoint = rows[0]["checkpoint"]  # run_rollouts.py keeps a log to one checkpoint
    step_lim = max(r.length for r in rollouts)

    held_out = cross_validate(rollouts, step_lim, l2_grid, splits)
    losses = {l2: float(np.mean([held_out_loss(ps, failed) for ps in parts]))
              for l2, parts in held_out.items()}
    l2 = min(losses, key=losses.get)
    tables = [by_step(ps, failed) for ps in held_out[l2]]
    steps = [{key: float(np.mean([row[key] for row in same])) for key in same[0]}
             for same in zip(*tables)]

    out = run_dir / "risk_model"
    out.mkdir(exist_ok=True)
    model = train(rollouts, l2, 0, step_lim)
    torch.save({"state": model.state_dict(), "feature_dim": len(model.mean) - 2,
                "step_lim": step_lim, "checkpoint": checkpoint}, out / "model.pt")
    (out / "cv.json").write_text(json.dumps(
        {"l2": l2, "held_out_loss": losses, "failures": int(failed.sum()),
         "successes": int((~failed).sum()), "checkpoint": checkpoint}, indent=1) + "\n")
    with open(out / "cv_by_step.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, steps[0])
        writer.writeheader()
        writer.writerows(steps)

    print("held-out loss per L2 weight: " + ", ".join(f"{k:g}: {v:.3f}" for k, v in losses.items())
          + f"; using {l2:g} (a constant p = 0.5 scores {2 * np.log(2):.3f})")
    for row in steps[::10]:
        print("step {step:.0f}: {n_success:.0f} successes with mean p {p_success:.2f}, "
              "{n_fail:.0f} failures with {p_fail:.2f}, AUC {auc:.2f}".format(**row))
    if not (run_dir / "T" / "rollouts.jsonl").exists():
        print("no T logs yet: rerun to score them")
        return
    T = load_rollouts(run_dir / "T", ("features", "s"))
    np.savez(out / "T_p.npz", **{str(r.seed): score(model, r) for r in T})
    print(f"scored {len(T)} rollouts of T")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("task")
    args = parser.parse_args()
    run(REPO_ROOT / "runs" / args.task)


if __name__ == "__main__":
    main()
