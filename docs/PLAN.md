# Plan: the shared infrastructure

What we are about to build, for review before it is written. Each section is deleted by the PR that
builds it: exact signatures and formats move into the code's docstrings, a one-line role into
`docs/ARCHITECTURE.md`, "Components". Nothing else links here. Why each choice: the cited
`docs/DECISIONS.md` entries. How the pieces hook into the upstream code without editing it: the
attachment points in each section.

Sections follow the order the pieces are needed, from what unblocks the task owners now to the
analysis. Each is built by whoever gets to it first.

## 1. Unblock the task owners

### Expert contract (task owners write, the takeover hook calls)

```python
# intervention/experts/<task>.py
def takeover(env) -> None:
    """Finish the task from env's current state."""
```

**Used by** the takeover hook (`intervention/takeover.py`) on the live env when a gate fires, and by the episode core
from the initial state (expert check, frozen lists, more demos). The hook stops it at success or
`step_lim` by raising `ExpertStop` from inside a recorded frame.

**Does:** run only the stages the current state has not met yet, from the earliest unmet one, through
`env.move(...)`; leave `env.plan_success` as the planner set it (the hook reads it for the stop cause).

**Does not:**
- move unrecorded (`save_freq=None`, resets, a gripper release first): every expert frame counts in
  the budget (`#control-units`);
- write files, count frames or stop itself: the hook does that;
- catch `ExpertStop` with `except:` or `except BaseException` (`except Exception` is fine): it would
  run past `step_lim`.

## 2. Risk score in the policy server

`intervention/policy_server.py` serves `s` and `features` in `step_info`; `p` is still `None`. Left:
`--risk_model`, which fills `p` during collection (`intervention/collect.py`). The sweep computes T's `p` offline
from T's logged features with the trained risk model, so A and T can run in either order.

Open: does the gripper dominate `s`? Check on a few base rollouts (`#parameters`).

## 3. Choose the gates (offline, on T)

| Component | Needs | Does |
|---|---|---|
| Risk model | A logs (fake first) | MLP on features + $t$ + $s$; loaded by the server wrapper; adds `p` to T's logs for `intervention/sweep_thresholds.py` |

## 4. Build datasets and train

| Component | Needs | Does |
|---|---|---|
| Budget cutter | collection logs | $N_{\text{take}}$, $N_{\text{roll}}$; `data/cut_<method>_<unit>/` datasets; counts table (`#budget-levels`) |
| Training records | `train_act.py` | loss terms, kept checkpoints, wall-clock, git and submodule commits, dataset fingerprint |

## 5. Evaluate and report

| Component | Needs | Does |
|---|---|---|
| Analysis | eval CSVs | paired McNemar, intervals, figures; protocol agreed with the team |
