# intervention/takeover_test.py
# Feasibility test for mid-episode expert takeover. Does NOT save any data.
#
# Flow per episode (inside the normal eval loop):
#   1. ACT acts for a random t in [T_MIN, T_MAX] actions
#   2. is_episode_end is patched to stop the rollout at t
#   3. notify_trial_end is patched: the env is still alive there, so the
#      scripted expert takes over from the current state and we record
#      plan_success and check_success()
import sys

sys.path.append("./")
sys.path.append("./scripts")

import atexit
import csv
import os
import random

from scripts import eval_policy_xpolicylab as E

T_MIN, T_MAX = 50, 300
OUT_CSV = "eval_result_csv_rollouts/takeover_test.csv"

state = {"env": None, "t": None}
rows = []  # (seed, t, kind, plan_ok, success_or_error)

_orig_end = E.is_episode_end
_orig_notify = E.notify_trial_end


def patched_end(env):
    state["env"] = env
    # first check of a new episode: pick the handoff step
    if env.take_action_cnt == 0 or state["t"] is None:
        state["t"] = random.randint(T_MIN, T_MAX)
    if env.take_action_cnt >= state["t"]:
        return True
    return _orig_end(env)


def expert_phase(env):
    """Hand control to the scripted expert from the current state."""
    env.need_plan = True
    env.plan_success = True
    env.left_joint_path, env.right_joint_path = [], []
    env.together_open_gripper(save_freq=None)  # drop the hammer if ACT holds it
    env.delay(1, save_freq=None)               # let it settle
    env.play_once()
    return bool(env.plan_success), bool(env.check_success())


def patched_notify(model_client, task_name, seed, success):
    env, t = state["env"], state["t"]
    if env is not None and env.eval_success:
        rows.append((seed, t, "acted_success", "", ""))
    else:
        try:
            plan_ok, ok = expert_phase(env)
            rows.append((seed, t, "expert", plan_ok, ok))
        except Exception as e:
            rows.append((seed, t, "error", "", repr(e)[:80]))
    print(f"\nTAKEOVER seed={seed} t={t} -> {rows[-1][2:]}")
    state["t"] = None  # re-pick t for the next episode
    return _orig_notify(model_client, task_name, seed, success)


def summary():
    exp = [r for r in rows if r[2] == "expert"]
    print(
        f"\nTAKEOVER SUMMARY: {len(rows)} episodes, "
        f"acted_success={sum(r[2] == 'acted_success' for r in rows)}, "
        f"errors={sum(r[2] == 'error' for r in rows)}, "
        f"expert plan_ok={sum(bool(r[3]) for r in exp)}/{len(exp)}, "
        f"expert success={sum(bool(r[4]) for r in exp)}/{len(exp)}"
    )
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "t", "kind", "plan_ok", "success"])
        w.writerows(rows)


E.is_episode_end = patched_end
E.notify_trial_end = patched_notify
atexit.register(summary)

if __name__ == "__main__":
    from test_render import Sapien_TEST

    Sapien_TEST()
    parsed_args = E.parse_args()
    assert not E.parse_bool(parsed_args.get("eval_batch", False)), "run without eval_batch"
    E.main(parsed_args)