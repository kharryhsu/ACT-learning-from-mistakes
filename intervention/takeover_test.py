# intervention/takeover_test.py
# Feasibility test for mid-episode expert takeover. Does NOT save any data.
#
# Flow per episode (inside the normal eval loop):
#   1. ACT acts for a random t in [T_MIN, T_MAX] actions
#   2. is_episode_end is patched to stop the rollout at t
#   3. notify_trial_end is patched: the env is still alive there, so the
#      scripted expert takes over from the current state and we record
#      plan_success and check_success()
import traceback
import sys
import numpy as np

sys.path.append("./")
sys.path.append("./scripts")

import atexit
import csv
import os
import random

from scripts import eval_policy_xpolicylab as E

T_MIN, T_MAX = 200, 300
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


SAVE_ROOT = os.environ.get("TAKEOVER_SAVE")  # e.g. data/demo_takeover/beat_block_hammer/aloha_agilex
saved_seeds = []

if SAVE_ROOT:
    os.makedirs(SAVE_ROOT, exist_ok=True)
    seed_file = os.path.join(SAVE_ROOT, "seed.txt")
    if os.path.exists(seed_file):
        saved_seeds = [int(s) for s in open(seed_file).read().split()]


def guard_grasp(env):
    """Turn a crash inside grasp_actor into a failed plan instead of an exception."""
    if getattr(env, "_grasp_guarded", False):
        return
    env._grasp_guarded = True
    orig = env.grasp_actor

    def safe(*args, **kwargs):
        try:
            return orig(*args, **kwargs)
        except Exception as e:
            print("GRASP EXCEPTION:", repr(e)[:100])
            env.plan_success = False
            return None, []

    env.grasp_actor = safe


def expert_phase(env, seed):
    """Hand control to the scripted expert; record only its segment if TAKEOVER_SAVE is set."""
    guard_grasp(env)
    env.need_plan = True
    env.plan_success = True
    env.left_joint_path, env.right_joint_path = [], []

    # how far ACT moved the hammer from its spawn point (x, y, in cm), measured before the gripper opens
    p = env.hammer.get_pose().p
    disp = float(np.linalg.norm(p[:2] - np.array([0.0, -0.06]))) * 100
    print(f"HANDOVER hammer {p.round(3)} DISP_CM {disp:.1f} block {env.block.get_pose().p.round(3)}")

    env.together_open_gripper(save_freq=None)  # drop the hammer if ACT holds it (not recorded)
    env.delay(1, save_freq=None)               # let it settle (not recorded)

    recording = SAVE_ROOT is not None
    if recording:
        env.save_data = True
        env.save_dir = SAVE_ROOT
        env.ep_num = len(saved_seeds)
        env.FRAME_IDX = 0

    env.play_once()
    plan_ok, ok = bool(env.plan_success), bool(env.check_success())
    print("AFTER hammer", env.hammer.get_pose().p.round(3), "plan_ok", plan_ok, "ok", ok)

    if recording:
        try:
            if plan_ok and ok and env.FRAME_IDX > 0:
                env.merge_pkl_to_hdf5_video(instructions=[str(env.get_instruction() or "beat block hammer")])
                saved_seeds.append(seed)
                with open(os.path.join(SAVE_ROOT, "seed.txt"), "w") as f:
                    f.write(" ".join(str(s) for s in saved_seeds))
                print("SAVED demo for seed", seed, "as episode", env.ep_num)
            if env.FRAME_IDX > 0:
                env.remove_data_cache()
        except Exception as e:
            print("record error:", repr(e)[:120])
        finally:
            env.save_data = False
    return plan_ok, ok, disp


def patched_notify(model_client, task_name, seed, success):
    env, t = state["env"], state["t"]
    if env is None or env.take_action_cnt == 0:
        # renderer failed before ACT acted: this is not a takeover, skip it
        rows.append((seed, t, "no_rollout", "", "", ""))
    elif env.eval_success:
        rows.append((seed, t, "acted_success", "", "", ""))
    else:
        try:
            plan_ok, ok, disp = expert_phase(env, seed)
            rows.append((seed, t, "expert", plan_ok, ok, round(disp, 1)))
        except Exception as e:
            traceback.print_exc()
            rows.append((seed, t, "error", "", repr(e)[:80], ""))
    print(f"\nTAKEOVER seed={seed} t={t} -> {rows[-1][2:]}")
    state["t"] = None  # re-pick t for the next episode
    return _orig_notify(model_client, task_name, seed, success)


def summary():
    exp = [r for r in rows if r[2] == "expert"]
    far = [r for r in exp if r[5] > 3]
    near = [r for r in exp if r[5] <= 3]

    def rate(sel):
        return f"{sum(bool(r[4]) for r in sel)}/{len(sel)}"

    print(
        f"\nTAKEOVER SUMMARY: {len(rows)} episodes, "
        f"no_rollout={sum(r[2] == 'no_rollout' for r in rows)}, "
        f"acted_success={sum(r[2] == 'acted_success' for r in rows)}, "
        f"errors={sum(r[2] == 'error' for r in rows)}, "
        f"expert plan_ok={sum(bool(r[3]) for r in exp)}/{len(exp)}, "
        f"expert success={rate(exp)}, hammer moved >3cm: {rate(far)}, within 3cm: {rate(near)}"
    )
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "t", "kind", "plan_ok", "success", "disp_cm"])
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