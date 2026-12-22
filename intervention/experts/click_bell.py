"""Stage-aware scripted expert for click_bell."""
import numpy as np
from envs.utils.action import ArmTag


def _tcp_pos(env, arm_tag: ArmTag) -> np.ndarray:
    if arm_tag == "left":
        pose = env.robot.get_left_tcp_pose()
    else:
        pose = env.robot.get_right_tcp_pose()
    return np.asarray(pose[:3], dtype=float)


def takeover(env) -> None:
    """Finish click_bell from current state."""
    bell_x = float(env.bell.get_pose().p[0])
    arm_tag = ArmTag("right" if bell_x > 0 else "left")
    opp_tag = arm_tag.opposite
    bell_top = np.asarray(
        env.bell.get_contact_point(0)[:3], dtype=float
    )

    # Clear opposite arm only if ACT moved it over bell.
    opp = _tcp_pos(env, opp_tag)
    opp_xy = float(np.linalg.norm(opp[:2] - bell_top[:2]))
    if opp_xy < 0.12 and opp[2] < bell_top[2] + 0.15:
        env.move(env.back_to_origin(opp_tag))

    tcp = _tcp_pos(env, arm_tag)
    xy_err = float(np.linalg.norm(tcp[:2] - bell_top[:2]))
    dz = float(tcp[2] - bell_top[2])
    already_above = (
        xy_err < 0.02 and 0.02 < dz < 0.08
        and env.check_arm_function()
    )

    if not already_above:
        if xy_err < 0.10 and dz < 0.04:
            env.move(env.move_by_displacement(
                arm_tag, z=0.08
            ))
        env.move(env.grasp_actor(
            env.bell,
            arm_tag=arm_tag,
            pre_grasp_dis=0.1,
            grasp_dis=0.1,
            contact_point_id=0,
        ))

    env.move(env.move_by_displacement(arm_tag, z=-0.045))
    env.check_success()
    env.move(env.move_by_displacement(arm_tag, z=0.045))
    env.check_success()
