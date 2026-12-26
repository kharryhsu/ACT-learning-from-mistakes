#!/usr/bin/env python3
"""Check place_burger_fries' expert after a takeover beside a closed gripper, with a fake env. No
simulator, torch or GPU: runs on the Mac (needs numpy).

    python3 intervention/tests/test_place_burger_fries_expert.py
"""
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

action = types.ModuleType("envs.utils.action")
action.ArmTag = str  # the real module imports sapien
sys.modules.update({"envs": types.ModuleType("envs"), "envs.utils": types.ModuleType("envs.utils"),
                    "envs.utils.action": action})
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experts.place_burger_fries import takeover  # noqa: E402

TABLE_Z = 0.76
TRAY = {0: [-0.05, -0.12, 0.76], 1: [0.05, -0.12, 0.76]}


class Item:
    def __init__(self, name, xyz):
        self.name, self.p = name, np.array(xyz, float)

    def get_name(self):
        return self.name

    def get_pose(self):
        return SimpleNamespace(p=self.p)

    def get_functional_point(self, _id, _kind=None):
        return SimpleNamespace(p=self.p)


class Tray:
    def get_functional_point(self, i, _kind=None):
        return SimpleNamespace(p=np.array(TRAY[i]))


class FakeEnv:
    """Both grippers are closed at their objects; `gripped` says which objects really move along, and
    `pressed` which fingers press on an object they do not grip."""

    def __init__(self, gripped, plan_fails_at=None, pressed=()):
        self.hamburg = Item("burger", [-0.28, -0.1, TABLE_Z])
        self.frenchfries = Item("fries", [0.25, -0.1, TABLE_Z])
        self.tray, self.plan_success, self.plan_fails_at = Tray(), True, plan_fails_at
        self.tcp = {"left": self.hamburg.p + [0, 0, 0.05], "right": self.frenchfries.p + [0, 0, 0.05]}
        self.open = {"left": False, "right": False}
        self.holds = {"left": self.hamburg if "burger" in gripped else None,
                      "right": self.frenchfries if "fries" in gripped else None}
        self.pressed = pressed
        self.robot = SimpleNamespace(
            get_left_tcp_pose=lambda: self.tcp["left"], get_right_tcp_pose=lambda: self.tcp["right"],
            left_gripper=self.joints("left"), right_gripper=self.joints("right"))
        self.scene = SimpleNamespace(get_contacts=self.contacts)
        self.calls = []

    @staticmethod
    def joints(arm):
        return [(SimpleNamespace(child_link=SimpleNamespace(get_name=lambda n=f"{arm}{i}": n)), 1.0, 0.0)
                for i in (7, 8)]

    def contacts(self):
        """Fingers near an object are listed too, without an impulse, as SAPIEN does."""
        def contact(finger, item, impulse):
            return SimpleNamespace(
                bodies=[SimpleNamespace(entity=SimpleNamespace(name=n)) for n in (finger, item.name)],
                points=[SimpleNamespace(impulse=np.array([0.0, impulse, 0.0]))])
        return [contact(f"{arm}{i}", item, 0.1 if self.holds[arm] is item or f"{arm}{i}" in self.pressed
                        else 0.0)
                for arm, item in (("left", self.hamburg), ("right", self.frenchfries)) for i in (7, 8)]

    def is_left_gripper_open(self):
        return self.open["left"]

    def is_right_gripper_open(self):
        return self.open["right"]

    def check_success(self):
        return all(np.linalg.norm(item.p[:2] - TRAY[i][:2]) < 0.08
                   for i, item in ((0, self.hamburg), (1, self.frenchfries))) and all(self.open.values())

    # Each planner call returns (arm, [(what, argument), ...]); move() plays them.
    def move_by_displacement(self, arm_tag, z):
        return arm_tag, [("lift", z)]

    def open_gripper(self, arm_tag):
        return arm_tag, [("open", None)]

    def grasp_actor(self, actor, arm_tag, pre_grasp_dis):
        return arm_tag, [("grasp", actor)]

    def place_actor(self, actor, arm_tag, target_pose, **_):
        return arm_tag, [("place", target_pose.p)]

    def back_to_origin(self, arm_tag):
        return arm_tag, [("home", None)]

    def move(self, *actions):
        for arm, steps in filter(None, actions):
            for what, arg in steps:
                self.calls.append((arm, what))
                if self.plan_fails_at == (arm, what):
                    self.plan_success = False
                    return False
                self.play(arm, what, arg)
        return True

    def play(self, arm, what, arg):
        if what == "lift":
            self.shift(arm, self.tcp[arm] + [0, 0, arg])
        elif what == "open":
            self.open[arm], self.holds[arm] = True, None
        elif what == "grasp":
            self.tcp[arm] = arg.p + [0, 0, 0.05]
            self.open[arm], self.holds[arm] = False, arg
        elif what == "place":
            self.shift(arm, np.array(arg) + [0, 0, 0.05])
            self.open[arm], self.holds[arm] = True, None
        elif what == "home":
            self.shift(arm, np.array([0.0, -0.5, 1.0]))

    def shift(self, arm, to):
        if self.holds[arm] is not None:
            self.holds[arm].p = self.holds[arm].p + (to - self.tcp[arm])
        self.tcp[arm] = to


def left_moves(env) -> list[str]:
    return [what for arm, what in env.calls if arm == "left"]


def test_regrasps_a_missed_object_without_lifting_first() -> None:
    env = FakeEnv(gripped=["fries"])
    takeover(env)
    assert env.check_success(), env.calls
    assert left_moves(env)[:3] == ["open", "grasp", "lift"], env.calls


def test_one_finger_pressing_is_no_grasp() -> None:
    env = FakeEnv(gripped=["fries"], pressed=["left7"])
    takeover(env)
    assert left_moves(env)[:3] == ["open", "grasp", "lift"], env.calls


def test_regrasps_when_both_fingers_press_but_the_object_stays_down() -> None:
    env = FakeEnv(gripped=["fries"], pressed=["left7", "left8"])
    takeover(env)
    assert env.check_success(), env.calls
    assert left_moves(env)[:4] == ["lift", "open", "grasp", "lift"], env.calls


def test_regrasps_the_second_object_too() -> None:
    env = FakeEnv(gripped=["burger"])
    takeover(env)
    assert env.check_success(), env.calls
    assert ("right", "grasp") in env.calls


def test_a_held_object_is_carried_on_as_before() -> None:
    env = FakeEnv(gripped=["burger", "fries"])
    takeover(env)
    assert env.check_success(), env.calls
    assert env.calls == [("left", "lift"), ("left", "place"), ("left", "lift"),
                         ("right", "lift"), ("right", "place"), ("left", "home")], env.calls


def test_a_failed_plan_is_left_for_the_hook() -> None:
    env = FakeEnv(gripped=["burger", "fries"], plan_fails_at=("left", "lift"))
    takeover(env)
    assert not env.plan_success and env.calls == [("left", "lift")], env.calls


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
