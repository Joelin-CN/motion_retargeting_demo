from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from armcontrol.dynamics import gravity_compensation
from armcontrol.model import SerialArm
from armcontrol.mujoco_backend import MujocoArm

ROOT = Path(__file__).resolve().parents[1]


def load_arm(name):
    return SerialArm.from_json(ROOT / "configs" / "robots" / f"{name}.json")


def one_joint_arm(com):
    return SerialArm.from_dict(
        {
            "name": "pendulum",
            "joints": [
                {
                    "name": "joint1",
                    "type": "revolute",
                    "origin_xyz": [0.0, 0.0, 0.0],
                    "origin_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "axis": [0.0, 1.0, 0.0],
                    "limits": {"lower": -3.0, "upper": 3.0},
                    "velocity_limit": 1.0,
                    "torque_limit": 50.0,
                    "link": {
                        "name": "link1",
                        "mass": 1.0,
                        "com_xyz": list(com),
                        "inertia_diag": [0.01, 0.01, 0.01],
                        "visual_radius": 0.02,
                    },
                }
            ],
            "end_effector": {
                "name": "tcp",
                "origin_xyz": [1.0, 0.0, 0.0],
                "origin_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "home": [0.0],
        }
    )


def test_single_joint_horizontal_link_requires_negative_gravity_hold_torque():
    arm = one_joint_arm([1.0, 0.0, 0.0])

    torque = gravity_compensation(arm, [0.0])

    assert torque.shape == (1,)
    assert_allclose(torque, [-9.81], atol=1e-12)


def test_single_joint_vertical_link_needs_no_gravity_torque():
    arm = one_joint_arm([0.0, 0.0, 1.0])

    assert_allclose(gravity_compensation(arm, [0.0]), [0.0], atol=1e-12)


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_gravity_compensation_holds_home_pose_in_mujoco(name):
    arm = load_arm(name)
    plant = MujocoArm(arm)
    torque = gravity_compensation(arm, arm.home)

    assert np.all(np.abs(torque) <= arm.torque_limits)
    plant.reset(arm.home)
    plant.set_torque(torque)
    for _ in range(50):
        plant.step()

    assert_allclose(plant.q, arm.home, atol=1e-9)
    assert_allclose(plant.qd, np.zeros(arm.n), atol=1e-8)


def test_gravity_compensation_rejects_bad_joint_vectors():
    arm = load_arm("arm6")

    with pytest.raises(ValueError):
        gravity_compensation(arm, np.zeros(arm.n - 1))
    with pytest.raises(ValueError):
        gravity_compensation(arm, np.full(arm.n, np.nan))
