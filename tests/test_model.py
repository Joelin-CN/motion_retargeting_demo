import copy
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from armcontrol.model import SerialArm

ROOT = Path(__file__).resolve().parents[1]


def minimal_data():
    return {
        "name": "tiny",
        "description": "minimal test arm",
        "joints": [
            {
                "name": "joint1",
                "type": "revolute",
                "origin_xyz": [0.0, 0.0, 0.5],
                "origin_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "axis": [0.0, 0.0, 1.0],
                "limits": {"lower": -1.5, "upper": 1.5},
                "velocity_limit": 1.0,
                "torque_limit": 10.0,
                "link": {
                    "name": "link1",
                    "mass": 1.0,
                    "com_xyz": [0.0, 0.0, 0.1],
                    "inertia_diag": [0.01, 0.01, 0.005],
                    "visual_radius": 0.03,
                },
            }
        ],
        "end_effector": {
            "name": "tcp",
            "origin_xyz": [0.0, 0.0, 0.2],
            "origin_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "home": [0.0],
    }


INVALID_MUTATIONS = [
    ("missing_name", lambda data: data.pop("name")),
    ("missing_joints", lambda data: data.pop("joints")),
    ("missing_home", lambda data: data.pop("home")),
    ("joints_not_list", lambda data: data.update(joints={})),
    ("unknown_top_level_key", lambda data: data.update(extra=1)),
    ("joint_not_mapping", lambda data: data.update(joints=["joint"])),
    ("unknown_joint_key", lambda data: data["joints"][0].update(extra=1)),
    ("prismatic_joint", lambda data: data["joints"][0].update(type="prismatic")),
    ("missing_joint_origin", lambda data: data["joints"][0].pop("origin_xyz")),
    ("missing_joint_rotation", lambda data: data["joints"][0].pop("origin_quat_wxyz")),
    ("axis_zero", lambda data: data["joints"][0].update(axis=[0.0, 0.0, 0.0])),
    ("axis_not_unit", lambda data: data["joints"][0].update(axis=[0.0, 0.0, 2.0])),
    ("axis_wrong_shape", lambda data: data["joints"][0].update(axis=[0.0, 0.0])),
    ("origin_nonfinite", lambda data: data["joints"][0].update(origin_xyz=[0.0, 0.0, np.nan])),
    ("zero_origin_quaternion", lambda data: data["joints"][0].update(origin_quat_wxyz=[0.0, 0.0, 0.0, 0.0])),
    ("limits_inverted", lambda data: data["joints"][0]["limits"].update(lower=1.0, upper=-1.0)),
    ("limits_nonfinite", lambda data: data["joints"][0]["limits"].update(upper=np.inf)),
    ("velocity_nonpositive", lambda data: data["joints"][0].update(velocity_limit=0.0)),
    ("torque_nonpositive", lambda data: data["joints"][0].update(torque_limit=-1.0)),
    ("empty_joint_name", lambda data: data["joints"][0].update(name="")),
    ("missing_link", lambda data: data["joints"][0].pop("link")),
    ("missing_mass", lambda data: data["joints"][0]["link"].pop("mass")),
    ("negative_mass", lambda data: data["joints"][0]["link"].update(mass=-1.0)),
    ("com_wrong_shape", lambda data: data["joints"][0]["link"].update(com_xyz=[0.0, 0.0])),
    ("inertia_negative", lambda data: data["joints"][0]["link"].update(inertia_diag=[-0.01, 0.01, 0.005])),
    ("inertia_triangle", lambda data: data["joints"][0]["link"].update(inertia_diag=[0.01, 0.01, 0.03])),
    ("visual_radius_nonpositive", lambda data: data["joints"][0]["link"].update(visual_radius=0.0)),
    ("empty_link_name", lambda data: data["joints"][0]["link"].update(name="")),
    ("missing_end_effector", lambda data: data.pop("end_effector")),
    ("end_effector_nonfinite", lambda data: data["end_effector"].update(origin_xyz=[0.0, np.nan, 0.0])),
    ("zero_ee_quaternion", lambda data: data["end_effector"].update(origin_quat_wxyz=[0.0, 0.0, 0.0, 0.0])),
    ("home_wrong_length", lambda data: data.update(home=[0.0, 0.0])),
    ("home_outside_limits", lambda data: data.update(home=[2.0])),
    ("home_nonfinite", lambda data: data.update(home=[np.nan])),
    ("unknown_validation_key", lambda data: data.update(validation={"extra": [0.0]})),
    ("tracking_goal_wrong_length", lambda data: data.update(validation={"tracking_goal_q": [0.0, 0.0]})),
    ("tracking_goal_outside_limits", lambda data: data.update(validation={"tracking_goal_q": [2.0]})),
]


@pytest.mark.parametrize("name,n", [("arm6", 6), ("arm7", 7)])
def test_loads_both_configured_arms(name, n):
    arm = SerialArm.from_json(ROOT / "configs" / "robots" / f"{name}.json")

    assert arm.name == name
    assert arm.n == n
    assert arm.home.shape == (n,)
    assert len(arm.joint_names) == n
    assert len(arm.link_names) == n
    assert np.all(arm.lower < arm.upper)
    assert np.all(arm.home >= arm.lower)
    assert np.all(arm.home <= arm.upper)
    assert np.all(arm.velocity_limits > 0.0)
    assert np.all(arm.torque_limits > 0.0)
    assert arm.end_effector.to_matrix().shape == (4, 4)


def test_loads_minimal_robot_from_dict_and_normalizes_quaternion():
    data = minimal_data()
    data["joints"][0]["origin_quat_wxyz"] = [2.0, 0.0, 0.0, 0.0]

    arm = SerialArm.from_dict(data)

    assert arm.name == "tiny"
    assert arm.description == "minimal test arm"
    assert arm.n == 1
    assert arm.joint_names == ("joint1",)
    assert arm.link_names == ("link1",)
    assert_allclose(arm.lower, [-1.5])
    assert_allclose(arm.upper, [1.5])
    assert_allclose(arm.velocity_limits, [1.0])
    assert_allclose(arm.torque_limits, [10.0])
    assert_allclose(arm.home, [0.0])
    assert arm.tracking_goal_q is None
    assert arm.end_effector_name == "tcp"
    assert_allclose(arm.joints[0].origin.translation, [0.0, 0.0, 0.5])
    assert_allclose(arm.joints[0].origin.rotation, np.eye(3), atol=1e-15)
    assert_allclose(arm.joints[0].axis, [0.0, 0.0, 1.0])
    assert_allclose(arm.joints[0].link.com, [0.0, 0.0, 0.1])
    assert arm.joints[0].link.visual_radius == pytest.approx(0.03)


def test_tracking_goal_is_optional_and_validated_when_present():
    data = minimal_data()
    data["validation"] = {"tracking_goal_q": [0.25]}

    arm = SerialArm.from_dict(data)

    assert_allclose(arm.tracking_goal_q, [0.25])
    assert arm.tracking_goal_q.flags.writeable is False


def test_end_effector_name_is_preserved():
    data = minimal_data()
    data["end_effector"]["name"] = "tool_frame"

    arm = SerialArm.from_dict(data)

    assert arm.end_effector_name == "tool_frame"


def test_public_arrays_are_read_only():
    data = minimal_data()
    data["validation"] = {"tracking_goal_q": [0.0]}
    arm = SerialArm.from_dict(data)

    for array in (
        arm.home,
        arm.tracking_goal_q,
        arm.lower,
        arm.upper,
        arm.joints[0].axis,
        arm.joints[0].link.com,
        arm.joints[0].link.inertia_diag,
    ):
        with pytest.raises(ValueError):
            array[0] = 1.0
    assert_allclose(arm.home, [0.0])


def test_duplicate_joint_names_are_rejected():
    data = minimal_data()
    second = copy.deepcopy(data["joints"][0])
    second["origin_xyz"] = [0.0, 0.0, 0.05]
    data["joints"].append(second)
    data["home"] = [0.0, 0.0]

    with pytest.raises(ValueError, match="unique"):
        SerialArm.from_dict(data)


def test_duplicate_link_names_are_rejected():
    data = minimal_data()
    second = copy.deepcopy(data["joints"][0])
    second["name"] = "joint2"
    second["origin_xyz"] = [0.0, 0.0, 0.05]
    data["joints"].append(second)
    data["home"] = [0.0, 0.0]

    with pytest.raises(ValueError, match="unique"):
        SerialArm.from_dict(data)


@pytest.mark.parametrize("case_id,mutate", INVALID_MUTATIONS, ids=[item[0] for item in INVALID_MUTATIONS])
def test_invalid_configuration_is_rejected(case_id, mutate):
    data = minimal_data()
    mutate(data)

    with pytest.raises(ValueError):
        SerialArm.from_dict(data)


def test_loads_from_json_file_and_reports_file_errors(tmp_path):
    path = tmp_path / "robot.json"
    path.write_text(json.dumps(minimal_data()), encoding="utf-8")

    arm = SerialArm.from_json(str(path))
    assert arm.name == "tiny"

    with pytest.raises(FileNotFoundError):
        SerialArm.from_json(tmp_path / "missing.json")

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        SerialArm.from_json(bad)


def test_top_level_value_must_be_an_object(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        SerialArm.from_json(path)
