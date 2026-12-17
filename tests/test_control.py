import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from armcontrol.control import (
    CartesianImpedanceController,
    CartesianReference,
    ImpedanceConfig,
    load_impedance_configs,
)
from armcontrol.dynamics import gravity_compensation
from armcontrol.kinematics import fk, geometric_jacobian
from armcontrol.math3d import SE3, so3_log
from armcontrol.model import SerialArm

ROOT = Path(__file__).resolve().parents[1]


def load_arm(name):
    return SerialArm.from_json(ROOT / "configs" / "robots" / f"{name}.json")


def load_configs():
    return load_impedance_configs(ROOT / "configs" / "control" / "impedance.json")


def reference(pose, linear_velocity=None, angular_velocity=None):
    return CartesianReference(
        pose=pose,
        linear_velocity=np.zeros(3) if linear_velocity is None else linear_velocity,
        angular_velocity=np.zeros(3) if angular_velocity is None else angular_velocity,
    )


def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_impedance_configs_load_for_both_arms():
    configs = load_configs()

    assert set(configs) >= {"arm6", "arm7"}
    for name in ("arm6", "arm7"):
        config = configs[name]
        assert isinstance(config, ImpedanceConfig)
        assert config.translational_stiffness.shape == (3,)
        assert config.translational_damping.shape == (3,)
        assert config.rotational_stiffness.shape == (3,)
        assert config.rotational_damping.shape == (3,)
        assert np.all(config.translational_stiffness >= 0.0)
        assert np.all(config.translational_damping >= 0.0)
        assert config.nullspace_stiffness >= 0.0
        assert config.nullspace_damping >= 0.0


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_zero_reference_error_produces_only_gravity_compensation(name):
    arm = load_arm(name)
    controller = CartesianImpedanceController(arm, load_configs()[name])
    q = arm.home
    pose = fk(arm, q)

    result = controller.compute(q, np.zeros(arm.n), reference(pose))

    assert_allclose(result.torque, gravity_compensation(arm, q), atol=1e-12)
    assert_allclose(result.wrench, np.zeros(6), atol=1e-13)
    assert result.position_error == pytest.approx(0.0, abs=1e-13)
    assert result.orientation_error == pytest.approx(0.0, abs=1e-13)
    assert result.saturated is False
    assert_allclose(result.ee_pose.to_matrix(), pose.to_matrix(), atol=1e-14)
    assert result.torque.flags.writeable is False


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_translational_stiffness_produces_expected_force(name):
    arm = load_arm(name)
    config = load_configs()[name]
    controller = CartesianImpedanceController(arm, config)
    pose = fk(arm, arm.home)
    offset = np.array([0.01, -0.02, 0.005])
    target = SE3(pose.rotation, pose.translation + offset)

    result = controller.compute(arm.home, np.zeros(arm.n), reference(target))

    assert_allclose(
        result.wrench[:3], config.translational_stiffness * offset, atol=1e-12
    )
    assert_allclose(result.wrench[3:], np.zeros(3), atol=1e-13)
    assert result.position_error == pytest.approx(np.linalg.norm(offset), abs=1e-13)
    assert result.orientation_error == pytest.approx(0.0, abs=1e-13)


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_orientation_stiffness_uses_world_frame_rotation_error(name):
    arm = load_arm(name)
    config = load_configs()[name]
    controller = CartesianImpedanceController(arm, config)
    pose = fk(arm, arm.home)
    angle = 0.2
    target = SE3(rotation_z(angle) @ pose.rotation, pose.translation)

    result = controller.compute(arm.home, np.zeros(arm.n), reference(target))

    assert_allclose(result.wrench[:3], np.zeros(3), atol=1e-13)
    assert_allclose(
        result.wrench[3:],
        config.rotational_stiffness * np.array([0.0, 0.0, angle]),
        atol=1e-12,
    )
    assert result.position_error == pytest.approx(0.0, abs=1e-13)
    assert result.orientation_error == pytest.approx(angle, abs=1e-13)


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_joint_velocity_produces_expected_damping_wrench(name):
    arm = load_arm(name)
    config = load_configs()[name]
    controller = CartesianImpedanceController(arm, config)
    q = arm.home
    qd = np.linspace(0.01, 0.06, arm.n)
    pose = fk(arm, q)
    jacobian = geometric_jacobian(arm, q)
    twist = jacobian @ qd

    result = controller.compute(q, qd, reference(pose))

    expected = np.concatenate(
        [
            -config.translational_damping * twist[:3],
            -config.rotational_damping * twist[3:],
        ]
    )
    assert_allclose(result.wrench, expected, atol=1e-12)


def test_seven_axis_nullspace_torque_does_not_change_task_force():
    arm = load_arm("arm7")
    config = load_configs()["arm7"]
    controller = CartesianImpedanceController(arm, config)
    without_nullspace = CartesianImpedanceController(
        arm, replace(config, nullspace_stiffness=0.0, nullspace_damping=0.0)
    )
    q = np.clip(
        arm.home + np.array([0.1, 0.05, -0.05, 0.07, 0.03, -0.04, 0.06]),
        arm.lower,
        arm.upper,
    )
    reference_pose = fk(arm, q)

    with_result = controller.compute(q, np.zeros(arm.n), reference(reference_pose))
    without_result = without_nullspace.compute(
        q, np.zeros(arm.n), reference(reference_pose)
    )
    jacobian = geometric_jacobian(arm, q)
    difference = with_result.torque - without_result.torque

    assert with_result.saturated is False
    assert without_result.saturated is False
    assert np.linalg.norm(difference) > 1e-6
    assert_allclose(jacobian @ difference, np.zeros(6), atol=1e-10)
    assert_allclose(with_result.wrench, without_result.wrench, atol=1e-14)


def test_torque_limits_are_enforced_and_saturation_is_reported():
    arm = load_arm("arm6")
    controller = CartesianImpedanceController(arm, load_configs()["arm6"])
    pose = fk(arm, arm.home)
    far_target = SE3(pose.rotation, pose.translation + np.array([10.0, 0.0, 0.0]))

    result = controller.compute(arm.home, np.zeros(arm.n), reference(far_target))

    assert result.saturated is True
    assert np.all(np.abs(result.torque) <= arm.torque_limits + 1e-12)
    assert np.any(np.isclose(np.abs(result.torque), arm.torque_limits, atol=1e-12))


def test_controller_and_reference_validate_inputs():
    arm = load_arm("arm6")
    controller = CartesianImpedanceController(arm, load_configs()["arm6"])
    pose = fk(arm, arm.home)
    good_reference = reference(pose)

    with pytest.raises(ValueError):
        controller.compute(np.zeros(arm.n - 1), np.zeros(arm.n), good_reference)
    with pytest.raises(ValueError):
        controller.compute(arm.home, np.zeros(arm.n - 1), good_reference)
    with pytest.raises(ValueError):
        controller.compute(np.full(arm.n, np.nan), np.zeros(arm.n), good_reference)
    with pytest.raises(ValueError):
        controller.compute(arm.home, np.zeros(arm.n), pose)
    with pytest.raises(ValueError):
        CartesianReference(pose, [0.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        CartesianReference(pose, [0.0, 0.0, np.nan], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        CartesianReference(pose.to_matrix(), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        CartesianImpedanceController(arm, {"bad": "config"})


CONFIG_MUTATIONS = [
    ("negative_translational_stiffness", lambda data: data.update(translational_stiffness=[-1.0, 1.0, 1.0])),
    ("negative_translational_damping", lambda data: data.update(translational_damping=[1.0, -1.0, 1.0])),
    ("negative_rotational_stiffness", lambda data: data.update(rotational_stiffness=[1.0, 1.0, -1.0])),
    ("negative_rotational_damping", lambda data: data.update(rotational_damping=[1.0, 1.0, -1.0])),
    ("wrong_stiffness_length", lambda data: data.update(translational_stiffness=[1.0, 1.0])),
    ("wrong_damping_length", lambda data: data.update(rotational_damping=[1.0, 1.0])),
    ("missing_rotational_stiffness", lambda data: data.pop("rotational_stiffness")),
    ("unknown_field", lambda data: data.update(extra=1.0)),
    ("nonfinite_gain", lambda data: data.update(nullspace_stiffness=np.nan)),
    ("negative_nullspace_stiffness", lambda data: data.update(nullspace_stiffness=-1.0)),
    ("negative_nullspace_damping", lambda data: data.update(nullspace_damping=-1.0)),
]


@pytest.mark.parametrize(
    "case_id,mutate",
    CONFIG_MUTATIONS,
    ids=[item[0] for item in CONFIG_MUTATIONS],
)
def test_impedance_config_rejects_invalid_values(case_id, mutate):
    data = copy.deepcopy(json.loads(
        (ROOT / "configs" / "control" / "impedance.json").read_text(encoding="utf-8")
    )["arm6"])
    mutate(data)

    with pytest.raises(ValueError):
        ImpedanceConfig.from_dict(data)


def test_load_impedance_configs_rejects_bad_files(tmp_path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        load_impedance_configs(bad_json)

    not_mapping = tmp_path / "list.json"
    not_mapping.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_impedance_configs(not_mapping)

    with pytest.raises(FileNotFoundError):
        load_impedance_configs(tmp_path / "missing.json")
