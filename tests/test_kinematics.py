from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from armcontrol.kinematics import (
    fk,
    fk_all,
    geometric_jacobian,
    singularity_report,
)
from armcontrol.math3d import SE3, so3_log
from armcontrol.model import SerialArm

ROOT = Path(__file__).resolve().parents[1]


def make_joint(name, origin, axis, *, lower=-2.0, upper=2.0):
    return {
        "name": name,
        "type": "revolute",
        "origin_xyz": list(origin),
        "origin_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "axis": list(axis),
        "limits": {"lower": lower, "upper": upper},
        "velocity_limit": 1.0,
        "torque_limit": 10.0,
        "link": {
            "name": name.replace("joint", "link"),
            "mass": 1.0,
            "com_xyz": [0.0, 0.0, 0.0],
            "inertia_diag": [0.01, 0.01, 0.01],
            "visual_radius": 0.03,
        },
    }


def make_arm(joints, ee_origin, home):
    return SerialArm.from_dict(
        {
            "name": "test_arm",
            "joints": joints,
            "end_effector": {
                "name": "tcp",
                "origin_xyz": list(ee_origin),
                "origin_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "home": list(home),
        }
    )


def rotation_about_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def load_arm(name):
    return SerialArm.from_json(ROOT / "configs" / "robots" / f"{name}.json")


def test_fk_single_joint_known_pose():
    arm = make_arm(
        [make_joint("joint1", [0.0, 0.0, 0.5], [0.0, 0.0, 1.0])],
        [0.2, 0.0, 0.0],
        [0.0],
    )

    pose = fk(arm, [np.pi / 2])

    assert isinstance(pose, SE3)
    assert_allclose(pose.translation, [0.0, 0.2, 0.5], atol=1e-14)
    assert_allclose(pose.rotation, rotation_about_z(np.pi / 2), atol=1e-14)
    assert_allclose(
        fk(arm, [0.0]).to_matrix(),
        np.array([[1, 0, 0, 0.2], [0, 1, 0, 0], [0, 0, 1, 0.5], [0, 0, 0, 1]]),
        atol=1e-14,
    )


def test_fk_all_returns_each_link_and_end_effector():
    arm = make_arm(
        [
            make_joint("joint1", [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]),
            make_joint("joint2", [0.0, 0.0, 0.5], [0.0, 1.0, 0.0]),
        ],
        [0.0, 0.0, 0.5],
        [0.0, 0.0],
    )

    link_poses, ee_pose = fk_all(arm, [0.0, 0.0])

    assert isinstance(link_poses, tuple)
    assert len(link_poses) == 2
    assert_allclose(link_poses[0].translation, [0.0, 0.0, 0.5], atol=1e-14)
    assert_allclose(link_poses[1].translation, [0.0, 0.0, 1.0], atol=1e-14)
    assert_allclose(ee_pose.translation, [0.0, 0.0, 1.5], atol=1e-14)
    assert_allclose(ee_pose.to_matrix(), fk(arm, [0.0, 0.0]).to_matrix(), atol=1e-14)


def test_geometric_jacobian_matches_analytic_two_joint_example():
    arm = make_arm(
        [
            make_joint("joint1", [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]),
            make_joint("joint2", [0.0, 0.0, 0.5], [0.0, 1.0, 0.0]),
        ],
        [0.0, 0.0, 0.5],
        [0.0, 0.0],
    )

    jacobian = geometric_jacobian(arm, [0.0, 0.0])

    expected = np.array(
        [
            [0.0, 0.5],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ]
    )
    assert_allclose(jacobian, expected, atol=1e-14)


def test_jacobian_point_argument_changes_linear_columns():
    arm = make_arm(
        [
            make_joint("joint1", [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]),
            make_joint("joint2", [0.0, 0.0, 0.5], [0.0, 1.0, 0.0]),
        ],
        [0.0, 0.0, 0.5],
        [0.0, 0.0],
    )

    jacobian = geometric_jacobian(arm, [0.0, 0.0], point=[0.0, 0.0, 1.0])

    assert_allclose(jacobian[3:, :], [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]], atol=1e-14)
    assert_allclose(jacobian[:3, :], np.zeros((3, 2)), atol=1e-14)


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_jacobian_matches_central_finite_differences(name):
    arm = load_arm(name)
    rng = np.random.default_rng(101)
    h = 1e-6
    margin = 0.15

    for _ in range(12):
        q = rng.uniform(arm.lower + margin, arm.upper - margin)
        analytic = geometric_jacobian(arm, q)
        numeric = np.zeros_like(analytic)
        for index in range(arm.n):
            perturbation = np.zeros(arm.n)
            perturbation[index] = h
            plus = fk(arm, q + perturbation)
            minus = fk(arm, q - perturbation)
            numeric[:3, index] = (plus.translation - minus.translation) / (2.0 * h)
            numeric[3:, index] = so3_log(plus.rotation @ minus.rotation.T) / (2.0 * h)

        assert_allclose(analytic, numeric, atol=2e-6, rtol=1e-7)


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_zero_configuration_is_singular(name):
    arm = load_arm(name)
    report = singularity_report(arm, np.zeros(arm.n), threshold=0.02)

    assert report.is_singular
    assert report.sigma_min < 1e-10
    assert report.manipulability == pytest.approx(0.0, abs=1e-12)
    assert report.singular_values.shape == (6,)
    assert np.all(np.diff(report.singular_values) <= 1e-12)
    assert not np.isfinite(report.condition_number)


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_home_configuration_is_well_conditioned(name):
    arm = load_arm(name)
    report = singularity_report(arm, arm.home, threshold=0.02)

    assert not report.is_singular
    assert report.sigma_min > 0.02
    assert np.isfinite(report.condition_number)
    assert_allclose(report.manipulability, np.prod(report.singular_values), rtol=1e-12)
    assert singularity_report(arm, arm.home, threshold=0.5).is_singular


def test_kinematics_rejects_bad_joint_vectors_and_points():
    arm = load_arm("arm6")

    for bad in ([0.0] * 5, [0.0] * 7, [np.nan] * 6):
        with pytest.raises(ValueError):
            fk(arm, bad)
        with pytest.raises(ValueError):
            fk_all(arm, bad)
        with pytest.raises(ValueError):
            geometric_jacobian(arm, bad)
        with pytest.raises(ValueError):
            singularity_report(arm, bad)
    with pytest.raises(ValueError):
        geometric_jacobian(arm, arm.home, point=[0.0, 0.0])
    with pytest.raises(ValueError):
        geometric_jacobian(arm, arm.home, point=[0.0, np.inf, 0.0])
