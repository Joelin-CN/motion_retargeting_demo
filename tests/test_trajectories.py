import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from armcontrol.math3d import SE3
from armcontrol.trajectories import (
    CartesianTrajectory,
    JointTrajectory,
    plan_cartesian_arc,
    plan_cartesian_line,
    plan_joint_trajectory,
)


def rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize("profile", ["cubic", "quintic", "min_jerk"])
def test_joint_trajectory_shapes_boundaries_and_timing(profile):
    q_start = np.array([0.1, -0.5, 1.0])
    q_goal = np.array([0.8, 0.2, -0.3])
    duration = 1.0
    dt = 0.3

    trajectory = plan_joint_trajectory(q_start, q_goal, duration, dt, profile=profile)

    assert isinstance(trajectory, JointTrajectory)
    assert trajectory.profile == profile
    assert trajectory.time[0] == 0.0
    assert trajectory.time[-1] == duration
    assert np.max(np.diff(trajectory.time)) <= dt + 1e-12
    assert trajectory.positions.shape == (len(trajectory.time), 3)
    assert trajectory.velocities.shape == trajectory.positions.shape
    assert trajectory.accelerations.shape == trajectory.positions.shape
    assert_allclose(trajectory.positions[0], q_start, atol=1e-15)
    assert_allclose(trajectory.positions[-1], q_goal, atol=1e-14)
    assert_allclose(trajectory.velocities[0], np.zeros(3), atol=1e-14)
    assert_allclose(trajectory.velocities[-1], np.zeros(3), atol=1e-14)
    middle = np.argmin(np.abs(trajectory.time - duration / 2.0))
    assert_allclose(trajectory.positions[middle], (q_start + q_goal) / 2.0, atol=1e-12)
    for array in (
        trajectory.time,
        trajectory.positions,
        trajectory.velocities,
        trajectory.accelerations,
    ):
        assert array.flags.writeable is False


def test_joint_trajectory_endpoint_accelerations_distinguish_profiles():
    q_start = np.array([0.0, 0.0])
    q_goal = np.array([1.0, -2.0])
    duration = 2.0
    delta = q_goal - q_start

    cubic = plan_joint_trajectory(q_start, q_goal, duration, 0.01, profile="cubic")
    assert_allclose(cubic.accelerations[0], 6.0 * delta / duration**2, atol=1e-12)
    assert_allclose(cubic.accelerations[-1], -6.0 * delta / duration**2, atol=1e-12)

    for profile in ("quintic", "min_jerk"):
        trajectory = plan_joint_trajectory(q_start, q_goal, duration, 0.01, profile=profile)
        assert_allclose(trajectory.accelerations[0], np.zeros(2), atol=1e-13)
        assert_allclose(trajectory.accelerations[-1], np.zeros(2), atol=1e-13)


@pytest.mark.parametrize("profile", ["cubic", "quintic", "min_jerk"])
def test_joint_velocity_and_acceleration_match_finite_differences(profile):
    q_start = np.array([0.2, -0.4, 0.7])
    q_goal = np.array([-0.3, 0.5, 0.1])
    trajectory = plan_joint_trajectory(
        q_start, q_goal, 2.0, 0.001, profile=profile
    )
    time = trajectory.time[1:-1]
    step = 0.001
    velocity = (trajectory.positions[2:] - trajectory.positions[:-2]) / (2.0 * step)
    acceleration = (
        trajectory.velocities[2:] - trajectory.velocities[:-2]
    ) / (2.0 * step)

    assert_allclose(trajectory.velocities[1:-1], velocity, atol=2e-3)
    assert_allclose(trajectory.accelerations[1:-1], acceleration, atol=2e-2)
    assert len(time) == len(velocity)


def test_joint_trajectory_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        plan_joint_trajectory([0.0, 0.0], [1.0], 1.0, 0.01)
    with pytest.raises(ValueError):
        plan_joint_trajectory([0.0, np.nan], [1.0, 2.0], 1.0, 0.01)
    with pytest.raises(ValueError):
        plan_joint_trajectory([0.0], [1.0], 0.0, 0.01)
    with pytest.raises(ValueError):
        plan_joint_trajectory([0.0], [1.0], 1.0, 0.0)
    with pytest.raises(ValueError):
        plan_joint_trajectory([0.0], [1.0], 1.0, 0.01, profile="unknown")
    with pytest.raises(ValueError):
        plan_joint_trajectory(np.zeros((0,)), np.zeros((0,)), 1.0, 0.01)


def test_cartesian_line_positions_orientations_and_velocities():
    start = SE3(np.eye(3), [0.0, 0.0, 0.5])
    end = SE3(rotation_z(math.pi / 2.0), [0.2, 0.1, 0.7])
    duration = 2.0

    trajectory = plan_cartesian_line(start, end, duration, 0.001)

    assert isinstance(trajectory, CartesianTrajectory)
    assert trajectory.profile == "min_jerk"
    assert_allclose(trajectory.positions[0], start.translation, atol=1e-15)
    assert_allclose(trajectory.positions[-1], end.translation, atol=1e-14)
    assert_allclose(trajectory.rotations[0], start.rotation, atol=1e-15)
    assert_allclose(trajectory.rotations[-1], end.rotation, atol=1e-12)
    assert_allclose(trajectory.linear_velocities[0], np.zeros(3), atol=1e-14)
    assert_allclose(trajectory.linear_velocities[-1], np.zeros(3), atol=1e-14)
    assert_allclose(trajectory.angular_velocities[0], np.zeros(3), atol=1e-14)
    assert_allclose(trajectory.angular_velocities[-1], np.zeros(3), atol=1e-14)

    middle = int(np.argmin(np.abs(trajectory.time - duration / 2.0)))
    rate = 1.875 / duration
    assert_allclose(
        trajectory.positions[middle],
        0.5 * (start.translation + end.translation),
        atol=1e-14,
    )
    assert_allclose(trajectory.rotations[middle], rotation_z(math.pi / 4.0), atol=1e-12)
    assert_allclose(
        trajectory.linear_velocities[middle],
        rate * (end.translation - start.translation),
        atol=1e-12,
    )
    assert_allclose(
        trajectory.angular_velocities[middle],
        [0.0, 0.0, rate * math.pi / 2.0],
        atol=1e-12,
    )
    for array in (
        trajectory.time,
        trajectory.positions,
        trajectory.rotations,
        trajectory.linear_velocities,
        trajectory.angular_velocities,
    ):
        assert array.flags.writeable is False


def test_cartesian_line_rejects_bad_inputs():
    pose = SE3.identity()

    with pytest.raises(ValueError):
        plan_cartesian_line(pose.to_matrix(), pose, 1.0, 0.01)
    with pytest.raises(ValueError):
        plan_cartesian_line(pose, pose.translation, 1.0, 0.01)
    with pytest.raises(ValueError):
        plan_cartesian_line(pose, pose, 0.0, 0.01)
    with pytest.raises(ValueError):
        plan_cartesian_line(pose, pose, 1.0, -0.01)
    with pytest.raises(ValueError):
        plan_cartesian_line(pose, pose, 1.0, 0.01, profile="bad")


def test_cartesian_arc_geometry_orientations_and_velocities():
    center = np.array([0.0, 0.0, 0.5])
    start = SE3(np.eye(3), center + [0.3, 0.0, 0.0])
    end = SE3(
        rotation_z(math.pi / 2.0),
        center + [0.0, 0.3, 0.0],
    )
    duration = 2.0

    trajectory = plan_cartesian_arc(
        start, end, center, [0.0, 0.0, 1.0], math.pi / 2.0, duration, 0.001
    )

    assert_allclose(trajectory.positions[0], start.translation, atol=1e-14)
    assert_allclose(trajectory.positions[-1], end.translation, atol=1e-12)
    assert_allclose(trajectory.rotations[0], start.rotation, atol=1e-15)
    assert_allclose(trajectory.rotations[-1], end.rotation, atol=1e-12)
    radii = np.linalg.norm(trajectory.positions - center, axis=1)
    assert_allclose(radii, 0.3, atol=1e-12)
    assert_allclose(trajectory.linear_velocities[[0, -1]], 0.0, atol=1e-14)
    assert_allclose(trajectory.angular_velocities[[0, -1]], 0.0, atol=1e-14)

    middle = int(np.argmin(np.abs(trajectory.time - duration / 2.0)))
    angle = math.pi / 4.0
    assert_allclose(
        trajectory.positions[middle],
        center + 0.3 * np.array([math.cos(angle), math.sin(angle), 0.0]),
        atol=1e-12,
    )
    assert_allclose(trajectory.rotations[middle], rotation_z(angle), atol=1e-12)
    rate = 1.875 / duration
    tangent = 0.3 * (math.pi / 2.0) * rate * np.array(
        [-math.sin(angle), math.cos(angle), 0.0]
    )
    assert_allclose(trajectory.linear_velocities[middle], tangent, atol=1e-12)
    assert_allclose(
        trajectory.angular_velocities[middle],
        [0.0, 0.0, rate * math.pi / 2.0],
        atol=1e-12,
    )


def test_cartesian_arc_accepts_full_circle_and_unnormalized_normal():
    center = np.array([0.1, 0.2, 0.5])
    start = SE3(rotation_z(0.2), center + [0.25, 0.0, 0.0])
    end = SE3(rotation_z(0.2), start.translation)

    trajectory = plan_cartesian_arc(
        start, end, center, [0.0, 0.0, 2.0], 2.0 * math.pi, 1.0, 0.01
    )

    assert_allclose(trajectory.positions[0], start.translation, atol=1e-14)
    assert_allclose(trajectory.positions[-1], start.translation, atol=1e-12)
    assert_allclose(
        np.linalg.norm(trajectory.positions - center, axis=1), 0.25, atol=1e-12
    )
    assert_allclose(
        trajectory.rotations,
        np.broadcast_to(start.rotation, trajectory.rotations.shape),
        atol=1e-14,
    )
    assert_allclose(trajectory.angular_velocities, 0.0, atol=1e-14)


def test_cartesian_arc_rejects_degenerate_or_inconsistent_geometry():
    center = np.array([0.0, 0.0, 0.5])
    start = SE3(np.eye(3), center + [0.3, 0.0, 0.0])
    end = SE3(rotation_z(math.pi / 2.0), center + [0.0, 0.3, 0.0])
    duration = 1.0

    with pytest.raises(ValueError):
        plan_cartesian_arc(
            start, end, center, [0.0, 0.0, 0.0], math.pi / 2.0, duration, 0.01
        )
    with pytest.raises(ValueError):
        plan_cartesian_arc(
            start, end, center, [0.0, 0.0, 1.0, 2.0], math.pi / 2.0, duration, 0.01
        )
    with pytest.raises(ValueError):
        plan_cartesian_arc(
            SE3(np.eye(3), center),
            SE3(np.eye(3), center + [0.1, 0.0, 0.0]),
            center,
            [0.0, 0.0, 1.0],
            math.pi / 2.0,
            duration,
            0.01,
        )
    with pytest.raises(ValueError):
        plan_cartesian_arc(
            SE3(np.eye(3), center + [0.3, 0.0, 0.1]),
            end,
            center,
            [0.0, 0.0, 1.0],
            math.pi / 2.0,
            duration,
            0.01,
        )
    with pytest.raises(ValueError):
        plan_cartesian_arc(
            SE3(np.eye(3), center + [0.3, 0.0, 0.1]),
            SE3(np.eye(3), center + [0.3, 0.0, 0.1]),
            center,
            [0.0, 0.0, 1.0],
            math.pi / 2.0,
            duration,
            0.01,
        )
    with pytest.raises(ValueError):
        plan_cartesian_arc(
            start,
            SE3(rotation_z(math.pi / 2.0), center + [0.0, 0.31, 0.0]),
            center,
            [0.0, 0.0, 1.0],
            math.pi / 2.0,
            duration,
            0.01,
        )
    with pytest.raises(ValueError):
        plan_cartesian_arc(
            start, end, center, [0.0, 0.0, 1.0], math.nan, duration, 0.01
        )
    with pytest.raises(ValueError):
        plan_cartesian_arc(
            start, end, center, [0.0, 0.0, 1.0], math.pi / 2.0, 0.0, 0.01
        )
