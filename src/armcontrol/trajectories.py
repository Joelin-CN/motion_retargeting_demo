"""Joint-space and Cartesian-space trajectory planning."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .math3d import SE3, so3_exp, so3_log

__all__ = [
    "CartesianTrajectory",
    "JointTrajectory",
    "plan_cartesian_arc",
    "plan_cartesian_line",
    "plan_joint_trajectory",
]

_PROFILES = ("cubic", "quintic", "min_jerk")
_ENDS_POSITION_TOLERANCE = 1e-6


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.array(array, dtype=float, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class JointTrajectory:
    time: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray
    profile: str

    def __post_init__(self) -> None:
        for name in ("time", "positions", "velocities", "accelerations"):
            object.__setattr__(self, name, _readonly(getattr(self, name)))

    @property
    def duration(self) -> float:
        return float(self.time[-1])


@dataclass(frozen=True, slots=True)
class CartesianTrajectory:
    time: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray
    linear_velocities: np.ndarray
    angular_velocities: np.ndarray
    profile: str

    def __post_init__(self) -> None:
        for name in (
            "time",
            "positions",
            "rotations",
            "linear_velocities",
            "angular_velocities",
        ):
            object.__setattr__(self, name, _readonly(getattr(self, name)))

    @property
    def duration(self) -> float:
        return float(self.time[-1])


def _finite_number(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if positive and number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _as_vector(value, length: int, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a numeric vector of length {length}")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric vector of length {length}") from exc
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _state_vector(value, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a nonempty numeric vector")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a nonempty numeric vector") from exc
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional vector")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _check_profile(profile: str) -> str:
    if profile not in _PROFILES:
        raise ValueError(f"profile must be one of {_PROFILES}")
    return profile


def _sample_times(duration, dt) -> np.ndarray:
    duration = _finite_number(duration, "duration", positive=True)
    step = _finite_number(dt, "dt", positive=True)
    ratio = duration / step
    intervals = int(math.ceil(ratio - 1e-9 * max(1.0, ratio)))
    intervals = max(1, intervals)
    times = np.linspace(0.0, duration, intervals + 1)
    times[0] = 0.0
    times[-1] = duration
    return times


def _time_scaling(
    profile: str, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if profile == "cubic":
        s = 3.0 * u**2 - 2.0 * u**3
        ds_du = 6.0 * u - 6.0 * u**2
        dds_du2 = 6.0 - 12.0 * u
    else:
        # Rest-to-rest minimum-jerk is the same standard quintic profile.
        s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
        ds_du = 30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4
        dds_du2 = 60.0 * u - 180.0 * u**2 + 120.0 * u**3
    s[0], s[-1] = 0.0, 1.0
    ds_du[0], ds_du[-1] = 0.0, 0.0
    if profile != "cubic":
        dds_du2[0], dds_du2[-1] = 0.0, 0.0
    return s, ds_du, dds_du2


def _orientation_samples(
    start: SE3, end: SE3, s: np.ndarray, ds_dt: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    body_twist = so3_log(start.rotation.T @ end.rotation)
    world_axis = start.rotation @ body_twist
    rotations = np.empty((len(s), 3, 3))
    for index, progress in enumerate(s):
        rotations[index] = start.rotation @ so3_exp(progress * body_twist)
    angular_velocities = ds_dt[:, None] * world_axis[None, :]
    return rotations, angular_velocities


def plan_joint_trajectory(
    q_start,
    q_goal,
    duration,
    dt,
    *,
    profile: str = "min_jerk",
) -> JointTrajectory:
    """Interpolate between two joint vectors with a smooth rest-to-rest law."""

    _check_profile(profile)
    start = _state_vector(q_start, "q_start")
    goal = _state_vector(q_goal, "q_goal")
    if start.shape != goal.shape:
        raise ValueError("q_start and q_goal must have the same shape")
    times = _sample_times(duration, dt)
    total = float(times[-1])
    progress, ds_du, dds_du2 = _time_scaling(profile, times / total)
    delta = goal - start
    positions = start[None, :] + progress[:, None] * delta[None, :]
    velocities = (ds_du / total)[:, None] * delta[None, :]
    accelerations = (dds_du2 / total**2)[:, None] * delta[None, :]
    return JointTrajectory(
        time=times,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
        profile=profile,
    )


def _check_pose(value, name: str) -> SE3:
    if not isinstance(value, SE3):
        raise ValueError(f"{name} must be an SE3 pose")
    return value


def plan_cartesian_line(
    start: SE3,
    end: SE3,
    duration,
    dt,
    *,
    profile: str = "min_jerk",
) -> CartesianTrajectory:
    """Plan a straight-line end-effector translation with SLERP orientation."""

    _check_profile(profile)
    start = _check_pose(start, "start")
    end = _check_pose(end, "end")
    times = _sample_times(duration, dt)
    total = float(times[-1])
    progress, ds_du, _ = _time_scaling(profile, times / total)
    ds_dt = ds_du / total
    delta = end.translation - start.translation
    positions = start.translation[None, :] + progress[:, None] * delta[None, :]
    linear_velocities = ds_dt[:, None] * delta[None, :]
    rotations, angular_velocities = _orientation_samples(
        start, end, progress, ds_dt
    )
    return CartesianTrajectory(
        time=times,
        positions=positions,
        rotations=rotations,
        linear_velocities=linear_velocities,
        angular_velocities=angular_velocities,
        profile=profile,
    )


def plan_cartesian_arc(
    start: SE3,
    end: SE3,
    center,
    normal,
    sweep_angle,
    duration,
    dt,
    *,
    profile: str = "min_jerk",
) -> CartesianTrajectory:
    """Plan a circular arc whose plane is given by ``center`` and ``normal``.

    The radius is inferred from the distance between ``start.translation``
    and ``center``. A positive sweep follows the right-hand rule about the
    normalized normal. ``end`` must lie at the resulting arc endpoint.
    """

    _check_profile(profile)
    start = _check_pose(start, "start")
    end = _check_pose(end, "end")
    center_vector = _as_vector(center, 3, "center")
    normal_vector = _as_vector(normal, 3, "normal")
    normal_norm = float(np.linalg.norm(normal_vector))
    if normal_norm <= 1e-12:
        raise ValueError("normal must be nonzero")
    unit_normal = normal_vector / normal_norm
    sweep = _finite_number(sweep_angle, "sweep_angle")

    radial = start.translation - center_vector
    radius = float(np.linalg.norm(radial))
    if radius <= 1e-12:
        raise ValueError("start must not coincide with the arc center")
    if abs(float(np.dot(radial, unit_normal))) > 1e-8 * radius + 1e-10:
        raise ValueError("start radial vector must be perpendicular to the arc normal")
    first_direction = radial / radius
    second_direction = np.cross(unit_normal, first_direction)
    expected_end = center_vector + radius * (
        math.cos(sweep) * first_direction + math.sin(sweep) * second_direction
    )
    if float(np.linalg.norm(expected_end - end.translation)) > _ENDS_POSITION_TOLERANCE:
        raise ValueError("end position does not match the requested arc sweep")

    times = _sample_times(duration, dt)
    total = float(times[-1])
    progress, ds_du, _ = _time_scaling(profile, times / total)
    ds_dt = ds_du / total
    angle = progress * sweep
    cosine = np.cos(angle)
    sine = np.sin(angle)
    positions = center_vector[None, :] + radius * (
        cosine[:, None] * first_direction[None, :]
        + sine[:, None] * second_direction[None, :]
    )
    tangent = radius * sweep * (
        -sine[:, None] * first_direction[None, :]
        + cosine[:, None] * second_direction[None, :]
    )
    linear_velocities = ds_dt[:, None] * tangent
    rotations, angular_velocities = _orientation_samples(
        start, end, progress, ds_dt
    )
    return CartesianTrajectory(
        time=times,
        positions=positions,
        rotations=rotations,
        linear_velocities=linear_velocities,
        angular_velocities=angular_velocities,
        profile=profile,
    )
