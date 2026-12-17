"""Forward kinematics, geometric Jacobians and singularity indicators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .math3d import SE3
from .model import SerialArm

__all__ = [
    "SingularityReport",
    "fk",
    "fk_all",
    "geometric_jacobian",
    "singularity_report",
]


@dataclass(frozen=True, slots=True)
class SingularityReport:
    """Singular values and derived conditioning measures of a Jacobian."""

    singular_values: np.ndarray
    manipulability: float
    sigma_min: float
    condition_number: float
    is_singular: bool

    def __post_init__(self) -> None:
        values = np.array(self.singular_values, dtype=float, copy=True)
        values.setflags(write=False)
        object.__setattr__(self, "singular_values", values)


def _validate_joint_vector(arm: SerialArm, q: Any) -> np.ndarray:
    try:
        values = np.asarray(q, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"joint vector must contain {arm.n} finite numbers") from exc
    if values.shape != (arm.n,):
        raise ValueError(f"joint vector must have shape ({arm.n},), got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("joint vector must contain only finite values")
    return values


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = (float(component) for component in axis)
    generator = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return (
        np.eye(3)
        + math.sin(angle) * generator
        + (1.0 - math.cos(angle)) * (generator @ generator)
    )


def _forward_raw(
    arm: SerialArm, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    transform = np.eye(4)
    link_transforms = np.empty((arm.n, 4, 4))
    joint_origins = np.empty((3, arm.n))
    joint_axes = np.empty((3, arm.n))

    for index, (joint, angle) in enumerate(zip(arm.joints, q)):
        fixed = np.eye(4)
        fixed[:3, :3] = joint.origin.rotation
        fixed[:3, 3] = joint.origin.translation
        transform = transform @ fixed
        joint_origins[:, index] = transform[:3, 3]
        joint_axes[:, index] = transform[:3, :3] @ joint.axis
        transform[:3, :3] = transform[:3, :3] @ _axis_rotation(joint.axis, float(angle))
        link_transforms[index] = transform

    tool = np.eye(4)
    tool[:3, :3] = arm.end_effector.rotation
    tool[:3, 3] = arm.end_effector.translation
    transform = transform @ tool
    return link_transforms, transform, joint_origins, joint_axes


def fk(arm: SerialArm, q: Any) -> SE3:
    """Return the end-effector pose in the world frame."""

    values = _validate_joint_vector(arm, q)
    _, transform, _, _ = _forward_raw(arm, values)
    return SE3(transform[:3, :3], transform[:3, 3])


def fk_all(arm: SerialArm, q: Any) -> tuple[tuple[SE3, ...], SE3]:
    """Return moving-link poses after each joint and the end-effector pose."""

    values = _validate_joint_vector(arm, q)
    link_transforms, transform, _, _ = _forward_raw(arm, values)
    links = tuple(
        SE3(link[:3, :3], link[:3, 3]) for link in link_transforms
    )
    return links, SE3(transform[:3, :3], transform[:3, 3])


def geometric_jacobian(arm: SerialArm, q: Any, *, point: Any = None) -> np.ndarray:
    """Return the world-frame geometric Jacobian with rows ``[linear; angular]``."""

    values = _validate_joint_vector(arm, q)
    _, transform, joint_origins, joint_axes = _forward_raw(arm, values)
    if point is None:
        target = transform[:3, 3]
    else:
        try:
            target = np.asarray(point, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("point must contain three finite numbers") from exc
        if target.shape != (3,):
            raise ValueError(f"point must have shape (3,), got {target.shape}")
        if not np.all(np.isfinite(target)):
            raise ValueError("point must contain only finite values")

    jacobian = np.empty((6, arm.n))
    for index in range(arm.n):
        jacobian[:3, index] = np.cross(
            joint_axes[:, index], target - joint_origins[:, index]
        )
        jacobian[3:, index] = joint_axes[:, index]
    return jacobian


def singularity_report(
    arm: SerialArm, q: Any, *, threshold: float = 0.02
) -> SingularityReport:
    """Evaluate the Jacobian at ``q`` and classify it against ``threshold``."""

    if isinstance(threshold, bool):
        raise ValueError("threshold must be a finite nonnegative number")
    try:
        threshold_value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be a finite nonnegative number") from exc
    if not math.isfinite(threshold_value) or threshold_value < 0.0:
        raise ValueError("threshold must be a finite nonnegative number")

    jacobian = geometric_jacobian(arm, q)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    sigma_min = float(singular_values[-1])
    sigma_max = float(singular_values[0])
    condition_number = math.inf if sigma_min <= 1e-12 else sigma_max / sigma_min
    return SingularityReport(
        singular_values=singular_values,
        manipulability=float(np.prod(singular_values)),
        sigma_min=sigma_min,
        condition_number=condition_number,
        is_singular=sigma_min < threshold_value,
    )
