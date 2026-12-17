"""Cartesian impedance control."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from .dynamics import gravity_compensation
from .kinematics import fk, geometric_jacobian
from .math3d import SE3, so3_log
from .model import SerialArm

__all__ = [
    "CartesianImpedanceController",
    "CartesianReference",
    "ControlResult",
    "ImpedanceConfig",
    "load_impedance_configs",
]

_CONFIG_REQUIRED = {
    "translational_stiffness",
    "translational_damping",
    "rotational_stiffness",
    "rotational_damping",
    "nullspace_stiffness",
    "nullspace_damping",
}


def _as_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _check_keys(value: Mapping[str, Any], required: set[str], name: str) -> None:
    keys = set(value)
    missing = required - keys
    if missing:
        raise ValueError(f"{name} is missing required field(s): {sorted(missing)}")
    unknown = keys - required
    if unknown:
        raise ValueError(f"{name} has unknown field(s): {sorted(unknown)}")


def _finite_number(value: Any, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if nonnegative and number < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return number


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.array(array, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _vector3(value: Any, name: str, *, nonnegative: bool = False) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a numeric vector of length 3")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric vector of length 3") from exc
    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if nonnegative and np.any(array < 0.0):
        raise ValueError(f"{name} must be nonnegative")
    return _readonly(array)


@dataclass(frozen=True, slots=True)
class ImpedanceConfig:
    translational_stiffness: np.ndarray
    translational_damping: np.ndarray
    rotational_stiffness: np.ndarray
    rotational_damping: np.ndarray
    nullspace_stiffness: float = 0.0
    nullspace_damping: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "translational_stiffness",
            "translational_damping",
            "rotational_stiffness",
            "rotational_damping",
        ):
            object.__setattr__(
                self,
                name,
                _vector3(getattr(self, name), name, nonnegative=True),
            )
        for name in ("nullspace_stiffness", "nullspace_damping"):
            object.__setattr__(
                self,
                name,
                _finite_number(getattr(self, name), name, nonnegative=True),
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ImpedanceConfig":
        mapping = _as_mapping(data, "impedance configuration")
        _check_keys(mapping, _CONFIG_REQUIRED, "impedance configuration")
        return cls(**{name: mapping[name] for name in _CONFIG_REQUIRED})


def load_impedance_configs(path: str | Path) -> dict[str, ImpedanceConfig]:
    """Load a mapping of arm names to validated impedance controllers."""

    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {source}: {exc.msg}") from exc
    root = _as_mapping(data, "impedance configuration file")
    configs: dict[str, ImpedanceConfig] = {}
    for name, value in root.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("controller names must be nonempty strings")
        configs[name] = ImpedanceConfig.from_dict(value)
    return configs


@dataclass(frozen=True, slots=True)
class CartesianReference:
    pose: SE3
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.pose, SE3):
            raise ValueError("pose must be an SE3 transform")
        object.__setattr__(
            self,
            "linear_velocity",
            _vector3(self.linear_velocity, "linear_velocity"),
        )
        object.__setattr__(
            self,
            "angular_velocity",
            _vector3(self.angular_velocity, "angular_velocity"),
        )


@dataclass(frozen=True, slots=True)
class ControlResult:
    torque: np.ndarray
    wrench: np.ndarray
    position_error: float
    orientation_error: float
    ee_pose: SE3
    saturated: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "torque", _readonly(self.torque))
        object.__setattr__(self, "wrench", _readonly(self.wrench))


def _joint_state(value, length: int, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain {length} finite numbers") from exc
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


class CartesianImpedanceController:
    """Translation and rotation impedance plus gravity compensation."""

    def __init__(self, arm: SerialArm, config: ImpedanceConfig) -> None:
        if not isinstance(arm, SerialArm):
            raise ValueError("arm must be a SerialArm instance")
        if not isinstance(config, ImpedanceConfig):
            if isinstance(config, Mapping):
                config = ImpedanceConfig.from_dict(config)
            else:
                raise ValueError("config must be an ImpedanceConfig")
        self.arm = arm
        self.config = config

    def compute(
        self, q, qd, reference: CartesianReference
    ) -> ControlResult:
        """Compute joint torques from measured state and a Cartesian reference."""

        positions = _joint_state(q, self.arm.n, "q")
        velocities = _joint_state(qd, self.arm.n, "qd")
        if not isinstance(reference, CartesianReference):
            raise ValueError("reference must be a CartesianReference")

        pose = fk(self.arm, positions)
        jacobian = geometric_jacobian(self.arm, positions)
        twist = jacobian @ velocities
        position_error_vector = reference.pose.translation - pose.translation
        orientation_error_vector = so3_log(
            reference.pose.rotation @ pose.rotation.T
        )
        force = (
            self.config.translational_stiffness * position_error_vector
            + self.config.translational_damping
            * (reference.linear_velocity - twist[:3])
        )
        moment = (
            self.config.rotational_stiffness * orientation_error_vector
            + self.config.rotational_damping
            * (reference.angular_velocity - twist[3:])
        )
        wrench = np.concatenate([force, moment])
        torque = jacobian.T @ wrench + gravity_compensation(self.arm, positions)

        if (
            self.arm.n > 6
            and (self.config.nullspace_stiffness > 0.0 or self.config.nullspace_damping > 0.0)
        ):
            _, singular_values, right_transpose = np.linalg.svd(
                jacobian, full_matrices=True
            )
            tolerance = (
                np.finfo(float).eps
                * max(jacobian.shape)
                * max(float(singular_values[0]), 1.0)
            )
            rank = int(np.sum(singular_values > tolerance))
            nullspace_basis = right_transpose[rank:]
            posture_torque = (
                self.config.nullspace_stiffness * (self.arm.home - positions)
                - self.config.nullspace_damping * velocities
            )
            if nullspace_basis.size:
                torque += nullspace_basis.T @ (nullspace_basis @ posture_torque)

        limits = self.arm.torque_limits
        clipped = np.clip(torque, -limits, limits)
        return ControlResult(
            torque=clipped,
            wrench=wrench,
            position_error=float(np.linalg.norm(position_error_vector)),
            orientation_error=float(np.linalg.norm(orientation_error_vector)),
            ee_pose=pose,
            saturated=bool(np.any(np.abs(torque) > limits + 1e-12)),
        )
