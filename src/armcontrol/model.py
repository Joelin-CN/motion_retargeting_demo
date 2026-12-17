"""Robot configuration loading and validation."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from .math3d import SE3, quat_to_rotmat

__all__ = ["JointSpec", "LinkSpec", "SerialArm"]

_TOP_LEVEL_REQUIRED = {"name", "joints", "end_effector", "home"}
_TOP_LEVEL_OPTIONAL = {"description", "validation"}
_JOINT_REQUIRED = {
    "name",
    "type",
    "origin_xyz",
    "origin_quat_wxyz",
    "axis",
    "limits",
    "velocity_limit",
    "torque_limit",
    "link",
}
_LIMIT_REQUIRED = {"lower", "upper"}
_LINK_REQUIRED = {"name", "mass", "com_xyz", "inertia_diag", "visual_radius"}
_END_EFFECTOR_REQUIRED = {"name", "origin_xyz", "origin_quat_wxyz"}
_VALIDATION_REQUIRED = {"tracking_goal_q"}


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _check_keys(
    value: Mapping[str, Any],
    required: set[str],
    optional: set[str],
    name: str,
) -> None:
    keys = set(value)
    missing = required - keys
    if missing:
        raise ValueError(f"{name} is missing required field(s): {sorted(missing)}")
    unknown = keys - required - optional
    if unknown:
        raise ValueError(f"{name} has unknown field(s): {sorted(unknown)}")


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _finite_real(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _vector(value: Any, length: int, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a numeric sequence of length {length}")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric sequence of length {length}") from exc
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _unit_axis(value: Any, name: str) -> np.ndarray:
    axis = _vector(value, 3, name)
    norm = float(np.linalg.norm(axis))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(f"{name} must be a unit vector")
    return axis / norm


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.array(array, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _parse_fixed_transform(value: Mapping[str, Any], name: str) -> SE3:
    position = _vector(value["origin_xyz"], 3, f"{name}.origin_xyz")
    quaternion = _vector(value["origin_quat_wxyz"], 4, f"{name}.origin_quat_wxyz")
    try:
        rotation = quat_to_rotmat(quaternion)
    except ValueError as exc:
        raise ValueError(f"{name}.origin_quat_wxyz is invalid: {exc}") from exc
    return SE3(rotation, position)


@dataclass(frozen=True, slots=True)
class LinkSpec:
    """Inertial and visual properties of one moving link."""

    name: str
    mass: float
    com: np.ndarray
    inertia_diag: np.ndarray
    visual_radius: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "com", _readonly(np.asarray(self.com, dtype=float)))
        object.__setattr__(
            self, "inertia_diag", _readonly(np.asarray(self.inertia_diag, dtype=float))
        )


@dataclass(frozen=True, slots=True)
class JointSpec:
    """A revolute joint, its fixed parent transform and its moving link."""

    name: str
    origin: SE3
    axis: np.ndarray
    lower: float
    upper: float
    velocity_limit: float
    torque_limit: float
    link: LinkSpec

    def __post_init__(self) -> None:
        object.__setattr__(self, "axis", _readonly(np.asarray(self.axis, dtype=float)))


def _parse_link(value: Any, name: str) -> LinkSpec:
    link = _mapping(value, name)
    _check_keys(link, _LINK_REQUIRED, set(), name)
    mass = _finite_real(link["mass"], f"{name}.mass", positive=True)
    com = _vector(link["com_xyz"], 3, f"{name}.com_xyz")
    inertia = _vector(link["inertia_diag"], 3, f"{name}.inertia_diag")
    if np.any(inertia <= 0.0):
        raise ValueError(f"{name}.inertia_diag must contain positive values")
    scale = max(float(np.max(inertia)), 1.0)
    ix, iy, iz = (float(component) for component in inertia)
    if (
        ix + iy < iz - 1e-12 * scale
        or ix + iz < iy - 1e-12 * scale
        or iy + iz < ix - 1e-12 * scale
    ):
        raise ValueError(f"{name}.inertia_diag violates the inertia triangle inequality")
    visual_radius = _finite_real(link["visual_radius"], f"{name}.visual_radius", positive=True)
    return LinkSpec(
        name=_nonempty_string(link["name"], f"{name}.name"),
        mass=mass,
        com=com,
        inertia_diag=inertia,
        visual_radius=visual_radius,
    )


def _parse_joint(value: Any, name: str) -> JointSpec:
    joint = _mapping(value, name)
    _check_keys(joint, _JOINT_REQUIRED, set(), name)
    if joint["type"] != "revolute":
        raise ValueError(f"{name}.type must be 'revolute'")
    fixed_origin = _parse_fixed_transform(joint, name)
    axis = _unit_axis(joint["axis"], f"{name}.axis")
    limits = _mapping(joint["limits"], f"{name}.limits")
    _check_keys(limits, _LIMIT_REQUIRED, set(), f"{name}.limits")
    lower = _finite_real(limits["lower"], f"{name}.limits.lower")
    upper = _finite_real(limits["upper"], f"{name}.limits.upper")
    if lower >= upper:
        raise ValueError(f"{name}.limits.lower must be smaller than limits.upper")
    velocity_limit = _finite_real(joint["velocity_limit"], f"{name}.velocity_limit", positive=True)
    torque_limit = _finite_real(joint["torque_limit"], f"{name}.torque_limit", positive=True)
    link = _parse_link(joint["link"], f"{name}.link")
    return JointSpec(
        name=_nonempty_string(joint["name"], f"{name}.name"),
        origin=fixed_origin,
        axis=axis,
        lower=lower,
        upper=upper,
        velocity_limit=velocity_limit,
        torque_limit=torque_limit,
        link=link,
    )


def _check_configuration(configuration: np.ndarray, name: str, joints: Sequence[JointSpec]) -> None:
    lower = np.array([joint.lower for joint in joints])
    upper = np.array([joint.upper for joint in joints])
    if configuration.shape != (len(joints),):
        raise ValueError(f"{name} must have one value per joint")
    if np.any(configuration < lower) or np.any(configuration > upper):
        raise ValueError(f"{name} must lie within all joint limits")


@dataclass(frozen=True, slots=True)
class SerialArm:
    """A fixed-base serial chain with revolute joints and an end-effector frame."""

    name: str
    joints: tuple[JointSpec, ...]
    end_effector: SE3
    home: np.ndarray
    description: str = ""
    tracking_goal_q: np.ndarray | None = None
    end_effector_name: str = "tcp"

    def __post_init__(self) -> None:
        joints = tuple(self.joints)
        if not joints:
            raise ValueError("a serial arm needs at least one joint")
        object.__setattr__(self, "joints", joints)
        object.__setattr__(self, "home", _readonly(np.asarray(self.home, dtype=float)))
        if self.tracking_goal_q is not None:
            object.__setattr__(
                self,
                "tracking_goal_q",
                _readonly(np.asarray(self.tracking_goal_q, dtype=float)),
            )

    @property
    def n(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(joint.name for joint in self.joints)

    @property
    def link_names(self) -> tuple[str, ...]:
        return tuple(joint.link.name for joint in self.joints)

    @property
    def lower(self) -> np.ndarray:
        return _readonly(np.array([joint.lower for joint in self.joints]))

    @property
    def upper(self) -> np.ndarray:
        return _readonly(np.array([joint.upper for joint in self.joints]))

    @property
    def velocity_limits(self) -> np.ndarray:
        return _readonly(np.array([joint.velocity_limit for joint in self.joints]))

    @property
    def torque_limits(self) -> np.ndarray:
        return _readonly(np.array([joint.torque_limit for joint in self.joints]))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SerialArm":
        root = _mapping(data, "top level")
        _check_keys(root, _TOP_LEVEL_REQUIRED, _TOP_LEVEL_OPTIONAL, "top level")
        description = root.get("description", "")
        if not isinstance(description, str):
            raise ValueError("description must be a string")
        joints_value = root["joints"]
        if isinstance(joints_value, (str, bytes)) or not isinstance(joints_value, Sequence):
            raise ValueError("joints must be a nonempty list")
        joints = tuple(
            _parse_joint(joint, f"joints[{index}]")
            for index, joint in enumerate(joints_value)
        )
        if not joints:
            raise ValueError("joints must be a nonempty list")

        joint_names = [joint.name for joint in joints]
        if len(set(joint_names)) != len(joint_names):
            raise ValueError("joint names must be unique")
        link_names = [joint.link.name for joint in joints]
        if len(set(link_names)) != len(link_names):
            raise ValueError("link names must be unique")

        end_effector_value = _mapping(root["end_effector"], "end_effector")
        _check_keys(end_effector_value, _END_EFFECTOR_REQUIRED, set(), "end_effector")
        end_effector_name = _nonempty_string(
            end_effector_value["name"], "end_effector.name"
        )
        end_effector = _parse_fixed_transform(end_effector_value, "end_effector")

        home = _vector(root["home"], len(joints), "home")
        _check_configuration(home, "home", joints)

        tracking_goal_q: np.ndarray | None = None
        if "validation" in root:
            validation = _mapping(root["validation"], "validation")
            _check_keys(validation, _VALIDATION_REQUIRED, set(), "validation")
            tracking_goal_q = _vector(
                validation["tracking_goal_q"], len(joints), "validation.tracking_goal_q"
            )
            _check_configuration(
                tracking_goal_q, "validation.tracking_goal_q", joints
            )

        return cls(
            name=_nonempty_string(root["name"], "name"),
            description=description,
            joints=joints,
            end_effector=end_effector,
            home=home,
            tracking_goal_q=tracking_goal_q,
            end_effector_name=end_effector_name,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "SerialArm":
        source = Path(path)
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {source}: {exc.msg}") from exc
        return cls.from_dict(data)
