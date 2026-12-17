"""MJCF generation and a small MuJoCo plant adapter."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .math3d import SE3, rotmat_to_quat
from .model import SerialArm

__all__ = ["MujocoArm", "build_mjcf"]

_TIMESTEP = 0.001
_GRAVITY = "0 0 -9.81"
_ARM_COLORS = (
    "0.20 0.42 0.68 1",
    "0.28 0.55 0.72 1",
    "0.36 0.64 0.74 1",
    "0.45 0.70 0.72 1",
    "0.55 0.74 0.67 1",
    "0.67 0.75 0.58 1",
    "0.78 0.72 0.48 1",
)


def _numbers(values) -> str:
    return " ".join(f"{float(value):.15g}" for value in values)


def _vector_quat(rotation: np.ndarray) -> str:
    return _numbers(rotmat_to_quat(rotation))


def _add_visual(
    body: ET.Element,
    name: str,
    radius: float,
    target: np.ndarray,
    color: str,
) -> None:
    length = float(np.linalg.norm(target))
    attributes = {
        "name": name,
        "type": "capsule" if length > 1e-9 else "sphere",
        "size": _numbers([radius]),
        "rgba": color,
        "contype": "0",
        "conaffinity": "0",
        "density": "0",
        "group": "1",
    }
    if length > 1e-9:
        attributes["fromto"] = _numbers([0.0, 0.0, 0.0, *target])
    ET.SubElement(body, "geom", attributes)


def build_mjcf(arm: SerialArm) -> str:
    """Generate a deterministic MJCF document for ``arm``."""

    root = ET.Element("mujoco", {"model": arm.name})
    ET.SubElement(root, "compiler", {"angle": "radian", "autolimits": "true"})
    ET.SubElement(
        root,
        "option",
        {
            "timestep": f"{_TIMESTEP:g}",
            "gravity": _GRAVITY,
            "integrator": "Euler",
        },
    )
    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "joint", {"armature": "0.01", "damping": "0.05"})

    worldbody = ET.SubElement(root, "worldbody")
    first_joint = arm.joints[0]
    first_origin = first_joint.origin.translation
    if np.linalg.norm(first_origin) > 1e-9:
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "base_visual",
                "type": "capsule",
                "fromto": _numbers([0.0, 0.0, 0.0, *first_origin]),
                "size": _numbers([max(0.05, first_joint.link.visual_radius * 1.2)]),
                "rgba": "0.25 0.25 0.28 1",
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "group": "1",
            },
        )

    parent = worldbody
    for index, joint in enumerate(arm.joints):
        body = ET.SubElement(
            parent,
            "body",
            {
                "name": joint.link.name,
                "pos": _numbers(joint.origin.translation),
                "quat": _vector_quat(joint.origin.rotation),
            },
        )
        ET.SubElement(
            body,
            "joint",
            {
                "name": joint.name,
                "type": "hinge",
                "axis": _numbers(joint.axis),
                "range": _numbers([joint.lower, joint.upper]),
                "limited": "true",
            },
        )
        ET.SubElement(
            body,
            "inertial",
            {
                "pos": _numbers(joint.link.com),
                "mass": _numbers([joint.link.mass]),
                "diaginertia": _numbers(joint.link.inertia_diag),
            },
        )
        if index + 1 < arm.n:
            next_origin = arm.joints[index + 1].origin.translation
        else:
            next_origin = arm.end_effector.translation
        _add_visual(
            body,
            f"{joint.link.name}_visual",
            joint.link.visual_radius,
            next_origin,
            _ARM_COLORS[index % len(_ARM_COLORS)],
        )
        if index == arm.n - 1:
            ET.SubElement(
                body,
                "site",
                {
                    "name": arm.end_effector_name,
                    "pos": _numbers(arm.end_effector.translation),
                    "quat": _vector_quat(arm.end_effector.rotation),
                    "size": "0.012",
                    "rgba": "0.9 0.15 0.1 1",
                },
            )
        parent = body

    actuators = ET.SubElement(root, "actuator")
    for joint in arm.joints:
        ET.SubElement(
            actuators,
            "motor",
            {
                "name": f"{joint.name}_motor",
                "joint": joint.name,
                "gear": "1",
                "ctrllimited": "true",
                "ctrlrange": _numbers([-joint.torque_limit, joint.torque_limit]),
            },
        )

    ET.indent(root, space="  ")
    body_text = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + body_text + "\n"


def _as_joint_vector(value, length: int, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain {length} finite numbers") from exc
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


class MujocoArm:
    """A MuJoCo plant whose state is exposed in the arm's joint order."""

    def __init__(self, arm: SerialArm) -> None:
        self.arm = arm
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(arm))
        self.data = mujoco.MjData(self.model)
        self.site_name = arm.end_effector_name
        self.site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, self.site_name
        )
        if self.site_id < 0:
            raise RuntimeError(f"MuJoCo site {self.site_name!r} was not generated")

        self._qpos_indices = np.empty(arm.n, dtype=int)
        self._dof_indices = np.empty(arm.n, dtype=int)
        self._actuator_ids = np.empty(arm.n, dtype=int)
        for index, joint in enumerate(arm.joints):
            joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, joint.name
            )
            if joint_id < 0:
                raise RuntimeError(f"MuJoCo joint {joint.name!r} was not generated")
            self._qpos_indices[index] = self.model.jnt_qposadr[joint_id]
            self._dof_indices[index] = self.model.jnt_dofadr[joint_id]
            actuator_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{joint.name}_motor"
            )
            if actuator_id < 0:
                raise RuntimeError(f"MuJoCo actuator for {joint.name!r} was not generated")
            self._actuator_ids[index] = actuator_id

        self.reset(arm.home)

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self._qpos_indices].copy()

    @property
    def qd(self) -> np.ndarray:
        return self.data.qvel[self._dof_indices].copy()

    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def ee_pose(self) -> SE3:
        rotation = self.data.site_xmat[self.site_id].reshape(3, 3)
        translation = self.data.site_xpos[self.site_id]
        return SE3(rotation, translation)

    @property
    def bias_torque(self) -> np.ndarray:
        """Generalized bias force ``qfrc_bias`` in arm joint order."""

        return self.data.qfrc_bias[self._dof_indices].copy()

    def reset(self, q, qd=None) -> None:
        positions = _as_joint_vector(q, self.arm.n, "q")
        velocities = (
            np.zeros(self.arm.n)
            if qd is None
            else _as_joint_vector(qd, self.arm.n, "qd")
        )
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._qpos_indices] = positions
        self.data.qvel[self._dof_indices] = velocities
        mujoco.mj_forward(self.model, self.data)

    def set_torque(self, torque) -> None:
        values = _as_joint_vector(torque, self.arm.n, "torque")
        self.data.ctrl[self._actuator_ids] = values

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data)
