"""Kinematics and control for serial arms."""

from .math3d import (
    SE3,
    euler_to_rotmat,
    quat_multiply,
    quat_normalize,
    quat_slerp,
    quat_to_rotmat,
    rotmat_to_euler,
    rotmat_to_quat,
    skew,
    so3_exp,
    so3_log,
)

__version__ = "0.1.0"

__all__ = [
    "SE3",
    "euler_to_rotmat",
    "quat_multiply",
    "quat_normalize",
    "quat_slerp",
    "quat_to_rotmat",
    "rotmat_to_euler",
    "rotmat_to_quat",
    "skew",
    "so3_exp",
    "so3_log",
]
