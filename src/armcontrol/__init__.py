"""Kinematics and control for serial arms."""

from .kinematics import (
    SingularityReport,
    fk,
    fk_all,
    geometric_jacobian,
    singularity_report,
)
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
from .model import JointSpec, LinkSpec, SerialArm

__version__ = "0.1.0"

__all__ = [
    "SE3",
    "JointSpec",
    "LinkSpec",
    "SerialArm",
    "SingularityReport",
    "euler_to_rotmat",
    "fk",
    "fk_all",
    "geometric_jacobian",
    "quat_multiply",
    "quat_normalize",
    "quat_slerp",
    "quat_to_rotmat",
    "rotmat_to_euler",
    "rotmat_to_quat",
    "skew",
    "singularity_report",
    "so3_exp",
    "so3_log",
]
