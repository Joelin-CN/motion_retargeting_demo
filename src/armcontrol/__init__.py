"""Kinematics and control for serial arms."""

from .control import (
    CartesianImpedanceController,
    CartesianReference,
    ControlResult,
    ImpedanceConfig,
)
from .dynamics import gravity_compensation
from .ik import IKResult, solve_ik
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
from .trajectories import (
    CartesianTrajectory,
    JointTrajectory,
    plan_cartesian_arc,
    plan_cartesian_line,
    plan_joint_trajectory,
)

__version__ = "0.1.0"

__all__ = [
    "SE3",
    "JointSpec",
    "IKResult",
    "LinkSpec",
    "SerialArm",
    "SingularityReport",
    "CartesianTrajectory",
    "CartesianImpedanceController",
    "CartesianReference",
    "ControlResult",
    "ImpedanceConfig",
    "JointTrajectory",
    "euler_to_rotmat",
    "fk",
    "fk_all",
    "geometric_jacobian",
    "gravity_compensation",
    "plan_cartesian_arc",
    "plan_cartesian_line",
    "plan_joint_trajectory",
    "quat_multiply",
    "quat_normalize",
    "quat_slerp",
    "quat_to_rotmat",
    "rotmat_to_euler",
    "rotmat_to_quat",
    "skew",
    "singularity_report",
    "solve_ik",
    "so3_exp",
    "so3_log",
]
