"""Static gravity compensation."""

from __future__ import annotations

import numpy as np

from .kinematics import fk_all, geometric_jacobian
from .model import SerialArm

__all__ = ["GRAVITY", "gravity_compensation"]

GRAVITY = np.array([0.0, 0.0, -9.81])


def gravity_compensation(arm: SerialArm, q) -> np.ndarray:
    """Return joint torques that hold the arm statically at ``q``.

    The torque is the negative sum of each link's gravity force projected
    through its center-of-mass Jacobian. With the standard MuJoCo convention,
    this equals ``qfrc_bias`` at zero velocity.
    """

    link_poses, _ = fk_all(arm, q)
    torque = np.zeros(arm.n)
    for index, (joint, link_pose) in enumerate(zip(arm.joints, link_poses)):
        com_world = link_pose.apply(joint.link.com)
        jacobian = geometric_jacobian(arm, q, point=com_world)
        # A link COM is not affected by joints farther down the chain.
        torque[: index + 1] -= jacobian[:3, : index + 1].T @ (
            joint.link.mass * GRAVITY
        )
    return torque
