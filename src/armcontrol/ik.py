"""Numerical inverse kinematics with adaptive damping."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import fk, geometric_jacobian
from .math3d import SE3, so3_log
from .model import SerialArm

__all__ = ["IKResult", "solve_ik"]

_DEFAULT_POSITION_TOLERANCE = 1e-4
_DEFAULT_ORIENTATION_TOLERANCE = 1e-3
_DEFAULT_MAX_ITERS = 200
_DEFAULT_DAMPING = 0.02
_DEFAULT_SINGULARITY_THRESHOLD = 0.05
_DEFAULT_MAX_DAMPING = 0.25
_DEFAULT_MAX_STEP = 0.5
_DEFAULT_NULLSPACE_GAIN = 0.05
_LINE_SEARCH_FACTORS = (1.0, 0.5, 0.25)


@dataclass(frozen=True, slots=True)
class IKResult:
    """Result of one inverse-kinematics call."""

    success: bool
    q: np.ndarray
    position_error: float
    orientation_error: float
    iterations: int
    attempts: int
    limit_saturated: bool

    def __post_init__(self) -> None:
        q = np.array(self.q, dtype=float, copy=True)
        q.setflags(write=False)
        object.__setattr__(self, "q", q)


def _check_finite_number(value, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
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
    if nonnegative and number < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return number


def _check_integer(value, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _joint_vector(arm: SerialArm, value, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain {arm.n} finite numbers") from exc
    if array.shape != (arm.n,):
        raise ValueError(f"{name} must have shape ({arm.n},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(array < arm.lower) or np.any(array > arm.upper):
        raise ValueError(f"{name} must lie within all joint limits")
    return array.copy()


def _residual(arm: SerialArm, target: SE3, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pose = fk(arm, q)
    position_error = target.translation - pose.translation
    orientation_error = so3_log(target.rotation @ pose.rotation.T)
    return position_error, orientation_error


def _damped_pseudoinverse(
    jacobian: np.ndarray,
    damping: float,
    singularity_threshold: float,
    max_damping: float,
) -> tuple[np.ndarray, np.ndarray]:
    left, singular_values, right_transpose = np.linalg.svd(jacobian, full_matrices=True)
    effective_damping = damping
    sigma_min = float(singular_values[-1])
    if (
        singularity_threshold > 0.0
        and sigma_min < singularity_threshold
        and max_damping > damping
    ):
        proximity = 1.0 - sigma_min / singularity_threshold
        effective_damping = min(
            max_damping, damping + proximity * (max_damping - damping)
        )

    if effective_damping > 0.0:
        factors = singular_values / (
            singular_values * singular_values + effective_damping * effective_damping
        )
    else:
        cutoff = max(float(singular_values[0]), 1.0) * np.finfo(float).eps
        factors = np.divide(
            1.0,
            singular_values,
            out=np.zeros_like(singular_values),
            where=singular_values > cutoff,
        )
    count = singular_values.size
    right = right_transpose.T[:, :count]
    pseudoinverse = (right * factors) @ left[:, :count].T
    # With the six task rows, the remaining right-singular directions span the
    # exact nullspace. Using this instead of a damped projector prevents the
    # posture term from leaking into the end-effector task.
    nullspace = right_transpose[count:].T
    return pseudoinverse, nullspace


def _solve_attempt(
    arm: SerialArm,
    target: SE3,
    start: np.ndarray,
    *,
    max_iters: int,
    position_tolerance: float,
    orientation_tolerance: float,
    damping: float,
    singularity_threshold: float,
    max_damping: float,
    max_step: float,
    nullspace_gain: float,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    q = start.copy()
    position_error, orientation_error = _residual(arm, target, q)
    iterations = 0

    for _ in range(max_iters):
        if (
            np.linalg.norm(position_error) <= position_tolerance
            and np.linalg.norm(orientation_error) <= orientation_tolerance
        ):
            break

        jacobian = geometric_jacobian(arm, q)
        jacobian_pinv, nullspace = _damped_pseudoinverse(
            jacobian, damping, singularity_threshold, max_damping
        )
        delta = jacobian_pinv @ np.concatenate([position_error, orientation_error])
        if arm.n > 6 and nullspace_gain > 0.0 and nullspace.size:
            delta += nullspace @ (nullspace.T @ (nullspace_gain * (arm.home - q)))

        largest = float(np.max(np.abs(delta)))
        if largest > max_step:
            delta *= max_step / largest

        current_score = float(position_error @ position_error + orientation_error @ orientation_error)
        accepted = False
        for factor in _LINE_SEARCH_FACTORS:
            candidate = np.clip(q + factor * delta, arm.lower, arm.upper)
            candidate_position, candidate_orientation = _residual(
                arm, target, candidate
            )
            candidate_score = float(
                candidate_position @ candidate_position
                + candidate_orientation @ candidate_orientation
            )
            if candidate_score < current_score:
                q = candidate
                position_error = candidate_position
                orientation_error = candidate_orientation
                iterations += 1
                accepted = True
                break
        if not accepted:
            break

    return q, iterations, position_error, orientation_error


def _make_result(
    arm: SerialArm,
    q: np.ndarray,
    position_error: np.ndarray,
    orientation_error: np.ndarray,
    iterations: int,
    attempts: int,
    position_tolerance: float,
    orientation_tolerance: float,
) -> IKResult:
    position_norm = float(np.linalg.norm(position_error))
    orientation_norm = float(np.linalg.norm(orientation_error))
    tolerance = 1e-9
    limit_saturated = bool(
        np.any(q <= arm.lower + tolerance) or np.any(q >= arm.upper - tolerance)
    )
    return IKResult(
        success=(
            position_norm <= position_tolerance
            and orientation_norm <= orientation_tolerance
        ),
        q=q,
        position_error=position_norm,
        orientation_error=orientation_norm,
        iterations=iterations,
        attempts=attempts,
        limit_saturated=limit_saturated,
    )


def solve_ik(
    arm: SerialArm,
    target: SE3,
    q0=None,
    *,
    max_iters: int = _DEFAULT_MAX_ITERS,
    position_tolerance: float = _DEFAULT_POSITION_TOLERANCE,
    orientation_tolerance: float = _DEFAULT_ORIENTATION_TOLERANCE,
    damping: float = _DEFAULT_DAMPING,
    singularity_threshold: float = _DEFAULT_SINGULARITY_THRESHOLD,
    max_damping: float = _DEFAULT_MAX_DAMPING,
    max_step: float = _DEFAULT_MAX_STEP,
    restarts: int = 0,
    seed: int = 0,
    nullspace_gain: float = _DEFAULT_NULLSPACE_GAIN,
) -> IKResult:
    """Solve a full-pose IK problem with damped least squares.

    The initial guess defaults to ``arm.home``. Additional deterministic
    random restarts are drawn inside the joint limits when requested.
    Unreachable targets return ``success=False`` rather than raising.
    """

    if not isinstance(target, SE3):
        raise ValueError("target must be an SE3 pose")
    max_iters = _check_integer(max_iters, "max_iters", minimum=1)
    restarts = _check_integer(restarts, "restarts", minimum=0)
    position_tolerance = _check_finite_number(
        position_tolerance, "position_tolerance", positive=True
    )
    orientation_tolerance = _check_finite_number(
        orientation_tolerance, "orientation_tolerance", positive=True
    )
    damping = _check_finite_number(damping, "damping", nonnegative=True)
    max_damping = _check_finite_number(max_damping, "max_damping", positive=True)
    if max_damping < damping:
        raise ValueError("max_damping must be greater than or equal to damping")
    singularity_threshold = _check_finite_number(
        singularity_threshold, "singularity_threshold", nonnegative=True
    )
    max_step = _check_finite_number(max_step, "max_step", positive=True)
    nullspace_gain = _check_finite_number(
        nullspace_gain, "nullspace_gain", nonnegative=True
    )
    initial = (
        arm.home.copy()
        if q0 is None
        else _joint_vector(arm, q0, "q0")
    )

    rng = np.random.default_rng(seed)
    total_iterations = 0
    attempts = 0
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None

    for attempt_index in range(restarts + 1):
        if attempt_index == 0:
            start = initial
        else:
            start = rng.uniform(arm.lower, arm.upper)
        q, iterations, position_error, orientation_error = _solve_attempt(
            arm,
            target,
            start,
            max_iters=max_iters,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            damping=damping,
            singularity_threshold=singularity_threshold,
            max_damping=max_damping,
            max_step=max_step,
            nullspace_gain=nullspace_gain,
        )
        attempts += 1
        total_iterations += iterations
        candidate = _make_result(
            arm,
            q,
            position_error,
            orientation_error,
            total_iterations,
            attempts,
            position_tolerance,
            orientation_tolerance,
        )
        if candidate.success:
            return candidate
        score = (
            candidate.position_error / position_tolerance
            + candidate.orientation_error / orientation_tolerance
        )
        if best is None or score < best[0]:
            best = (score, q, position_error, orientation_error)

    assert best is not None
    _, best_q, best_position, best_orientation = best
    return _make_result(
        arm,
        best_q,
        best_position,
        best_orientation,
        total_iterations,
        attempts,
        position_tolerance,
        orientation_tolerance,
    )
