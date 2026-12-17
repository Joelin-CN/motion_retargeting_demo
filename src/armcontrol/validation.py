"""Fixed-seed acceptance checks and performance measurements."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .control import (
    CartesianImpedanceController,
    CartesianReference,
    ImpedanceConfig,
)
from .dynamics import gravity_compensation
from .ik import solve_ik
from .kinematics import fk, geometric_jacobian
from .math3d import SE3, so3_log
from .model import SerialArm
from .mujoco_backend import MujocoArm
from .trajectories import plan_cartesian_line

__all__ = [
    "FKComparison",
    "FKPerformance",
    "FK_PERFORMANCE_BUDGET",
    "FK_POSITION_TOLERANCE",
    "FK_SAMPLE_COUNT",
    "FK_SAMPLE_SEED",
    "GRAVITY_SAMPLE_COUNT",
    "GRAVITY_SAMPLE_SEED",
    "GRAVITY_TORQUE_TOLERANCE",
    "GravityComparison",
    "JACOBIAN_SAMPLE_COUNT",
    "JACOBIAN_SAMPLE_SEED",
    "JACOBIAN_STEP",
    "JACOBIAN_TOLERANCE",
    "IKBenchmark",
    "IK_ORIENTATION_TOLERANCE",
    "IK_POSITION_TOLERANCE",
    "IK_SOLVER_MAX_ITERATIONS",
    "IK_SOLVER_RESTARTS",
    "IK_SOLVER_SEED",
    "IK_SUCCESS_THRESHOLD",
    "IK_TARGET_COUNT",
    "IK_TARGET_MARGIN_FRACTION",
    "IK_TARGET_SEED",
    "IK_TARGET_SIGMA_MIN",
    "JacobianComparison",
    "TRACKING_DT",
    "TRACKING_DURATION",
    "TRACKING_RMSE_TOLERANCE",
    "TRACKING_SAMPLES",
    "TrackingResult",
    "benchmark_ik",
    "benchmark_fk",
    "compare_fk_to_mujoco",
    "compare_gravity_to_mujoco",
    "compare_jacobian_to_finite_difference",
    "sample_configurations",
    "simulate_tracking",
]

FK_SAMPLE_COUNT = 10_000
FK_SAMPLE_SEED = 1001
FK_POSITION_TOLERANCE = 0.1e-3
JACOBIAN_SAMPLE_COUNT = 1_000
JACOBIAN_SAMPLE_SEED = 1002
JACOBIAN_STEP = 1e-6
JACOBIAN_TOLERANCE = 1e-5
FK_PERFORMANCE_BUDGET = 10.0
GRAVITY_SAMPLE_COUNT = 1_000
GRAVITY_SAMPLE_SEED = 1004
GRAVITY_TORQUE_TOLERANCE = 1e-5
IK_TARGET_COUNT = 300
IK_TARGET_SEED = 1003
IK_TARGET_MARGIN_FRACTION = 0.1
IK_TARGET_SIGMA_MIN = 0.02
IK_POSITION_TOLERANCE = 1e-3
IK_ORIENTATION_TOLERANCE = 1e-2
IK_SUCCESS_THRESHOLD = 0.95
IK_SOLVER_SEED = 3003
IK_SOLVER_RESTARTS = 31
IK_SOLVER_MAX_ITERATIONS = 200
TRACKING_DURATION = 2.0
TRACKING_DT = 0.001
TRACKING_SAMPLES = int(round(TRACKING_DURATION / TRACKING_DT)) + 1
TRACKING_RMSE_TOLERANCE = 5e-3


@dataclass(frozen=True, slots=True)
class FKComparison:
    samples: int
    max_position_error: float
    max_orientation_error: float


@dataclass(frozen=True, slots=True)
class JacobianComparison:
    samples: int
    max_absolute_error: float


@dataclass(frozen=True, slots=True)
class FKPerformance:
    samples: int
    elapsed_seconds: float
    configurations_per_second: float


@dataclass(frozen=True, slots=True)
class GravityComparison:
    samples: int
    max_absolute_error: float


@dataclass(frozen=True, slots=True)
class IKBenchmark:
    samples: int
    successes: int
    success_rate: float
    max_success_position_error: float
    max_success_orientation_error: float
    strict_converged: int
    failed_targets: tuple[int, ...]
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class TrackingResult:
    samples: int
    rmse_position: float
    max_position_error: float
    rmse_orientation: float
    max_orientation_error: float
    saturated_steps: int
    elapsed_seconds: float


def _positive_count(count, name: str = "count") -> int:
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(count)


def sample_configurations(
    arm: SerialArm,
    count: int,
    seed: int,
    *,
    margin_fraction: float = 0.0,
) -> np.ndarray:
    """Sample joint vectors inside the limits with a fixed RNG seed."""

    samples = _positive_count(count)
    try:
        margin = float(margin_fraction)
    except (TypeError, ValueError) as exc:
        raise ValueError("margin_fraction must lie in [0, 0.5)") from exc
    if not math.isfinite(margin) or not 0.0 <= margin < 0.5:
        raise ValueError("margin_fraction must lie in [0, 0.5)")
    lower = arm.lower
    upper = arm.upper
    span = upper - lower
    rng = np.random.default_rng(seed)
    values = rng.uniform(
        lower + margin * span,
        upper - margin * span,
        size=(samples, arm.n),
    )
    values.setflags(write=False)
    return values


def compare_fk_to_mujoco(
    arm: SerialArm,
    count: int = FK_SAMPLE_COUNT,
    seed: int = FK_SAMPLE_SEED,
) -> FKComparison:
    """Compare this package's FK with MuJoCo on random joint configurations."""

    configurations = sample_configurations(arm, count, seed)
    plant = MujocoArm(arm)
    max_position_error = 0.0
    max_orientation_error = 0.0
    for q in configurations:
        expected = fk(arm, q)
        plant.reset(q)
        actual = plant.ee_pose
        position_error = float(
            np.linalg.norm(actual.translation - expected.translation)
        )
        orientation_error = float(
            np.linalg.norm(so3_log(actual.rotation @ expected.rotation.T))
        )
        max_position_error = max(max_position_error, position_error)
        max_orientation_error = max(max_orientation_error, orientation_error)
    return FKComparison(
        samples=len(configurations),
        max_position_error=max_position_error,
        max_orientation_error=max_orientation_error,
    )


def compare_jacobian_to_finite_difference(
    arm: SerialArm,
    count: int = JACOBIAN_SAMPLE_COUNT,
    seed: int = JACOBIAN_SAMPLE_SEED,
    step: float = JACOBIAN_STEP,
) -> JacobianComparison:
    """Compare the geometric Jacobian with central finite differences."""

    try:
        h = float(step)
    except (TypeError, ValueError) as exc:
        raise ValueError("step must be a positive finite number") from exc
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError("step must be a positive finite number")
    configurations = sample_configurations(arm, count, seed)
    max_error = 0.0
    for q in configurations:
        analytic = geometric_jacobian(arm, q)
        for index in range(arm.n):
            plus_q = q.copy()
            minus_q = q.copy()
            plus_q[index] += h
            minus_q[index] -= h
            plus = fk(arm, plus_q)
            minus = fk(arm, minus_q)
            numeric = np.empty(6)
            numeric[:3] = (plus.translation - minus.translation) / (2.0 * h)
            numeric[3:] = so3_log(plus.rotation @ minus.rotation.T) / (2.0 * h)
            max_error = max(
                max_error,
                float(np.max(np.abs(analytic[:, index] - numeric))),
            )
    return JacobianComparison(samples=len(configurations), max_absolute_error=max_error)


def benchmark_fk(
    arm: SerialArm,
    count: int = FK_SAMPLE_COUNT,
    seed: int = FK_SAMPLE_SEED,
) -> FKPerformance:
    """Measure wall-clock time for own FK on one fixed sample set."""

    configurations = sample_configurations(arm, count, seed)
    warmup = min(100, len(configurations))
    for q in configurations[:warmup]:
        fk(arm, q)
    started = time.perf_counter()
    for q in configurations:
        fk(arm, q)
    elapsed = time.perf_counter() - started
    return FKPerformance(
        samples=len(configurations),
        elapsed_seconds=elapsed,
        configurations_per_second=len(configurations) / elapsed,
    )


def compare_gravity_to_mujoco(
    arm: SerialArm,
    count: int = GRAVITY_SAMPLE_COUNT,
    seed: int = GRAVITY_SAMPLE_SEED,
) -> GravityComparison:
    """Compare static hold torques with MuJoCo's zero-velocity ``qfrc_bias``."""

    configurations = sample_configurations(arm, count, seed)
    plant = MujocoArm(arm)
    max_error = 0.0
    for q in configurations:
        plant.reset(q)
        expected = plant.bias_torque
        actual = gravity_compensation(arm, q)
        max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    return GravityComparison(samples=len(configurations), max_absolute_error=max_error)


def benchmark_ik(
    arm: SerialArm,
    count: int = IK_TARGET_COUNT,
    target_seed: int = IK_TARGET_SEED,
) -> IKBenchmark:
    """Solve fixed-seed reachable poses from independent random initial guesses."""

    samples = _positive_count(count)
    lower = arm.lower
    upper = arm.upper
    span = upper - lower
    target_rng = np.random.default_rng(target_seed)
    targets: list = []
    while len(targets) < samples:
        candidate = target_rng.uniform(
            lower + IK_TARGET_MARGIN_FRACTION * span,
            upper - IK_TARGET_MARGIN_FRACTION * span,
        )
        singular_values = np.linalg.svd(
            geometric_jacobian(arm, candidate), compute_uv=False
        )
        if singular_values[-1] < IK_TARGET_SIGMA_MIN:
            continue
        targets.append(fk(arm, candidate))

    starts = np.random.default_rng(IK_SOLVER_SEED).uniform(
        lower, upper, size=(samples, arm.n)
    )
    started = time.perf_counter()
    successes = 0
    strict_converged = 0
    max_position = 0.0
    max_orientation = 0.0
    failed: list[int] = []
    for index, (target, initial) in enumerate(zip(targets, starts)):
        result = solve_ik(
            arm,
            target,
            initial,
            max_iters=IK_SOLVER_MAX_ITERATIONS,
            restarts=IK_SOLVER_RESTARTS,
            seed=IK_SOLVER_SEED + index,
        )
        success = (
            result.position_error <= IK_POSITION_TOLERANCE
            and result.orientation_error <= IK_ORIENTATION_TOLERANCE
        )
        if success:
            successes += 1
            max_position = max(max_position, result.position_error)
            max_orientation = max(max_orientation, result.orientation_error)
        else:
            failed.append(index)
        strict_converged += int(result.success)
    elapsed = time.perf_counter() - started
    return IKBenchmark(
        samples=samples,
        successes=successes,
        success_rate=successes / samples,
        max_success_position_error=max_position,
        max_success_orientation_error=max_orientation,
        strict_converged=strict_converged,
        failed_targets=tuple(failed),
        elapsed_seconds=elapsed,
    )


def simulate_tracking(
    arm: SerialArm,
    controller_config: ImpedanceConfig,
    duration: float = TRACKING_DURATION,
) -> TrackingResult:
    """Track a straight minimum-jerk reference in torque-controlled MuJoCo."""

    try:
        duration_value = float(duration)
    except (TypeError, ValueError) as exc:
        raise ValueError("duration must be a positive finite number") from exc
    if not math.isfinite(duration_value) or duration_value <= 0.0:
        raise ValueError("duration must be a positive finite number")
    if arm.tracking_goal_q is None:
        raise ValueError("the arm configuration needs validation.tracking_goal_q")

    plant = MujocoArm(arm)
    if not math.isclose(
        float(plant.model.opt.timestep), TRACKING_DT, rel_tol=0.0, abs_tol=1e-12
    ):
        raise RuntimeError("MuJoCo timestep must match the 1 ms control period")
    start_pose = fk(arm, arm.home)
    goal_pose = fk(arm, arm.tracking_goal_q)
    trajectory = plan_cartesian_line(
        start_pose, goal_pose, duration_value, TRACKING_DT, profile="min_jerk"
    )
    controller = CartesianImpedanceController(arm, controller_config)
    plant.reset(arm.home)
    started = time.perf_counter()
    position_errors = np.empty(len(trajectory.time))
    orientation_errors = np.empty(len(trajectory.time))
    saturated_steps = 0

    for index in range(len(trajectory.time)):
        reference_pose = SE3(
            trajectory.rotations[index], trajectory.positions[index]
        )
        reference = CartesianReference(
            pose=reference_pose,
            linear_velocity=trajectory.linear_velocities[index],
            angular_velocity=trajectory.angular_velocities[index],
        )
        measured = plant.ee_pose
        position_errors[index] = np.linalg.norm(
            measured.translation - trajectory.positions[index]
        )
        orientation_errors[index] = np.linalg.norm(
            so3_log(trajectory.rotations[index] @ measured.rotation.T)
        )
        output = controller.compute(plant.q, plant.qd, reference)
        saturated_steps += int(output.saturated)
        plant.set_torque(output.torque)
        if index + 1 < len(trajectory.time):
            plant.step()

    elapsed = time.perf_counter() - started
    return TrackingResult(
        samples=len(trajectory.time),
        rmse_position=float(np.sqrt(np.mean(position_errors**2))),
        max_position_error=float(np.max(position_errors)),
        rmse_orientation=float(np.sqrt(np.mean(orientation_errors**2))),
        max_orientation_error=float(np.max(orientation_errors)),
        saturated_steps=saturated_steps,
        elapsed_seconds=elapsed,
    )
