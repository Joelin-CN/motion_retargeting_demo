"""Fixed-seed acceptance checks and performance measurements."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .kinematics import fk, geometric_jacobian
from .math3d import so3_log
from .model import SerialArm
from .mujoco_backend import MujocoArm

__all__ = [
    "FKComparison",
    "FKPerformance",
    "FK_PERFORMANCE_BUDGET",
    "FK_POSITION_TOLERANCE",
    "FK_SAMPLE_COUNT",
    "FK_SAMPLE_SEED",
    "JACOBIAN_SAMPLE_COUNT",
    "JACOBIAN_SAMPLE_SEED",
    "JACOBIAN_STEP",
    "JACOBIAN_TOLERANCE",
    "JacobianComparison",
    "benchmark_fk",
    "compare_fk_to_mujoco",
    "compare_jacobian_to_finite_difference",
    "sample_configurations",
]

FK_SAMPLE_COUNT = 10_000
FK_SAMPLE_SEED = 1001
FK_POSITION_TOLERANCE = 0.1e-3
JACOBIAN_SAMPLE_COUNT = 1_000
JACOBIAN_SAMPLE_SEED = 1002
JACOBIAN_STEP = 1e-6
JACOBIAN_TOLERANCE = 1e-5
FK_PERFORMANCE_BUDGET = 10.0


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
