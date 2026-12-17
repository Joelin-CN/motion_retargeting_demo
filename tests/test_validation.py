from pathlib import Path

import numpy as np
import pytest

from armcontrol.model import SerialArm
from armcontrol.validation import (
    FK_PERFORMANCE_BUDGET,
    FK_POSITION_TOLERANCE,
    FK_SAMPLE_COUNT,
    FK_SAMPLE_SEED,
    GRAVITY_SAMPLE_COUNT,
    GRAVITY_SAMPLE_SEED,
    GRAVITY_TORQUE_TOLERANCE,
    IK_ORIENTATION_TOLERANCE,
    IK_POSITION_TOLERANCE,
    IK_SOLVER_MAX_ITERATIONS,
    IK_SOLVER_RESTARTS,
    IK_SOLVER_SEED,
    IK_SUCCESS_THRESHOLD,
    IK_TARGET_COUNT,
    IK_TARGET_MARGIN_FRACTION,
    IK_TARGET_SEED,
    IK_TARGET_SIGMA_MIN,
    TRACKING_DURATION,
    TRACKING_DT,
    TRACKING_RMSE_TOLERANCE,
    TRACKING_SAMPLES,
    JACOBIAN_SAMPLE_COUNT,
    JACOBIAN_SAMPLE_SEED,
    JACOBIAN_STEP,
    JACOBIAN_TOLERANCE,
    sample_configurations,
)

ROOT = Path(__file__).resolve().parents[1]


def load_arm(name):
    return SerialArm.from_json(ROOT / "configs" / "robots" / f"{name}.json")


def test_acceptance_constants_match_protocol():
    assert FK_SAMPLE_COUNT == 10_000
    assert FK_SAMPLE_SEED == 1001
    assert FK_POSITION_TOLERANCE == 0.1e-3
    assert JACOBIAN_SAMPLE_COUNT == 1_000
    assert JACOBIAN_SAMPLE_SEED == 1002
    assert JACOBIAN_STEP == 1e-6
    assert JACOBIAN_TOLERANCE == 1e-5
    assert FK_PERFORMANCE_BUDGET == 10.0
    assert GRAVITY_SAMPLE_COUNT == 1_000
    assert GRAVITY_SAMPLE_SEED == 1004
    assert GRAVITY_TORQUE_TOLERANCE == 1e-5
    assert IK_TARGET_COUNT == 300
    assert IK_TARGET_SEED == 1003
    assert IK_TARGET_MARGIN_FRACTION == 0.1
    assert IK_TARGET_SIGMA_MIN == 0.02
    assert IK_POSITION_TOLERANCE == 1e-3
    assert IK_ORIENTATION_TOLERANCE == 1e-2
    assert IK_SUCCESS_THRESHOLD == 0.95
    assert IK_SOLVER_SEED == 3003
    assert IK_SOLVER_RESTARTS == 31
    assert IK_SOLVER_MAX_ITERATIONS == 200
    assert TRACKING_DURATION == 2.0
    assert TRACKING_DT == 0.001
    assert TRACKING_SAMPLES == 2_001
    assert TRACKING_RMSE_TOLERANCE == 5e-3


def test_sample_configurations_is_deterministic_and_respects_limits():
    arm = load_arm("arm7")
    first = sample_configurations(arm, 25, seed=71)
    second = sample_configurations(arm, 25, seed=71)
    other = sample_configurations(arm, 25, seed=72)

    assert first.shape == (25, arm.n)
    assert first.flags.writeable is False
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)
    assert np.all(first >= arm.lower)
    assert np.all(first <= arm.upper)

    inset = sample_configurations(arm, 25, seed=71, margin_fraction=0.2)
    span = arm.upper - arm.lower
    assert np.all(inset >= arm.lower + 0.2 * span)
    assert np.all(inset <= arm.upper - 0.2 * span)


@pytest.mark.parametrize("count", [0, -1])
def test_sample_configurations_rejects_nonpositive_count(count):
    arm = load_arm("arm6")
    with pytest.raises(ValueError):
        sample_configurations(arm, count, seed=1)


@pytest.mark.parametrize("margin", [-0.1, 0.5, 1.0])
def test_sample_configurations_rejects_invalid_margin(margin):
    arm = load_arm("arm6")
    with pytest.raises(ValueError):
        sample_configurations(arm, 10, seed=1, margin_fraction=margin)
