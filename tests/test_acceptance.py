from pathlib import Path

import numpy as np
import pytest

from armcontrol.control import load_impedance_configs
from armcontrol.model import SerialArm
from armcontrol.validation import (
    FK_POSITION_TOLERANCE,
    FK_SAMPLE_COUNT,
    FK_SAMPLE_SEED,
    GRAVITY_SAMPLE_COUNT,
    GRAVITY_SAMPLE_SEED,
    GRAVITY_TORQUE_TOLERANCE,
    IK_ORIENTATION_TOLERANCE,
    IK_POSITION_TOLERANCE,
    IK_SUCCESS_THRESHOLD,
    IK_TARGET_COUNT,
    IK_TARGET_SEED,
    JACOBIAN_SAMPLE_COUNT,
    JACOBIAN_SAMPLE_SEED,
    JACOBIAN_STEP,
    JACOBIAN_TOLERANCE,
    TRACKING_DURATION,
    TRACKING_RMSE_TOLERANCE,
    TRACKING_SAMPLES,
    compare_fk_to_mujoco,
    compare_gravity_to_mujoco,
    compare_jacobian_to_finite_difference,
    benchmark_ik,
    simulate_tracking,
)

ROOT = Path(__file__).resolve().parents[1]


def load_arm(name):
    return SerialArm.from_json(ROOT / "configs" / "robots" / f"{name}.json")


@pytest.mark.acceptance
@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_fk_acceptance_against_mujoco(name):
    result = compare_fk_to_mujoco(
        load_arm(name), count=FK_SAMPLE_COUNT, seed=FK_SAMPLE_SEED
    )

    assert result.samples == FK_SAMPLE_COUNT
    assert result.max_position_error < FK_POSITION_TOLERANCE
    assert np.isfinite(result.max_orientation_error)


@pytest.mark.acceptance
@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_jacobian_acceptance_against_finite_differences(name):
    result = compare_jacobian_to_finite_difference(
        load_arm(name),
        count=JACOBIAN_SAMPLE_COUNT,
        seed=JACOBIAN_SAMPLE_SEED,
        step=JACOBIAN_STEP,
    )

    assert result.samples == JACOBIAN_SAMPLE_COUNT
    assert result.max_absolute_error < JACOBIAN_TOLERANCE


@pytest.mark.acceptance
@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_ik_acceptance_on_reachable_targets(name):
    result = benchmark_ik(
        load_arm(name), count=IK_TARGET_COUNT, target_seed=IK_TARGET_SEED
    )

    assert result.samples == IK_TARGET_COUNT
    assert result.success_rate > IK_SUCCESS_THRESHOLD
    assert result.max_success_position_error <= IK_POSITION_TOLERANCE
    assert result.max_success_orientation_error <= IK_ORIENTATION_TOLERANCE


@pytest.mark.acceptance
@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_gravity_acceptance_against_mujoco(name):
    result = compare_gravity_to_mujoco(
        load_arm(name), count=GRAVITY_SAMPLE_COUNT, seed=GRAVITY_SAMPLE_SEED
    )

    assert result.samples == GRAVITY_SAMPLE_COUNT
    assert result.max_absolute_error < GRAVITY_TORQUE_TOLERANCE


@pytest.mark.acceptance
@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_tracking_acceptance_in_mujoco(name):
    arm = load_arm(name)
    config = load_impedance_configs(
        ROOT / "configs" / "control" / "impedance.json"
    )[name]

    result = simulate_tracking(arm, config, duration=TRACKING_DURATION)

    assert result.samples == TRACKING_SAMPLES
    assert result.rmse_position < TRACKING_RMSE_TOLERANCE
