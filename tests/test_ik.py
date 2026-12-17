from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from armcontrol.ik import IKResult, solve_ik
from armcontrol.kinematics import fk, singularity_report
from armcontrol.math3d import SE3, so3_log
from armcontrol.model import SerialArm

ROOT = Path(__file__).resolve().parents[1]


def load_arm(name):
    return SerialArm.from_json(ROOT / "configs" / "robots" / f"{name}.json")


def pose_error(target, pose):
    position = float(np.linalg.norm(target.translation - pose.translation))
    orientation = float(np.linalg.norm(so3_log(target.rotation @ pose.rotation.T)))
    return position, orientation


def sample_target(arm, rng):
    span = arm.upper - arm.lower
    while True:
        q = rng.uniform(arm.lower + 0.1 * span, arm.upper - 0.1 * span)
        if singularity_report(arm, q, threshold=0.02).sigma_min >= 0.02:
            return q


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_solves_reachable_targets_from_independent_initial_guesses(name):
    arm = load_arm(name)
    rng = np.random.default_rng(501)
    span = arm.upper - arm.lower

    for index in range(3):
        target_q = sample_target(arm, rng)
        target = fk(arm, target_q)
        initial_q = rng.uniform(
            arm.lower + 0.1 * span, arm.upper - 0.1 * span
        )

        result = solve_ik(arm, target, initial_q, restarts=3, seed=100 + index)

        assert isinstance(result, IKResult)
        assert result.success
        assert result.position_error <= 1e-4
        assert result.orientation_error <= 1e-3
        assert result.q.flags.writeable is False
        assert np.all(result.q >= arm.lower)
        assert np.all(result.q <= arm.upper)
        actual_position, actual_orientation = pose_error(target, fk(arm, result.q))
        assert result.position_error == pytest.approx(actual_position, abs=1e-12)
        assert result.orientation_error == pytest.approx(actual_orientation, abs=1e-12)
        assert 1 <= result.attempts <= 4


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_home_pose_solves_without_iterations(name):
    arm = load_arm(name)

    result = solve_ik(arm, fk(arm, arm.home))

    assert result.success
    assert result.iterations == 0
    assert result.attempts == 1
    assert_allclose(result.q, arm.home, atol=1e-12)
    assert result.position_error <= 1e-12
    assert result.orientation_error <= 1e-12


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_failure_is_reported_for_unreachable_pose(name):
    arm = load_arm(name)
    target = SE3(fk(arm, arm.home).rotation, [10.0, -10.0, 10.0])

    result = solve_ik(
        arm,
        target,
        arm.home,
        max_iters=40,
        position_tolerance=1e-4,
        orientation_tolerance=1e-3,
        restarts=0,
        seed=3,
    )

    assert not result.success
    assert result.attempts == 1
    assert result.iterations <= 40
    assert np.all(np.isfinite(result.q))
    assert np.all(result.q >= arm.lower)
    assert np.all(result.q <= arm.upper)
    assert result.position_error > 1e-4
    actual_position, actual_orientation = pose_error(target, fk(arm, result.q))
    assert result.position_error == pytest.approx(actual_position, abs=1e-12)
    assert result.orientation_error == pytest.approx(actual_orientation, abs=1e-12)


def test_restarts_are_deterministic_for_a_fixed_seed():
    arm = load_arm("arm7")
    target = SE3(fk(arm, arm.home).rotation, [10.0, -10.0, 10.0])

    first = solve_ik(arm, target, arm.home, max_iters=25, restarts=2, seed=17)
    second = solve_ik(arm, target, arm.home, max_iters=25, restarts=2, seed=17)

    assert not first.success
    assert first.attempts == 3
    assert second.attempts == 3
    assert np.array_equal(first.q, second.q)
    assert first.position_error == second.position_error
    assert first.orientation_error == second.orientation_error
    assert first.iterations == second.iterations


def test_singular_initial_configuration_stays_finite():
    arm = load_arm("arm6")
    target = fk(arm, arm.home)

    result = solve_ik(arm, target, np.zeros(arm.n), max_iters=60, restarts=0)

    assert result.iterations <= 60
    assert result.q.shape == (arm.n,)
    assert np.all(np.isfinite(result.q))
    assert np.all(np.isfinite(result.position_error))
    assert np.all(np.isfinite(result.orientation_error))
    assert np.all(result.q >= arm.lower)
    assert np.all(result.q <= arm.upper)


def test_solver_rejects_invalid_targets_and_options():
    arm = load_arm("arm6")
    target = fk(arm, arm.home)
    outside = arm.home.copy()
    outside[0] = arm.upper[0] + 0.1

    with pytest.raises(ValueError):
        solve_ik(arm, target.to_matrix())
    with pytest.raises(ValueError):
        solve_ik(arm, target, np.zeros(arm.n - 1))
    with pytest.raises(ValueError):
        solve_ik(arm, target, np.full(arm.n, np.nan))
    with pytest.raises(ValueError):
        solve_ik(arm, target, outside)
    with pytest.raises(ValueError):
        solve_ik(arm, target, restarts=-1)
    with pytest.raises(ValueError):
        solve_ik(arm, target, max_iters=0)
    with pytest.raises(ValueError):
        solve_ik(arm, target, position_tolerance=0.0)
    with pytest.raises(ValueError):
        solve_ik(arm, target, orientation_tolerance=-1.0)
    with pytest.raises(ValueError):
        solve_ik(arm, target, damping=-0.1)
    with pytest.raises(ValueError):
        solve_ik(arm, target, max_step=0.0)
    with pytest.raises(ValueError):
        solve_ik(arm, target, max_damping=-0.1)
