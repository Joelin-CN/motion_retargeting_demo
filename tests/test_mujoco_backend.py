from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_allclose

from armcontrol.kinematics import fk
from armcontrol.math3d import SE3, quat_to_rotmat
from armcontrol.model import SerialArm
from armcontrol.mujoco_backend import MujocoArm, build_mjcf

ROOT = Path(__file__).resolve().parents[1]


def load_arm(name):
    return SerialArm.from_json(ROOT / "configs" / "robots" / f"{name}.json")


def name_id(kind, name, model):
    identifier = mujoco.mj_name2id(model, kind, name)
    assert identifier >= 0, f"missing {name}"
    return identifier


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_generated_mjcf_structure_matches_robot_configuration(name):
    arm = load_arm(name)
    model = mujoco.MjModel.from_xml_string(build_mjcf(arm))

    assert model.nq == arm.n
    assert model.nv == arm.n
    assert model.nu == arm.n
    assert model.njnt == arm.n
    assert_allclose(model.opt.gravity, [0.0, 0.0, -9.81])
    assert model.opt.timestep == pytest.approx(0.001)

    for index, joint in enumerate(arm.joints):
        joint_id = name_id(mujoco.mjtObj.mjOBJ_JOINT, joint.name, model)
        assert model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_HINGE
        assert model.jnt_qposadr[joint_id] == index
        assert_allclose(model.jnt_axis[joint_id], joint.axis, atol=1e-15)
        assert model.jnt_limited[joint_id] == 1
        assert_allclose(model.jnt_range[joint_id], [joint.lower, joint.upper], atol=1e-14)

        body_id = name_id(mujoco.mjtObj.mjOBJ_BODY, joint.link.name, model)
        assert model.body_mass[body_id] == pytest.approx(joint.link.mass)
        assert_allclose(model.body_ipos[body_id], joint.link.com, atol=1e-15)
        assert_allclose(model.body_inertia[body_id], joint.link.inertia_diag, atol=1e-15)

        actuator_id = name_id(
            mujoco.mjtObj.mjOBJ_ACTUATOR, f"{joint.name}_motor", model
        )
        assert model.actuator_ctrllimited[actuator_id] == 1
        assert_allclose(
            model.actuator_ctrlrange[actuator_id],
            [-joint.torque_limit, joint.torque_limit],
            atol=1e-14,
        )

    site_id = name_id(mujoco.mjtObj.mjOBJ_SITE, arm.end_effector_name, model)
    assert_allclose(model.site_pos[site_id], arm.end_effector.translation, atol=1e-15)
    assert_allclose(
        quat_to_rotmat(model.site_quat[site_id]),
        arm.end_effector.rotation,
        atol=1e-12,
    )

    assert np.all(model.geom_contype == 0)
    assert np.all(model.geom_conaffinity == 0)


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_committed_mjcf_matches_generator(name):
    arm = load_arm(name)
    path = ROOT / "assets" / "robots" / f"{name}.xml"

    assert path.is_file()
    assert path.read_text(encoding="utf-8") == build_mjcf(arm)


@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_mujoco_adapter_state_and_kinematics_match(name):
    arm = load_arm(name)
    plant = MujocoArm(arm)
    q = np.clip(arm.home + 0.07, arm.lower, arm.upper)
    qd = np.linspace(-0.2, 0.2, arm.n)

    plant.reset(q, qd)

    assert_allclose(plant.q, q, atol=1e-14)
    assert_allclose(plant.qd, qd, atol=1e-14)
    expected = fk(arm, q)
    measured = plant.ee_pose
    assert isinstance(measured, SE3)
    assert_allclose(measured.translation, expected.translation, atol=1e-11)
    assert_allclose(measured.rotation, expected.rotation, atol=1e-11)
    assert plant.bias_torque.shape == (arm.n,)
    assert np.all(np.isfinite(plant.bias_torque))
    assert plant.site_name == arm.end_effector_name

    plant.reset(arm.home)
    assert_allclose(plant.q, arm.home, atol=1e-14)
    assert_allclose(plant.qd, np.zeros(arm.n), atol=1e-15)


def test_mujoco_adapter_rejects_bad_state_and_torque():
    arm = load_arm("arm6")
    plant = MujocoArm(arm)

    with pytest.raises(ValueError):
        plant.reset(np.zeros(arm.n - 1))
    with pytest.raises(ValueError):
        plant.reset(arm.home, np.zeros(arm.n - 1))
    with pytest.raises(ValueError):
        plant.reset(np.full(arm.n, np.nan))
    with pytest.raises(ValueError):
        plant.reset(arm.home, np.full(arm.n, np.inf))
    with pytest.raises(ValueError):
        plant.set_torque(np.zeros(arm.n - 1))
    with pytest.raises(ValueError):
        plant.set_torque(np.full(arm.n, np.nan))


def test_mujoco_adapter_step_advances_simulation():
    arm = load_arm("arm6")
    plant = MujocoArm(arm)

    plant.reset(arm.home)
    plant.set_torque(np.zeros(arm.n))
    plant.step()

    assert plant.time == pytest.approx(plant.model.opt.timestep)
    assert np.all(np.isfinite(plant.q))
    assert np.all(np.isfinite(plant.qd))
