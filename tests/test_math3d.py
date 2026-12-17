import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from armcontrol.math3d import (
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

TAIT_BRYAN = ["xyz", "xzy", "yxz", "yzx", "zxy", "zyx"]
PROPER_EULER = ["xyx", "xzx", "yxy", "yzy", "zxz", "zyz"]
INTRINSIC = [s.upper() for s in TAIT_BRYAN + PROPER_EULER]
ALL_SEQUENCES = TAIT_BRYAN + PROPER_EULER + INTRINSIC


def rotation_about(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def gimbal_middles(sequence):
    return (math.pi / 2, -math.pi / 2) if sequence in TAIT_BRYAN + [s.upper() for s in TAIT_BRYAN] else (0.0, math.pi)


@pytest.mark.parametrize("sequence", ALL_SEQUENCES)
def test_euler_to_rotmat_matches_scipy(sequence):
    angles = np.array([0.31, -0.42, 0.53])
    expected = Rotation.from_euler(sequence, angles).as_matrix()
    assert_allclose(euler_to_rotmat(angles, sequence), expected, atol=1e-12)


@pytest.mark.parametrize("sequence", ALL_SEQUENCES)
def test_rotmat_to_euler_roundtrip(sequence):
    rng = np.random.default_rng(11)
    for _ in range(20):
        angles = rng.uniform(-1.1, 1.1, size=3)
        matrix = euler_to_rotmat(angles, sequence)
        recovered = rotmat_to_euler(matrix, sequence)
        assert recovered.shape == (3,)
        assert_allclose(euler_to_rotmat(recovered, sequence), matrix, atol=1e-11)


@pytest.mark.parametrize("sequence", ALL_SEQUENCES)
def test_gimbal_lock_uses_zero_third_angle(sequence):
    middles = gimbal_middles(sequence)
    for value in middles:
        angles = np.array([0.37, value, -0.52])
        matrix = euler_to_rotmat(angles, sequence)
        recovered = rotmat_to_euler(matrix, sequence)
        assert abs(recovered[2]) < 1e-12
        assert_allclose(euler_to_rotmat(recovered, sequence), matrix, atol=1e-9)


def test_euler_known_values():
    assert_allclose(euler_to_rotmat([0, 0, 0], "xyz"), np.eye(3), atol=1e-15)
    assert_allclose(euler_to_rotmat([math.pi / 2, 0, 0], "ZYX"), rotation_about("z", math.pi / 2))
    assert_allclose(euler_to_rotmat([math.pi / 2, 0, 0], "xyz"), rotation_about("x", math.pi / 2))


def test_euler_degrees_roundtrip():
    degrees = np.array([30.0, -45.0, 120.0])
    matrix = euler_to_rotmat(degrees, "ZYX", degrees=True)
    recovered = rotmat_to_euler(matrix, "ZYX", degrees=True)
    assert_allclose(recovered, degrees, atol=1e-10)
    assert_allclose(euler_to_rotmat(recovered, "ZYX", degrees=True), matrix, atol=1e-12)


@pytest.mark.parametrize("bad_sequence", ["", "xy", "xyzz", "xxy", "xyy", "xxx", "xYz", "abc", "XYZ "])
def test_invalid_euler_sequence_raises(bad_sequence):
    with pytest.raises(ValueError):
        euler_to_rotmat([0.1, 0.2, 0.3], bad_sequence)
    with pytest.raises(ValueError):
        rotmat_to_euler(np.eye(3), bad_sequence)


def test_euler_rejects_bad_shape_and_nonfinite_angles():
    with pytest.raises(ValueError):
        euler_to_rotmat([0.1, 0.2], "xyz")
    with pytest.raises(ValueError):
        euler_to_rotmat([0.1, np.nan, 0.2], "xyz")
    with pytest.raises(ValueError):
        rotmat_to_euler(np.eye(3), "xyz", degrees="yes")


def test_quat_to_rotmat_matches_scipy():
    rng = np.random.default_rng(21)
    for _ in range(50):
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        # Our order is wxyz; SciPy expects xyzw.
        expected = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        assert_allclose(quat_to_rotmat(quat), expected, atol=1e-12)


def test_quat_to_rotmat_normalizes_input():
    quat = np.array([0.5, 0.5, 0.5, 0.5])
    assert_allclose(quat_to_rotmat(3.0 * quat), quat_to_rotmat(quat), atol=1e-12)
    assert_allclose(quat_normalize([2.0, 0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0])


def test_quat_to_rotmat_known_rotation_and_double_cover():
    quat = np.array([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)])
    expected = rotation_about("z", math.pi / 2)
    assert_allclose(quat_to_rotmat(quat), expected, atol=1e-15)
    assert_allclose(quat_to_rotmat(-quat), expected, atol=1e-15)


def test_rotmat_to_quat_matches_scipy_and_is_canonical():
    rng = np.random.default_rng(22)
    rotations = Rotation.random(100, random_state=rng).as_matrix()
    for matrix in rotations:
        quat = rotmat_to_quat(matrix)
        assert quat.shape == (4,)
        assert quat[0] >= 0.0
        assert_allclose(np.linalg.norm(quat), 1.0, atol=1e-12)
        assert_allclose(quat_to_rotmat(quat), matrix, atol=1e-10)


def test_quat_roundtrip_from_scipy_quaternions():
    rng = np.random.default_rng(23)
    for _ in range(100):
        w, x, y, z = rng.normal(size=4)
        quat = np.array([w, x, y, z])
        quat /= np.linalg.norm(quat)
        recovered = rotmat_to_quat(quat_to_rotmat(quat))
        assert_allclose(quat_to_rotmat(recovered), quat_to_rotmat(quat), atol=1e-12)


def test_quat_multiply_composes_rotations():
    q1 = np.array([0.9, 0.1, -0.2, 0.3])
    q2 = np.array([0.7, -0.2, 0.4, 0.1])
    q1 = quat_normalize(q1)
    q2 = quat_normalize(q2)
    composed = quat_multiply(q1, q2)
    assert_allclose(quat_to_rotmat(composed), quat_to_rotmat(q1) @ quat_to_rotmat(q2), atol=1e-12)
    assert_allclose(np.linalg.norm(composed), 1.0, atol=1e-12)


def test_quat_slerp_follows_shortest_path():
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q1 = np.array([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)])
    midpoint = quat_slerp(q0, q1, 0.5)
    expected = np.array([math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8)])
    assert_allclose(quat_to_rotmat(midpoint), quat_to_rotmat(expected), atol=1e-12)
    assert_allclose(quat_to_rotmat(quat_slerp(q0, -q1, 0.5)), quat_to_rotmat(expected), atol=1e-12)
    assert_allclose(quat_to_rotmat(quat_slerp(q0, q1, 0.0)), np.eye(3), atol=1e-12)
    assert_allclose(quat_to_rotmat(quat_slerp(q0, q1, 1.0)), quat_to_rotmat(q1), atol=1e-12)


@pytest.mark.parametrize("t", [-0.01, 1.01, math.nan])
def test_quat_slerp_rejects_invalid_t(t):
    with pytest.raises(ValueError):
        quat_slerp([1, 0, 0, 0], [1, 0, 0, 0], t)


def test_quat_slerp_identical_rotations():
    quat = quat_normalize([0.5, -0.5, 0.5, 0.5])
    assert_allclose(quat_to_rotmat(quat_slerp(quat, -quat, 0.3)), quat_to_rotmat(quat), atol=1e-12)


@pytest.mark.parametrize(
    "bad_quat",
    [
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, np.nan, 0.0, 0.0],
        ["a", "b", "c", "d"],
    ],
)
def test_invalid_quaternions_raise(bad_quat):
    with pytest.raises(ValueError):
        quat_to_rotmat(bad_quat)
    if len(bad_quat) == 4:
        with pytest.raises(ValueError):
            quat_normalize(bad_quat)


def test_invalid_rotation_matrices_raise():
    with pytest.raises(ValueError):
        rotmat_to_quat(np.eye(2))
    with pytest.raises(ValueError):
        rotmat_to_quat(np.eye(3) + np.array([[0.0, 0.1, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError):
        rotmat_to_quat(np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(ValueError):
        rotmat_to_quat(np.full((3, 3), np.nan))


def test_skew_is_cross_product_operator():
    v = np.array([0.3, -0.4, 1.2])
    w = np.array([-0.5, 0.7, 0.2])
    assert_allclose(skew(v) @ w, np.cross(v, w), atol=1e-15)
    assert_allclose(skew(v), -skew(v).T, atol=1e-15)
    with pytest.raises(ValueError):
        skew([1.0, 2.0])


@pytest.mark.parametrize(
    "rotvec",
    [
        [0.0, 0.0, 0.0],
        [1e-9, -2e-9, 3e-9],
        [0.2, -0.4, 0.7],
        [math.pi - 1e-5, 0.0, 0.0],
    ],
)
def test_so3_exp_matches_scipy(rotvec):
    assert_allclose(so3_exp(rotvec), Rotation.from_rotvec(rotvec).as_matrix(), atol=1e-12)


def test_so3_log_and_exp_roundtrip():
    rng = np.random.default_rng(31)
    for _ in range(100):
        rotation = Rotation.random(random_state=rng)
        rotvec = rotation.as_rotvec()
        assert_allclose(so3_log(rotation.as_matrix()), rotvec, atol=1e-10)
        assert_allclose(so3_exp(so3_log(rotation.as_matrix())), rotation.as_matrix(), atol=1e-10)
    for _ in range(100):
        rotvec = rng.normal(size=3)
        rotvec *= rng.uniform(0.0, math.pi - 1e-3) / np.linalg.norm(rotvec)
        assert_allclose(so3_exp(rotvec), Rotation.from_rotvec(rotvec).as_matrix(), atol=1e-12)
        assert_allclose(so3_log(so3_exp(rotvec)), rotvec, atol=1e-9)


def test_so3_log_near_identity():
    assert_allclose(so3_log(np.eye(3)), np.zeros(3), atol=1e-15)
    assert_allclose(so3_log(Rotation.from_rotvec([1e-10, 0.0, 0.0]).as_matrix()), [1e-10, 0.0, 0.0], atol=1e-15)


def test_so3_rejects_bad_inputs():
    with pytest.raises(ValueError):
        so3_exp([1.0, 2.0])
    with pytest.raises(ValueError):
        so3_exp([1.0, np.inf, 2.0])
    with pytest.raises(ValueError):
        so3_log(np.eye(4))
    with pytest.raises(ValueError):
        so3_log(np.diag([1.0, 1.0, -1.0]))


def test_se3_composition_inverse_and_apply():
    rotation = rotation_about("z", 0.4)
    translation = np.array([1.0, -2.0, 0.5])
    pose = SE3(rotation, translation)
    point = np.array([0.2, 0.3, 0.4])

    assert_allclose(pose.apply(point), rotation @ point + translation, atol=1e-15)
    assert_allclose((pose.inverse() @ pose).to_matrix(), np.eye(4), atol=1e-14)
    assert_allclose((pose @ pose.inverse()).to_matrix(), np.eye(4), atol=1e-14)
    assert_allclose(pose.inverse().apply(pose.apply(point)), point, atol=1e-14)

    points = np.array([[0.1, 0.2, 0.3], [-0.4, 0.5, 0.6]])
    assert_allclose(pose.apply(points), (rotation @ points.T).T + translation, atol=1e-14)


def test_se3_matrix_roundtrip_and_identity():
    rng = np.random.default_rng(41)
    for _ in range(20):
        rotation = Rotation.random(random_state=rng).as_matrix()
        translation = rng.normal(size=3)
        pose = SE3(rotation, translation)
        assert_allclose(SE3.from_matrix(pose.to_matrix()).to_matrix(), pose.to_matrix(), atol=1e-12)
    identity = SE3.identity()
    assert_allclose(identity.to_matrix(), np.eye(4), atol=1e-15)
    assert_allclose(identity.apply([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0], atol=1e-15)


def test_se3_inputs_are_copied_and_read_only():
    rotation = np.eye(3)
    translation = np.array([1.0, 2.0, 3.0])
    pose = SE3(rotation, translation)
    rotation[0, 0] = 0.0
    translation[0] = 99.0
    assert_allclose(pose.rotation, np.eye(3), atol=1e-15)
    assert_allclose(pose.translation, [1.0, 2.0, 3.0], atol=1e-15)
    with pytest.raises(ValueError):
        pose.rotation[0, 0] = 2.0
    with pytest.raises(ValueError):
        pose.translation[0] = 2.0


def test_se3_rejects_bad_matrices_and_shapes():
    rotation = np.eye(3)
    with pytest.raises(ValueError):
        SE3(rotation, [1.0, 2.0])
    with pytest.raises(ValueError):
        SE3(np.eye(2), [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        SE3(np.diag([1.0, 1.0, -1.0]), [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        SE3.from_matrix(np.eye(3))
    bad = np.eye(4)
    bad[3, 0] = 0.1
    with pytest.raises(ValueError):
        SE3.from_matrix(bad)
    bad = np.eye(4)
    bad[0, 1] = 0.1
    with pytest.raises(ValueError):
        SE3.from_matrix(bad)
    with pytest.raises(ValueError):
        SE3.identity().apply([1.0, 2.0])
