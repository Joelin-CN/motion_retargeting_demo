"""Rotation and rigid-transform utilities.

Rotations are active, vectors are column vectors, and quaternions are stored
as ``[w, x, y, z]``. Euler sequences use uppercase letters for intrinsic
rotations and lowercase letters for extrinsic rotations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "SE3",
    "euler_to_rotmat",
    "quat_multiply",
    "quat_normalize",
    "quat_slerp",
    "quat_to_rotmat",
    "rotmat_to_euler",
    "rotmat_to_quat",
    "skew",
    "so3_exp",
    "so3_log",
]

_ATOL = 1e-8
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _as_float_array(value: ArrayLike, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite real numbers") from exc
    return array


def _as_vector(value: ArrayLike, length: int, name: str) -> np.ndarray:
    array = _as_float_array(value, name)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _as_rotation(value: ArrayLike, name: str = "rotation") -> np.ndarray:
    array = _as_float_array(value, name)
    if array.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if not np.allclose(array.T @ array, np.eye(3), atol=_ATOL, rtol=0.0):
        raise ValueError(f"{name} must be orthonormal")
    if not np.isclose(np.linalg.det(array), 1.0, atol=_ATOL, rtol=0.0):
        raise ValueError(f"{name} must be a proper rotation matrix (determinant +1)")
    return array


def _as_quat(value: ArrayLike, name: str = "quat") -> np.ndarray:
    vector = _as_vector(value, 4, name)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError(f"{name} must be nonzero")
    return vector / norm


def _check_degrees(degrees: bool) -> None:
    if not isinstance(degrees, (bool, np.bool_)):
        raise ValueError("degrees must be a boolean")


def _validate_sequence(sequence: str) -> tuple[str, bool]:
    if not isinstance(sequence, str) or len(sequence) != 3:
        raise ValueError("sequence must be a three-character string such as 'xyz' or 'ZYX'")
    if sequence.islower():
        intrinsic = False
        chars = sequence
    elif sequence.isupper():
        intrinsic = True
        chars = sequence.lower()
    else:
        raise ValueError("sequence must use either all uppercase or all lowercase letters")
    if any(char not in _AXIS_INDEX for char in chars):
        raise ValueError("sequence may contain only x, y and z")
    if chars[0] == chars[1] or chars[1] == chars[2]:
        raise ValueError("adjacent Euler axes must differ")
    return chars, intrinsic


def _axis_rotation(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_normalize(quat: ArrayLike) -> np.ndarray:
    """Return the unit quaternion with the same rotation as ``quat``."""

    return _as_quat(quat).copy()


def quat_to_rotmat(quat: ArrayLike) -> np.ndarray:
    """Convert a (not necessarily unit) quaternion ``[w, x, y, z]`` to a matrix."""

    w, x, y, z = _as_quat(quat)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def _canonical_quat(quat: np.ndarray) -> np.ndarray:
    if quat[0] < 0.0:
        return -quat
    if quat[0] == 0.0:
        for component in quat[1:]:
            if component < 0.0:
                return -quat
            if component > 0.0:
                break
    return quat


def _rotmat_to_quat_raw(matrix: np.ndarray) -> np.ndarray:
    trace = matrix[0, 0] + matrix[1, 1] + matrix[2, 2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        quat = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            ]
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        quat = np.array(
            [
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            ]
        )
    else:
        scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        quat = np.array(
            [
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            ]
        )
    quat = quat / np.linalg.norm(quat)
    return _canonical_quat(quat)


def rotmat_to_quat(matrix: ArrayLike) -> np.ndarray:
    """Convert a proper rotation matrix to a canonical unit quaternion."""

    return _rotmat_to_quat_raw(_as_rotation(matrix, "matrix")).copy()


def quat_multiply(left: ArrayLike, right: ArrayLike) -> np.ndarray:
    """Compose two quaternion rotations; the result applies ``right`` then ``left``."""

    w1, x1, y1, z1 = _as_quat(left, "left")
    w2, x2, y2, z2 = _as_quat(right, "right")
    return quat_normalize(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_slerp(start: ArrayLike, end: ArrayLike, t: float) -> np.ndarray:
    """Interpolate along the shortest rotation path between two quaternions."""

    try:
        fraction = float(t)
    except (TypeError, ValueError) as exc:
        raise ValueError("t must be a finite scalar in [0, 1]") from exc
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("t must be a finite scalar in [0, 1]")

    q0 = _as_quat(start, "start")
    q1 = _as_quat(end, "end")
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 1.0 - 1e-12:
        return quat_normalize((1.0 - fraction) * q0 + fraction * q1)
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    weight0 = math.sin((1.0 - fraction) * theta) / sin_theta
    weight1 = math.sin(fraction * theta) / sin_theta
    return quat_normalize(weight0 * q0 + weight1 * q1)


def euler_to_rotmat(
    angles: ArrayLike, sequence: str, *, degrees: bool = False
) -> np.ndarray:
    """Convert Euler angles to a rotation matrix.

    ``sequence`` uses the case convention documented by SciPy: uppercase is
    intrinsic, lowercase is extrinsic. All 24 proper/Tait-Bryan sequences are
    accepted.
    """

    _check_degrees(degrees)
    values = _as_vector(angles, 3, "angles")
    if degrees:
        values = np.deg2rad(values)
    chars, intrinsic = _validate_sequence(sequence)
    matrices = [_axis_rotation(axis, float(angle)) for axis, angle in zip(chars, values)]
    if intrinsic:
        return matrices[0] @ matrices[1] @ matrices[2]
    return matrices[2] @ matrices[1] @ matrices[0]


def _extract_xyz(matrix: np.ndarray, zero_first: bool) -> tuple[float, float, float]:
    cos_middle = math.hypot(matrix[0, 0], matrix[0, 1])
    middle = math.atan2(matrix[0, 2], cos_middle)
    if cos_middle < 1e-9:
        if zero_first:
            return 0.0, middle, math.atan2(matrix[1, 0], matrix[1, 1])
        first = math.atan2(matrix[1, 0], matrix[1, 1])
        if middle < 0.0:
            first = -first
        return first, middle, 0.0
    return (
        math.atan2(-matrix[1, 2], matrix[2, 2]),
        middle,
        math.atan2(-matrix[0, 1], matrix[0, 0]),
    )


def _extract_xyx(matrix: np.ndarray, zero_first: bool) -> tuple[float, float, float]:
    sin_middle = math.hypot(matrix[1, 0], matrix[2, 0])
    middle = math.atan2(sin_middle, matrix[0, 0])
    if sin_middle < 1e-9:
        if matrix[0, 0] > 0.0:
            angle = math.atan2(matrix[2, 1], matrix[1, 1])
            return (0.0, middle, angle) if zero_first else (angle, middle, 0.0)
        angle = math.atan2(-matrix[1, 2], matrix[1, 1]) if zero_first else math.atan2(matrix[1, 2], matrix[1, 1])
        return (0.0, middle, angle) if zero_first else (angle, middle, 0.0)
    return (
        math.atan2(matrix[1, 0], -matrix[2, 0]),
        middle,
        math.atan2(matrix[0, 1], matrix[0, 2]),
    )


def _mapping_matrix(axes: list[int], proper: bool) -> tuple[np.ndarray, float]:
    mapping = np.zeros((3, 3))
    mapping[axes[0], 0] = 1.0
    mapping[axes[1], 1] = 1.0
    third_axis = (3 - axes[0] - axes[1]) if proper else axes[2]
    mapping[third_axis, 2] = 1.0
    third_sign = 1.0
    if np.linalg.det(mapping) < 0.0:
        mapping[:, 2] *= -1.0
        third_sign = -1.0
    return mapping, third_sign


def _extract_intrinsic(
    matrix: np.ndarray, sequence: str, *, zero_first: bool
) -> np.ndarray:
    axes = [_AXIS_INDEX[char] for char in sequence]
    proper = axes[0] == axes[2]
    mapping, third_sign = _mapping_matrix(axes, proper)
    canonical = mapping.T @ matrix @ mapping
    if proper:
        first, middle, third = _extract_xyx(canonical, zero_first)
    else:
        first, middle, third = _extract_xyz(canonical, zero_first)
        third *= third_sign
    return np.array([first, middle, third])


def rotmat_to_euler(
    matrix: ArrayLike, sequence: str, *, degrees: bool = False
) -> np.ndarray:
    """Convert a rotation matrix to Euler angles.

    In a gimbal-lock configuration the third angle of the requested sequence
    is returned as zero.
    """

    _check_degrees(degrees)
    rotation = _as_rotation(matrix, "matrix")
    chars, intrinsic = _validate_sequence(sequence)
    if intrinsic:
        angles = _extract_intrinsic(rotation, chars, zero_first=False)
    else:
        reversed_angles = _extract_intrinsic(rotation, chars[::-1], zero_first=True)
        angles = reversed_angles[::-1]
    if degrees:
        angles = np.rad2deg(angles)
    return angles


def skew(vector: ArrayLike) -> np.ndarray:
    """Return the matrix representing cross product with ``vector``."""

    x, y, z = _as_vector(vector, 3, "vector")
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def so3_exp(rotvec: ArrayLike) -> np.ndarray:
    """Exponential map from a rotation vector to a rotation matrix."""

    vector = _as_vector(rotvec, 3, "rotvec")
    angle = float(np.linalg.norm(vector))
    generator = skew(vector)
    if angle < 1e-8:
        return np.eye(3) + generator + 0.5 * (generator @ generator)
    unit_generator = generator / angle
    return (
        np.eye(3)
        + math.sin(angle) * unit_generator
        + (1.0 - math.cos(angle)) * (unit_generator @ unit_generator)
    )


def so3_log(matrix: ArrayLike) -> np.ndarray:
    """Logarithm map from a rotation matrix to a rotation vector in [0, pi]."""

    rotation = _as_rotation(matrix, "matrix")
    quat = _rotmat_to_quat_raw(rotation)
    vector_norm = float(np.linalg.norm(quat[1:]))
    if vector_norm < 1e-15:
        return 2.0 * quat[1:]
    angle = 2.0 * math.atan2(vector_norm, quat[0])
    return (angle / vector_norm) * quat[1:]


@dataclass(frozen=True, slots=True)
class SE3:
    """An immutable rigid transform with active rotation and translation."""

    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        rotation = np.array(_as_rotation(self.rotation, "rotation"), copy=True)
        translation = np.array(_as_vector(self.translation, 3, "translation"), copy=True)
        rotation.setflags(write=False)
        translation.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)

    @classmethod
    def identity(cls) -> "SE3":
        return cls(np.eye(3), np.zeros(3))

    @classmethod
    def from_matrix(cls, matrix: ArrayLike) -> "SE3":
        array = _as_float_array(matrix, "matrix")
        if array.shape != (4, 4):
            raise ValueError(f"matrix must have shape (4, 4), got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError("matrix must contain only finite values")
        if not np.allclose(array[3], [0.0, 0.0, 0.0, 1.0], atol=_ATOL, rtol=0.0):
            raise ValueError("the last matrix row must be [0, 0, 0, 1]")
        return cls(array[:3, :3], array[:3, 3])

    def to_matrix(self) -> np.ndarray:
        matrix = np.eye(4)
        matrix[:3, :3] = self.rotation
        matrix[:3, 3] = self.translation
        return matrix

    def inverse(self) -> "SE3":
        rotation_transpose = self.rotation.T
        return SE3(rotation_transpose, -(rotation_transpose @ self.translation))

    def __matmul__(self, other: "SE3") -> "SE3":
        if not isinstance(other, SE3):
            return NotImplemented
        return SE3(
            self.rotation @ other.rotation,
            self.rotation @ other.translation + self.translation,
        )

    def apply(self, points: ArrayLike) -> np.ndarray:
        """Transform one point or an array of points with trailing dimension 3."""

        array = _as_float_array(points, "points")
        if array.ndim == 0 or array.shape[-1] != 3:
            raise ValueError("points must have trailing dimension 3")
        if not np.all(np.isfinite(array)):
            raise ValueError("points must contain only finite values")
        flat = array.reshape(-1, 3)
        transformed = flat @ self.rotation.T + self.translation
        return transformed.reshape(array.shape)
