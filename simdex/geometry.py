"""Rotation helpers (numpy), vectorized over leading dimensions."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# Reflection of the wrist-local y axis. Mirroring a hand (a reflection of space
# followed by swapping left and right) maps the wrist-local quantities of the
# canonical frame as: positions p -> S p, rotation vectors w -> -S w.
S_MIRROR = np.diag([1.0, -1.0, 1.0])


def _flat(x: np.ndarray, tail: int) -> tuple[np.ndarray, tuple]:
    lead = x.shape[: x.ndim - tail]
    return x.reshape((-1,) + x.shape[x.ndim - tail:]), lead


def rotvec_to_matrix(rv: np.ndarray) -> np.ndarray:
    """Rotation vectors (..., 3) -> rotation matrices (..., 3, 3)."""
    flat, lead = _flat(np.asarray(rv, dtype=np.float64), 1)
    return Rotation.from_rotvec(flat).as_matrix().reshape(lead + (3, 3))


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) -> rotation vectors (..., 3), angle in [0, pi]."""
    flat, lead = _flat(np.asarray(R, dtype=np.float64), 2)
    return Rotation.from_matrix(flat).as_rotvec().reshape(lead + (3,))


def project_to_so3(M: np.ndarray) -> np.ndarray:
    """Nearest rotation matrices (..., 3, 3) to arbitrary 3x3 matrices (SVD)."""
    U, _, Vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.ones(U.shape[:-1])
    D[..., -1] = d
    return (U * D[..., None, :]) @ Vt


def relative_angle(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Geodesic angle (radians) between rotations Ra and Rb, (..., 3, 3) each."""
    tr = np.einsum("...ji,...ji->...", Ra, Rb)  # trace(Ra^T Rb)
    return np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))


def is_rotation(R: np.ndarray, tol: float = 1e-3) -> bool:
    R = np.asarray(R, dtype=np.float64)
    ortho = np.abs(np.einsum("...ji,...jk->...ik", R, R) - np.eye(3)).max()
    return bool(ortho < tol and np.all(np.linalg.det(R) > 0))


def mirror_world(wrist_pos, wrist_rot, fingertips, valid, M=np.diag([1.0, -1.0, 1.0])):
    """Left-right mirror of an episode in its fixed frame.

    Reflects positions with the reflection M (det -1), keeps every wrist frame a
    proper rotation in the canonical convention (R' = M R S), and swaps the two
    hands. Arrays have the simdex-format shapes: (T, 2, 3), (T, 2, 3, 3),
    (T, 2, 5, 3), (T, 2).
    """
    wp = np.einsum("ij,thj->thi", M, wrist_pos)
    wr = np.einsum("ij,thjk,kl->thil", M, wrist_rot, S_MIRROR)
    ft = np.einsum("ij,thfj->thfi", M, fingertips)
    return wp[:, ::-1].copy(), wr[:, ::-1].copy(), ft[:, ::-1].copy(), valid[:, ::-1].copy()
