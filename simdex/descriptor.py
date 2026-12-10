"""The shared hand descriptor and the retrieval features (Sec. 3.1, App. A).

Every function works on one episode that is already at 30 fps, in one fixed
frame, with wrist rotations in the canonical wrist frame (format/simdex_format_v0.1.md):

    wrist_pos   (T, 2, 3)      hands [left, right]
    wrist_rot   (T, 2, 3, 3)   columns are the wrist x, y, z axes
    fingertips  (T, 2, 5, 3)   thumb, index, middle, ring, little

and on sample starts ``ts``: a sample is the current frame t plus the H = 30
future steps t+1..t+30.
"""
from __future__ import annotations

import numpy as np

from .geometry import matrix_to_rotvec, relative_angle

H = 30          # future steps per sample
N_WAVE = 10     # waveform length
EPS = 1e-8


# ---------------------------------------------------------------- per frame

def fingertips_local(wrist_pos: np.ndarray, wrist_rot: np.ndarray, fingertips: np.ndarray) -> np.ndarray:
    """Wrist-local fingertip configuration p_t = R_t^T (q_t - o_t), shape (T, 2, 15)."""
    T = wrist_pos.shape[0]
    loc = np.einsum("thji,thfj->thfi", wrist_rot, fingertips - wrist_pos[:, :, None, :])
    return loc.reshape(T, 2, 15)


def sample_starts(valid: np.ndarray, hands=(0, 1), horizon: int = H) -> np.ndarray:
    """Frames t such that frames t..t+horizon are valid for every hand in `hands`."""
    v = np.ones(valid.shape[0], dtype=bool)
    for h in hands:
        v &= valid[:, h]
    T = v.shape[0]
    if T <= horizon:
        return np.zeros(0, dtype=np.int64)
    # count of valid frames in each window of length horizon + 1
    c = np.concatenate([[0], np.cumsum(v.astype(np.int64))])
    win = c[horizon + 1:] - c[: T - horizon]
    return np.nonzero(win == horizon + 1)[0].astype(np.int64)


# ---------------------------------------------------------------- per sample

def windows(ts: np.ndarray, horizon: int = H) -> np.ndarray:
    """Frame indices (n, horizon + 1) of the samples starting at ts: t, t+1, ..., t+horizon."""
    return ts[:, None] + np.arange(horizon + 1)[None, :]


def wrist_translation(wrist_pos, wrist_rot, ts, horizon: int = H) -> np.ndarray:
    """R_t^T (o_{t+k} - o_t) for k = 0..horizon, shape (n, 2, horizon + 1, 3). Row 0 is the origin."""
    idx = windows(ts, horizon)
    o = wrist_pos[idx]                       # (n, H+1, 2, 3)
    R0 = wrist_rot[ts]                       # (n, 2, 3, 3)
    d = o - o[:, :1]
    return np.einsum("nhji,nkhj->nhki", R0, d)


def wrist_rotation(wrist_rot, ts, horizon: int = H) -> np.ndarray:
    """Axis-angle vector of R_t^T R_{t+k} for k = 1..horizon, shape (n, 2, horizon, 3)."""
    idx = windows(ts, horizon)[:, 1:]
    R0 = wrist_rot[ts]                       # (n, 2, 3, 3)
    Rk = wrist_rot[idx]                      # (n, H, 2, 3, 3)
    rel = np.einsum("nhji,nkhjl->nhkil", R0, Rk)
    return matrix_to_rotvec(rel)


def rotation_steps(wrist_rot, ts, horizon: int = H) -> np.ndarray:
    """Per-step rotation angle between consecutive wrist frames, shape (n, 2, horizon)."""
    idx = windows(ts, horizon)
    Rw = wrist_rot[idx]                      # (n, H+1, 2, 3, 3)
    ang = relative_angle(Rw[:, :-1], Rw[:, 1:])  # (n, H, 2)
    return np.moveaxis(ang, 2, 1)


def waveform(speed: np.ndarray, n_out: int = N_WAVE, min_path: float = 1e-6) -> np.ndarray:
    """App. A.3 waveform operator: (..., L) non-negative per-step speeds -> (..., n_out).

    The speeds are normalized in magnitude (unit L2 norm), a phase is built from
    the cumulative path length (each step sits at the middle of its share of the
    path), and the normalized speeds are linearly resampled at n_out uniform
    phases. A path shorter than `min_path` gives the zero vector.
    """
    v = np.asarray(speed, dtype=np.float64)
    lead, L = v.shape[:-1], v.shape[-1]
    v = v.reshape(-1, L)
    total = v.sum(-1, keepdims=True)
    ok = total[:, 0] > min_path
    phase = (np.cumsum(v, -1) - 0.5 * v) / np.maximum(total, EPS)          # (m, L), non-decreasing
    vn = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), EPS)
    grid = (np.arange(n_out) + 0.5) / n_out
    # index of the last phase <= g, then linear interpolation (clamped at both ends)
    j = (phase[:, None, :] <= grid[None, :, None]).sum(-1) - 1             # (m, n_out)
    j0 = np.clip(j, 0, L - 1)
    j1 = np.clip(j + 1, 0, L - 1)
    p0 = np.take_along_axis(phase, j0, -1)
    p1 = np.take_along_axis(phase, j1, -1)
    w = np.where(p1 > p0, (grid[None] - p0) / np.maximum(p1 - p0, EPS), 0.0)
    w = np.clip(w, 0.0, 1.0)
    out = (1 - w) * np.take_along_axis(vn, j0, -1) + w * np.take_along_axis(vn, j1, -1)
    out[~ok] = 0.0
    return out.reshape(lead + (n_out,))


def stage1_pose(p_local: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """p_hat = p_t / ||p_t|| per hand, shape (n, 2, 15)."""
    p = p_local[ts]
    return p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), EPS)


def stage2_features(wrist_pos, wrist_rot, p_local, ts, horizon: int = H) -> dict:
    """The four Stage II components per hand.

    F_wr (n, 2, horizon, 3): rows 1..horizon of the wrist trajectory (row 0, the origin, is left out);
    F_ft (n, 2, horizon, 15): future fingertip targets p_{t+1..t+horizon};
    w_tr, w_rot (n, 2, N_WAVE): translation and rotation waveforms.
    """
    tr = wrist_translation(wrist_pos, wrist_rot, ts, horizon)                 # (n, 2, H+1, 3)
    speed_tr = np.linalg.norm(np.diff(tr, axis=2), axis=-1)                    # (n, 2, H)
    speed_rot = rotation_steps(wrist_rot, ts, horizon)                         # (n, 2, H)
    idx = windows(ts, horizon)[:, 1:]
    F_ft = np.moveaxis(p_local[idx], 2, 1)                                     # (n, 2, H, 15)
    return {
        "F_wr": tr[:, :, 1:].astype(np.float32),
        "F_ft": F_ft.astype(np.float32),
        "w_tr": waveform(speed_tr).astype(np.float32),
        "w_rot": waveform(speed_rot).astype(np.float32),
    }


def shared_action(wrist_pos, wrist_rot, p_local, ts, horizon: int = H) -> np.ndarray:
    """The 42 embodiment-shared dimensions per future step, shape (n, horizon, 42).

    Layout per step k (Sec. 3.1, App. A.1): [d^L (6), d^R (6), f^L (15), f^R (15)],
    with d = (R_t^T (o_{t+k} - o_t), axis-angle of R_t^T R_{t+k}) and f = p_{t+k}.
    """
    tr = wrist_translation(wrist_pos, wrist_rot, ts, horizon)[:, :, 1:]        # (n, 2, H, 3)
    rot = wrist_rotation(wrist_rot, ts, horizon)                               # (n, 2, H, 3)
    idx = windows(ts, horizon)[:, 1:]
    f = p_local[idx]                                                           # (n, H, 2, 15)
    d = np.concatenate([tr, rot], axis=-1)                                     # (n, 2, H, 6)
    return np.concatenate([d[:, 0], d[:, 1], f[:, :, 0], f[:, :, 1]], axis=-1).astype(np.float32)


# ---------------------------------------------------------------- similarities

def cosine(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
    """Cosine similarity along `axis`; 0 when either vector is (nearly) zero."""
    na = np.linalg.norm(a, axis=axis)
    nb = np.linalg.norm(b, axis=axis)
    dot = (a * b).sum(axis)
    ok = (na > EPS) & (nb > EPS)
    # exact for any two non-zero vectors, however short (a resting wrist moves < 0.1 mm a step)
    return np.where(ok, dot / np.where(ok, na * nb, 1.0), 0.0)


def traj_similarity(F: np.ndarray, Fc: np.ndarray) -> np.ndarray:
    """Framewise cosine averaged over the steps: F (..., H, D) vs candidates Fc (n, ..., H, D) -> (n, ...)."""
    return cosine(F[None], Fc, axis=-1).mean(-1)
