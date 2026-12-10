"""Unit tests of the descriptor maths on hand-made data with known answers."""
from __future__ import annotations

import numpy as np
import pytest

from simdex import descriptor as D
from simdex.geometry import (S_MIRROR, matrix_to_rotvec, mirror_world, project_to_so3,
                             relative_angle, rotvec_to_matrix)

RNG = np.random.default_rng(0)


def random_rotations(n):
    rv = RNG.normal(size=(n, 3))
    rv *= (RNG.uniform(0, np.pi, size=(n, 1)) / np.linalg.norm(rv, axis=1, keepdims=True))
    return rotvec_to_matrix(rv)


def random_episode(T=80):
    """A smooth random two-hand episode in the simdex-format layout."""
    t = np.arange(T)[:, None] / 30.0
    wp = np.zeros((T, 2, 3))
    wr = np.zeros((T, 2, 3, 3))
    ft = np.zeros((T, 2, 5, 3))
    for h in range(2):
        a, b, c = RNG.normal(size=(3, 3)) * 0.1
        wp[:, h] = a + b * t + c * np.sin(3 * t)
        w0, w1 = RNG.normal(size=(2, 3))
        wr[:, h] = rotvec_to_matrix(w0[None] + w1[None] * np.sin(2 * t))
        loc = np.array([0.15, 0.0, 0.0]) + RNG.normal(size=(5, 3)) * 0.03
        loc_t = loc[None] + 0.02 * np.sin(4 * t)[:, :, None] * RNG.normal(size=(1, 5, 3))
        ft[:, h] = wp[:, h, None] + np.einsum("tij,tfj->tfi", wr[:, h], loc_t)
    return wp, wr, ft


# ---------------------------------------------------------------- rotations

def test_rotvec_roundtrip_and_angle():
    R = random_rotations(50)
    rv = matrix_to_rotvec(R)
    assert np.allclose(rotvec_to_matrix(rv), R, atol=1e-9)
    assert np.all(np.linalg.norm(rv, axis=1) <= np.pi + 1e-9)
    # relative angle of R and R @ Rz(0.3) is 0.3
    Rz = rotvec_to_matrix(np.array([0.0, 0.0, 0.3]))
    assert np.allclose(relative_angle(R, R @ Rz), 0.3, atol=1e-7)


def test_project_to_so3():
    R = random_rotations(20)
    noisy = R + RNG.normal(scale=1e-3, size=R.shape)
    P = project_to_so3(noisy)
    assert np.allclose(np.einsum("nji,njk->nik", P, P), np.eye(3), atol=1e-9)
    assert np.all(np.linalg.det(P) > 0)
    assert np.abs(P - R).max() < 1e-2


# ---------------------------------------------------------------- wrist-local fingertips

def test_fingertips_local_known():
    o = np.array([1.0, 2.0, 3.0])
    R = rotvec_to_matrix(np.array([0.0, 0.0, np.pi / 2]))  # wrist x axis = world +Y
    q = o + np.array([0.0, 0.2, 0.0])                      # 0.2 m along world +Y
    wp = np.tile(o, (1, 2, 1))
    wr = np.tile(R, (1, 2, 1, 1))
    ft = np.tile(q, (1, 2, 5, 1))
    p = D.fingertips_local(wp, wr, ft)
    assert p.shape == (1, 2, 15)
    assert np.allclose(p.reshape(2, 5, 3), [0.2, 0.0, 0.0])


def test_descriptor_invariant_to_rigid_transform():
    wp, wr, ft = random_episode()
    G = random_rotations(1)[0]
    g = np.array([0.5, -1.0, 2.0])
    wp2 = wp @ G.T + g
    wr2 = np.einsum("ij,thjk->thik", G, wr)
    ft2 = ft @ G.T + g
    ts = np.array([0, 10, 49])
    p1, p2 = D.fingertips_local(wp, wr, ft), D.fingertips_local(wp2, wr2, ft2)
    assert np.allclose(p1, p2, atol=1e-9)
    f1 = D.stage2_features(wp, wr, p1, ts)
    f2 = D.stage2_features(wp2, wr2, p2, ts)
    for k in f1:
        assert np.allclose(f1[k], f2[k], atol=1e-5), k
    assert np.allclose(D.shared_action(wp, wr, p1, ts), D.shared_action(wp2, wr2, p2, ts), atol=1e-5)


# ---------------------------------------------------------------- mirror

def test_mirror_maps_local_quantities():
    wp, wr, ft = random_episode()
    valid = np.ones((wp.shape[0], 2), bool)
    mp, mr, mf, mv = mirror_world(wp, wr, ft, valid)
    assert np.all(np.linalg.det(mr) > 0)
    p, pm = D.fingertips_local(wp, wr, ft), D.fingertips_local(mp, mr, mf)
    S15 = np.tile(np.diag(S_MIRROR), 5)
    assert np.allclose(pm[:, 0], p[:, 1] * S15)  # new left = mirrored old right
    assert np.allclose(pm[:, 1], p[:, 0] * S15)
    ts = np.array([0, 20])
    tr, trm = D.wrist_translation(wp, wr, ts), D.wrist_translation(mp, mr, ts)
    assert np.allclose(trm[:, 0], tr[:, 1] * np.diag(S_MIRROR))
    rot, rotm = D.wrist_rotation(wr, ts), D.wrist_rotation(mr, ts)
    assert np.allclose(rotm[:, 0], -rot[:, 1] * np.diag(S_MIRROR), atol=1e-7)
    # waveforms only swap hands
    f, fm = D.stage2_features(wp, wr, p, ts), D.stage2_features(mp, mr, pm, ts)
    assert np.allclose(fm["w_tr"][:, ::-1], f["w_tr"], atol=1e-6)
    assert np.allclose(fm["w_rot"][:, ::-1], f["w_rot"], atol=1e-6)
    # mirroring twice gives the episode back
    back = mirror_world(mp, mr, mf, mv)
    for a, b in zip(back, (wp, wr, ft, valid)):
        assert np.allclose(a, b)


def test_mirror_does_not_depend_on_the_reflection_plane():
    wp, wr, ft = random_episode()
    valid = np.ones((wp.shape[0], 2), bool)
    G = random_rotations(1)[0]
    M2 = G @ np.diag([1.0, -1.0, 1.0]) @ G.T  # another reflection
    a = D.fingertips_local(*mirror_world(wp, wr, ft, valid)[:3])
    b = D.fingertips_local(*mirror_world(wp, wr, ft, valid, M=M2)[:3])
    assert np.allclose(a, b, atol=1e-9)


# ---------------------------------------------------------------- waveforms

def test_waveform_constant_and_scale():
    w = D.waveform(np.full(30, 0.01))
    assert np.allclose(w, 1 / np.sqrt(30))
    v = RNG.uniform(0.001, 0.02, size=30)
    assert np.allclose(D.waveform(v), D.waveform(7.0 * v))


def test_waveform_follows_path_length():
    # 15 slow steps then 15 steps twice as fast: the slow part is 1/3 of the path,
    # so 10 uniform phases (0.05, 0.15, ...) see ~3 slow and ~7 fast values.
    v = np.r_[np.full(15, 1.0), np.full(15, 2.0)]
    w = D.waveform(v)
    vn = v / np.linalg.norm(v)
    assert np.allclose(w[:3], vn[0])
    assert np.allclose(w[4:], vn[-1])
    assert np.all(np.diff(w) >= -1e-12)


def test_waveform_zero_path_and_batch_shape():
    w = D.waveform(np.zeros((4, 2, 30)))
    assert w.shape == (4, 2, 10) and np.all(w == 0)


def test_rotation_waveform_constant_rate():
    T = 40
    wr = np.zeros((T, 2, 3, 3))
    for h in range(2):
        wr[:, h] = rotvec_to_matrix(np.outer(np.arange(T) * 0.05, [0.0, 1.0, 0.0]))
    steps = D.rotation_steps(wr, np.array([0, 5]))
    assert np.allclose(steps, 0.05, atol=1e-7)
    assert np.allclose(D.waveform(steps), 1 / np.sqrt(30), atol=1e-6)


# ---------------------------------------------------------------- samples and actions

def test_sample_starts():
    valid = np.ones((40, 2), bool)
    assert np.array_equal(D.sample_starts(valid), np.arange(10))      # t + 30 <= 39
    valid[20, 1] = False
    assert np.array_equal(D.sample_starts(valid), np.array([], int))  # every window hits frame 20
    assert np.array_equal(D.sample_starts(valid, hands=(0,)), np.arange(10))
    assert D.sample_starts(np.ones((30, 2), bool)).size == 0          # too short


def test_shared_action_pure_translation():
    T = 40
    wp = np.zeros((T, 2, 3))
    wp[:, :, 0] = np.arange(T)[:, None] * 0.01    # 1 cm per frame along world x
    wr = np.tile(np.eye(3), (T, 2, 1, 1))
    loc = RNG.normal(size=(2, 5, 3)) * 0.05
    ft = wp[:, :, None, :] + loc[None]
    p = D.fingertips_local(wp, wr, ft)
    a = D.shared_action(wp, wr, p, np.array([3]))
    assert a.shape == (1, 30, 42)
    k = np.arange(1, 31) * 0.01
    for h, off in ((0, 0), (1, 6)):
        assert np.allclose(a[0, :, off], k)                 # translation along wrist x
        assert np.allclose(a[0, :, off + 1:off + 6], 0)     # no y, z, no rotation
    assert np.allclose(a[0, :, 12:27], loc[0].ravel())      # left fingertips
    assert np.allclose(a[0, :, 27:42], loc[1].ravel())      # right fingertips
    f = D.stage2_features(wp, wr, p, np.array([3]))
    assert f["F_wr"].shape == (1, 2, 30, 3) and f["F_ft"].shape == (1, 2, 30, 15)
    assert np.allclose(f["w_tr"], 1 / np.sqrt(30))           # constant speed
    assert np.all(f["w_rot"] == 0)                           # no rotation


def test_cosine_and_traj_similarity():
    assert D.cosine(np.zeros(3), np.ones(3)) == 0.0
    F = RNG.normal(size=(2, 30, 15))
    Fc = np.stack([F, -F, 3 * F])
    s = D.traj_similarity(F, Fc)
    assert s.shape == (3, 2)
    assert np.allclose(s, [[1, 1], [-1, -1], [1, 1]])


def test_stage1_pose_unit_norm():
    wp, wr, ft = random_episode()
    p = D.fingertips_local(wp, wr, ft)
    ph = D.stage1_pose(p, np.array([0, 5]))
    assert np.allclose(np.linalg.norm(ph, axis=-1), 1)
