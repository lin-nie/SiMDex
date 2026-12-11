"""Unit tests of the pool builder (simdex.pool) on synthetic episodes with known answers."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simdex import descriptor as D
from simdex import pool as P
from simdex.geometry import S_MIRROR, is_rotation
from simdex.retrieval import RetrievalConfig, stage1, stage2

OPEN_RIGHT = np.array([[0.06, -0.05, 0.02], [0.17, -0.025, 0.0], [0.18, 0.0, 0.0], [0.17, 0.02, 0.0], [0.15, 0.04, 0.0]])
OPEN_LEFT = OPEN_RIGHT * np.array([1.0, -1.0, 1.0])
PALM_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


def synth_episode(seed: int, T: int = 150, task: str = "pick up the red cup with the right hand",
                  episode_id: str | None = None, gap=None, segments=None) -> dict:
    """Two hands moving smoothly (sums of sines), fingers opening and closing."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / 30.0
    wp, wr, ft = np.zeros((T, 2, 3)), np.zeros((T, 2, 3, 3)), np.zeros((T, 2, 5, 3))
    for h, (side, local) in enumerate(((1.0, OPEN_LEFT), (-1.0, OPEN_RIGHT))):
        amp, fr, ph = rng.uniform(0.02, 0.08, 3), rng.uniform(0.2, 0.8, 3), rng.uniform(0, 2 * np.pi, 3)
        wp[:, h] = np.array([0.4, 0.2 * side, 0.1]) + amp * np.sin(2 * np.pi * fr * t[:, None] + ph)
        ramp, rfr, rph = rng.uniform(0.1, 0.4, 3), rng.uniform(0.2, 0.6, 3), rng.uniform(0, 2 * np.pi, 3)
        wr[:, h] = PALM_DOWN @ Rotation.from_rotvec(ramp * np.sin(2 * np.pi * rfr * t[:, None] + rph)).as_matrix()
        grip = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.2, 0.5) * t + rng.uniform(0, 6))
        loc = local[None] * (1.0 - 0.3 * grip[:, None, None])
        ft[:, h] = wp[:, h, None] + np.einsum("tij,tfj->tfi", wr[:, h], loc)
    valid = np.ones((T, 2), bool)
    if gap is not None:
        valid[gap[0]:gap[1], gap[2]] = False
    meta = {"format": "simdex-format/0.1", "episode_id": episode_id or f"synth/{seed}", "task": task, "fps": 30,
            "source": "synthetic", "embodiment": "human"}
    if segments:
        meta["segments"] = segments
    return {"wrist_pos": wp.astype(np.float32), "wrist_rot": wr.astype(np.float32),
            "fingertips": ft.astype(np.float32), "valid": valid, "meta_json": json.dumps(meta)}


def fake_encode(texts):
    """Bag of hashed words, unit norm: equal texts are identical, shared words make texts close."""
    out = np.zeros((len(texts), 384), np.float32)
    for i, text in enumerate(texts):
        for w in text.lower().split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 384] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)


def mirrored_id(seed: int, want: bool) -> str:
    return next(f"synth/m{i}" for i in range(1000) if P.mirror_draw(f"synth/m{i}", seed) == want)


# ---------------------------------------------------------------- single steps

def test_valid_runs():
    assert P.valid_runs(np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)) == [(1, 3), (4, 5), (7, 8)]
    assert P.valid_runs(np.zeros(4, bool)) == []


def test_speed_filter_marks_both_ends_of_a_jump():
    T = 10
    wp = np.zeros((T, 2, 3))
    wp[:, 0, 0] = np.arange(T) * 0.01            # left: 0.3 m/s
    wp[6:, 1, 0] = 0.5                           # right: jumps 0.5 m between frames 5 and 6 (15 m/s)
    valid = np.ones((T, 2), bool)
    valid[2, 0] = False
    out = P.speed_filter(wp, valid, max_speed=2.5, fps=30.0)
    assert (out[:, 0] == valid[:, 0]).all()
    assert not out[5, 1] and not out[6, 1]
    assert out[[0, 1, 2, 3, 4, 7, 8, 9], 1].all()


def test_smooth_within_runs_only():
    T = 40
    t = np.arange(T, dtype=float)[:, None, None]
    quad = 0.1 + 0.01 * t + 0.001 * t ** 2                       # (T, 1, 1)
    wp = np.broadcast_to(quad, (T, 2, 3)).copy()
    wp[18:] += 1.0                                               # a jump inside the gap 15..17
    rng = np.random.default_rng(0)
    noise = 0.003 * rng.standard_normal((T, 3))
    wp[:, 1] += noise                                            # right hand noisy
    ang = 0.02 * np.arange(T)
    R = Rotation.from_rotvec(np.stack([0 * ang, 0.5 * ang, ang], -1)).as_matrix()
    ep = {"wrist_pos": wp, "wrist_rot": np.broadcast_to(R[:, None], (T, 2, 3, 3)).copy(),
          "fingertips": np.broadcast_to(wp[:, :, None], (T, 2, 5, 3)).copy(), "valid": np.ones((T, 2), bool)}
    ep["valid"][15:18] = False
    ep["valid"][33:37, 0] = False                                # left: last run has 3 frames, too short
    out = P.smooth(ep, window=9, order=2)
    clean = np.broadcast_to(quad, (T, 1, 3)).copy()[:, 0]
    clean[18:] += 1.0
    # an exact quadratic is kept on every run long enough to smooth (so nothing leaks across the gap)
    np.testing.assert_allclose(out["wrist_pos"][:33, 0], clean[:33], atol=1e-5)
    # the 3-frame run and invalid frames are untouched
    np.testing.assert_array_equal(out["wrist_pos"][33:, 0], ep["wrist_pos"][33:, 0].astype(np.float32))
    np.testing.assert_array_equal(out["wrist_pos"][15:18], ep["wrist_pos"][15:18].astype(np.float32))
    # noise goes down
    err_in = np.abs(ep["wrist_pos"][:15, 1] - clean[:15]).mean()
    err_out = np.abs(out["wrist_pos"][:15, 1] - clean[:15]).mean()
    assert err_out < 0.6 * err_in
    # rotations stay rotations and stay close
    assert is_rotation(out["wrist_rot"].astype(np.float64), tol=1e-4)
    rel = np.einsum("tji,tjk->tik", out["wrist_rot"][:, 0].astype(np.float64), R)
    assert np.abs(Rotation.from_matrix(rel).magnitude()).max() < 1e-3


def test_swap_left_right():
    assert (P.swap_left_right("Pick it up with the Left hand, then the RIGHT one; leftover rightly left.")
            == "Pick it up with the Right hand, then the LEFT one; leftover rightly right.")


def test_mirror_draw_is_deterministic_and_balanced():
    a = [P.mirror_draw(f"task/{i}", 0) for i in range(2000)]
    assert a == [P.mirror_draw(f"task/{i}", 0) for i in range(2000)]
    assert 0.45 < np.mean(a) < 0.55
    assert a != [P.mirror_draw(f"task/{i}", 1) for i in range(2000)]


def test_two_descriptions_d14(tmp_path):
    """D14: which_llm_description picks one of two descriptions; without it both are kept, and Stage I
    takes the better language similarity of the two."""
    from simdex.sources.egodex import descriptions

    a = {"llm_description": "Put the lid on the box.", "llm_description2": "Take the lid off the box."}
    assert descriptions(a) == ("Put the lid on the box.", ["Take the lid off the box."])
    assert descriptions({**a, "which_llm_description": "2"}) == ("Take the lid off the box.", [])
    assert descriptions({**a, "which_llm_description": 1}) == ("Put the lid on the box.", [])
    assert descriptions({"llm_description": "Pour.", "llm_description2": "None"}) == ("Pour.", [])
    assert descriptions({"task": "pour"}) == ("pour", [])
    files = []
    for eid, task, alt in (("synth/lid", "put the lid on the box", ["take the lid off the box"]),
                           ("synth/pour", "pour the water into the box", [])):
        ep = synth_episode(len(files) + 60, T=60, task=task, episode_id=eid)
        meta = json.loads(ep["meta_json"])
        meta["task_alternatives"] = alt
        ep["meta_json"] = json.dumps(meta)
        files.append(tmp_path / f"{eid.split('/')[1]}.simdex.npz")
        np.savez_compressed(files[-1], **ep)
    P.build_pool(files, tmp_path / "pool", P.PoolConfig(mirror=False), workers=0, encode=fake_encode)
    pool = P.Pool(tmp_path / "pool")
    ep_of = np.asarray(pool.sample_episode)
    lid = [e["episode_id"] for e in pool.episodes].index("synth/lid")
    for text in ("take the lid off the box", "put the lid on the box"):
        sims, ranks = pool.lang_ranks(pool.text_emb @ fake_encode([text])[0])
        assert np.allclose(sims[ep_of == lid], 1.0, atol=1e-6) and (ranks[ep_of == lid] == 1).all()
        assert (sims[ep_of != lid] < 0.9).all()


def test_frame_texts():
    T = 10
    ep = {"wrist_pos": np.zeros((T, 2, 3)), "meta": {"task": "A", "task_alternatives": ["B"]}}
    texts, ids = P.frame_texts(ep)
    assert texts == ["A", "B"] and (ids == [0, 1]).all()
    ep["meta"] = {"task": "A", "segments": [{"start": 2, "end": 5, "text": "S1"}, {"start": 5, "end": 7, "text": "S2"}]}
    texts, ids = P.frame_texts(ep)
    assert texts == ["A", "S1", "S2"]
    assert ids[:, 0].tolist() == [0, 0, 1, 1, 1, 2, 2, 0, 0, 0]
    assert (ids[:, 1] == -1).all()


def _ramp_episode(T, fps, timestamps=True):
    ts = np.arange(T) / fps
    wp = np.zeros((T, 2, 3))
    wp[:, :, 0] = ts[:, None]                                    # 1 m/s along x
    ang = 0.3 * ts
    R = Rotation.from_rotvec(np.stack([0 * ang, 0 * ang, ang], -1)).as_matrix()
    ep = {"wrist_pos": wp, "wrist_rot": np.broadcast_to(R[:, None], (T, 2, 3, 3)).copy(),
          "fingertips": np.zeros((T, 2, 5, 3)), "valid": np.ones((T, 2), bool), "meta": {"fps": fps}}
    if timestamps:
        ep["timestamps"] = ts
    return ep


def test_resample_15_to_30_fps():
    T = 20
    ep = _ramp_episode(T, 15.0)
    ep["valid"][10, 1] = False
    ep["wrist_pos"][10, 1] = np.nan                              # invalid frames may hold NaN
    out = P.resample(ep, 30.0)
    n = out["wrist_pos"].shape[0]
    assert n == 2 * (T - 1) + 1
    grid = np.arange(n) / 30.0
    np.testing.assert_allclose(out["wrist_pos"][:, 0, 0], grid, atol=1e-6)
    ang = Rotation.from_matrix(out["wrist_rot"][:, 0].astype(np.float64)).as_rotvec()[:, 2]
    np.testing.assert_allclose(ang, 0.3 * grid, atol=1e-5)
    assert out["valid"][:, 0].all()
    assert set(np.nonzero(~out["valid"][:, 1])[0]) == {19, 20, 21}   # every frame that uses source frame 10
    assert np.isfinite(out["wrist_pos"][out["valid"]]).all()
    assert out["meta"]["fps"] == 30.0


def test_resample_leaves_30_fps_alone_and_converts_60_fps():
    ep = _ramp_episode(30, 30.0)
    ep["timestamps"] = ep["timestamps"] + 1e-4 * np.random.default_rng(0).standard_normal(30)
    assert P.resample(ep, 30.0) is ep
    ep = _ramp_episode(61, 60.0, timestamps=False)
    out = P.resample(ep, 30.0)
    assert out["wrist_pos"].shape[0] == 31
    np.testing.assert_allclose(out["wrist_pos"][:, 0, 0], np.arange(31) / 30.0, atol=1e-6)


# ---------------------------------------------------------------- whole pool

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("pool")
    src = d / "src"
    src.mkdir()
    eps = [synth_episode(i, T=120 + 10 * i, task=f"pick up object {i} with the right hand") for i in range(6)]
    eps.append(synth_episode(6, T=130, gap=(40, 45, 0)))                 # left-hand gap
    eps.append(synth_episode(7, T=25))                                    # too short: no sample
    files = []
    for i, ep in enumerate(eps):
        f = src / f"ep{i}.simdex.npz"
        np.savez_compressed(f, **ep)
        files.append(f)
    cfg = P.PoolConfig()
    meta = P.build_pool(files, d / "pool", cfg, human=True, workers=0, encode=fake_encode)
    return files, cfg, meta, P.Pool(d / "pool")


def test_pool_counts_and_frames(built):
    files, cfg, meta, pool = built
    procs = [P.process_episode(f, cfg) for f in files]
    assert len(pool) == sum(r["ts"].size for r in procs) == meta["stats"]["samples"]
    assert procs[-1]["ts"].size == 0
    gap = procs[6]["ts"]
    assert not ((gap <= 44) & (gap + D.H >= 40)).any()                   # no window touches the gap
    for e, (r, row) in enumerate(zip(procs, pool.episodes)):
        sl = slice(row["frame_start"], row["frame_start"] + row["n_frames"])
        np.testing.assert_array_equal(pool.frames_p[sl], r["p"])
        np.testing.assert_array_equal(pool.frames_valid[sl], r["valid"])
        np.testing.assert_array_equal(np.asarray(pool.sample_t)[np.asarray(pool.sample_episode) == e], r["ts"])


def test_pool_features_match_descriptor(built):
    files, cfg, meta, pool = built
    r = P.process_episode(files[3], cfg)
    idx = np.nonzero(np.asarray(pool.sample_episode) == 3)[0]
    want = D.stage2_features(r["wrist_pos"], r["wrist_rot"], r["p"], r["ts"])
    got = pool.stage2_features(idx)
    for k in ("F_wr", "F_ft", "w_tr", "w_rot"):
        np.testing.assert_allclose(got[k], want[k], atol=1e-5, err_msg=k)
    np.testing.assert_allclose(pool.phat[idx], D.stage1_pose(r["p"], r["ts"]), atol=1e-6)
    act = pool.shared_action(idx)
    assert act.shape == (idx.size, D.H, 42)
    np.testing.assert_allclose(act, D.shared_action(r["wrist_pos"], r["wrist_rot"], r["p"], r["ts"]), atol=1e-5)


def test_pool_self_retrieval(built):
    pool = built[3]
    cfg = RetrievalConfig()
    for i in np.linspace(0, len(pool) - 1, 7).astype(int):
        a = pool.anchor(int(i))
        res = stage2(pool, a, stage1(pool, a, cfg), cfg)
        assert pool.sample_episode[res["sample"][0]] == pool.sample_episode[i]
        assert len(set(np.asarray(pool.sample_episode)[res["sample"]])) == len(res["sample"])   # deduplicated


def test_mirror_swaps_hands_reflects_and_swaps_words(tmp_path):
    for want in (True, False):
        ep = synth_episode(11, T=90, episode_id=mirrored_id(0, want))
        f = tmp_path / f"m{want}.simdex.npz"
        np.savez_compressed(f, **ep)
        on = P.process_episode(f, P.PoolConfig(mirror=True, mirror_seed=0))
        off = P.process_episode(f, P.PoolConfig(mirror=False))
        assert on["mirrored"] is want and off["mirrored"] is False
        if not want:
            np.testing.assert_array_equal(on["p"], off["p"])
            continue
        p_on, p_off = on["p"].reshape(-1, 2, 5, 3), off["p"].reshape(-1, 2, 5, 3)
        np.testing.assert_allclose(p_on[:, 0], p_off[:, 1] @ S_MIRROR, atol=1e-6)        # S p, S = diag(1,-1,1)
        np.testing.assert_allclose(p_on[:, 1], p_off[:, 0] @ S_MIRROR, atol=1e-6)
        M = np.diag([1.0, -1.0, 1.0])
        np.testing.assert_allclose(on["wrist_rot"][:, 0], M @ off["wrist_rot"][:, 1] @ S_MIRROR, atol=1e-6)
        assert on["texts"] == ["pick up the red cup with the left hand"]
        assert off["texts"] == ["pick up the red cup with the right hand"]


def test_sample_lang_sim_takes_the_best_instruction(built):
    pool = built[3]
    sim_text = np.linspace(-1, 1, len(pool.texts))
    got = pool.sample_lang_sim(sim_text)
    ids = np.asarray(pool.sample_text)
    want = np.where(ids >= 0, sim_text[np.maximum(ids, 0)], -np.inf).max(1)
    np.testing.assert_array_equal(got, want)


def test_lang_ranks_per_instruction_pair_match_per_sample(built):
    from simdex.retrieval import competition_rank

    pool = built[3]
    rng = np.random.default_rng(0)
    for _ in range(3):
        sim_text = rng.normal(size=len(pool.texts)).astype(np.float32)
        sim_text[rng.integers(len(sim_text))] = sim_text.max()          # a tie at the top
        s, r = pool.lang_ranks(sim_text)
        np.testing.assert_array_equal(s, pool.sample_lang_sim(sim_text))
        np.testing.assert_array_equal(r, competition_rank(pool.sample_lang_sim(sim_text), descending=True))
