"""Unit tests of the Stage III flow descriptor (simdex.flow) on hand-made flow fields and a drawn video."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from simdex import flow as F

CFG = F.FlowConfig()
G2 = CFG.grid * CFG.grid


def field(h=90, w=160, region=None, v=(2.0, 0.0), background=(0.0, 0.0)):
    f = np.zeros((h, w, 2), np.float32)
    f[...] = background
    if region is not None:
        y0, y1, x0, x1 = region
        f[y0:y1, x0:x1] = np.array(v) + np.array(background)
    return f


def test_flow_stats_where_direction_and_median():
    # motion to the right in the top-left quarter of the frame only
    s = F.flow_stats(field(region=(0, 45, 0, 80), v=(2.0, 0.0)), CFG)
    assert s.shape == (F.stat_size(CFG),)
    where = s[:G2].reshape(4, 4)
    assert where[:2, :2].min() > 0 and where[2:, :].max() == 0 and where[:, 2:].max() == 0
    direction = s[G2:G2 + CFG.bins]
    assert direction.argmax() == 0 and np.isclose(direction.sum(), s[G2 + CFG.bins])
    np.testing.assert_allclose(s[G2 + CFG.bins], 0.25 * 2.0 / 160, rtol=1e-6)    # mean magnitude, in widths
    # a global camera shift is removed by the median, and recorded
    s2 = F.flow_stats(field(region=(0, 45, 0, 80), v=(2.0, 0.0), background=(0.0, 3.0)), CFG)
    np.testing.assert_allclose(s2[:G2 + CFG.bins + 1], s[:G2 + CFG.bins + 1], atol=1e-7)
    np.testing.assert_allclose(s2[-2:], [0.0, 3.0 / 160], atol=1e-7)
    raw = F.flow_stats(field(background=(0.0, 3.0)), F.FlowConfig(compensate="none"))
    assert raw[G2 + 2] > 0                                                        # straight down: bin of 90°
    with pytest.raises(ValueError):
        F.flow_stats(field(), F.FlowConfig(compensate="nope"))


def test_flip_stats_matches_flipped_flow_and_is_an_involution():
    f = field(region=(10, 40, 0, 50), v=(1.5, -1.0))
    s = F.flow_stats(f, CFG)
    flipped = f[:, ::-1].copy()
    flipped[..., 0] *= -1                       # the flow of the mirrored video
    np.testing.assert_allclose(F.flip_stats(s, CFG), F.flow_stats(flipped, CFG), atol=1e-6)
    np.testing.assert_allclose(F.flip_stats(F.flip_stats(s, CFG), CFG), s)


def test_clip_descriptor_and_similarity():
    rng = np.random.default_rng(0)
    S = np.abs(rng.normal(size=(30, F.stat_size(CFG)))).astype(np.float32)
    d = F.clip_descriptor(S, CFG)
    for k in ("where", "direction", "profile"):
        assert np.isclose(np.linalg.norm(d[k]), 1.0)
    assert len(d["profile"]) == CFG.profile_len
    assert np.isclose(F.similarity(d, d, CFG), sum(CFG.weights))
    S[3, 0] = np.nan
    assert F.clip_descriptor(S, CFG) is None
    assert np.isnan(F.similarity(None, d, CFG))


def test_video_stats_on_a_drawn_video(tmp_path):
    """A white square moving right, 4 px a frame, in the lower-right of a 320x180 video."""
    path = tmp_path / "square.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for k in range(40):
        img = np.zeros((180, 320, 3), np.uint8)
        x = 170 + 4 * k % 100
        cv2.rectangle(img, (x, 110), (x + 30, 150), (255, 255, 255), -1)
        cv2.circle(img, (x + 15, 130), 6, (60, 60, 60), -1)
        vw.write(img)
    vw.release()
    S = F.video_stats(path, CFG, 0, 40)
    assert S.shape == (40, F.stat_size(CFG))
    assert np.isnan(S[-1]).all() and np.isfinite(S[:20]).all()
    d = F.clip_descriptor(S[:20], CFG)
    assert d["direction"].argmax() == 0                                           # to the right
    where = d["where"].reshape(4, 4)
    assert where[2:, 2:].sum() > 0.8 * where.sum()                                # lower right
    part = F.video_stats(path, CFG, 10, 20)
    np.testing.assert_allclose(part[:9], S[10:19], atol=1e-6)
    assert F.video_stats(path, CFG, 35, 50)[5:].shape == (10, F.stat_size(CFG))
    assert np.isnan(F.video_stats(path, CFG, 35, 50)[5:]).all()                   # past the end


def _draw_video(path, n, seed):
    rng = np.random.default_rng(seed)
    vx, vy = rng.integers(1, 4, 2) * rng.choice([-1, 1], 2)            # never static
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 96))
    for k in range(n):
        img = np.full((96, 160, 3), 40, np.uint8)
        x, y = 60 + int(vx) * k % 60, 30 + int(vy) * k % 30
        cv2.rectangle(img, (x, y), (x + 24, y + 20), (230, 230, 230), -1)
        cv2.circle(img, (x + 6, y + 6), 4, (90, 90, 90), -1)
        vw.write(img)
    vw.release()


def test_pool_cache_and_scorer_own_clip_scores_one(tmp_path):
    """Flow cache of a small pool; a sample used as a query (mirrored or not) scores 1.0 against itself."""
    import json

    from simdex import pool as P
    from test_pool import fake_encode, synth_episode

    wanted = (True, False, True)
    ids = [f"synth/m{i}" for i in range(1000) if P.mirror_draw(f"synth/m{i}", 0)][:2]
    ids.insert(1, next(f"synth/m{i}" for i in range(1000) if not P.mirror_draw(f"synth/m{i}", 0)))
    files = []
    for k, eid in enumerate(ids):
        ep = synth_episode(20 + k, T=70, episode_id=eid)
        video = tmp_path / f"v{k}.mp4"
        _draw_video(video, 70, k)
        meta = json.loads(ep["meta_json"])
        meta["video"] = str(video)
        ep["meta_json"] = json.dumps(meta)
        f = tmp_path / f"e{k}.simdex.npz"
        np.savez_compressed(f, **ep)
        files.append((f, eid))
    P.build_pool([f for f, _ in files], tmp_path / "pool", P.PoolConfig(), workers=0, encode=fake_encode)
    meta = F.build_cache(tmp_path / "pool", CFG, workers=1)
    assert meta["episodes"] == 3 and not meta["errors"]
    pool = P.Pool(tmp_path / "pool")
    assert [e["mirrored"] for e in pool.episodes] == list(wanted)
    scorer = F.FlowScorer(pool)
    ep_of = np.asarray(pool.sample_episode)
    for i in (0, int(np.nonzero(ep_of == 1)[0][5]), len(pool) - 1):
        a = pool.anchor(i)
        others = np.nonzero(ep_of != ep_of[i])[0][:3]
        s = scorer.scores(a.meta, np.r_[i, others])
        assert abs(s[0] - 1.0) < 1e-5 and (s[1:] < s[0]).all()
    # Stage III only checks (D13): mining with it keeps the same clips in the same order
    from pathlib import Path

    import pandas as pd

    from simdex.anchors import AnchorConfig, episode_anchors
    from simdex.mine import mine
    from simdex.retrieval import RetrievalConfig

    anchors = episode_anchors(files[1][0], AnchorConfig(stride=10), encode=fake_encode)
    assert len(anchors) >= 3 and all(Path(a.meta["video"]).exists() for a in anchors)
    cfg = RetrievalConfig(k1=200, k2=20)
    checked, checked_union, _ = mine(pool, anchors, cfg, flow=scorer)
    plain, plain_union, _ = mine(pool, anchors, cfg)
    assert checked["s_flow"].notna().all()
    for x, y in ((checked, plain), (checked_union, plain_union)):
        cols = [c for c in y.columns if c not in ("s_flow", "r_flow")]
        pd.testing.assert_frame_equal(x[cols].reset_index(drop=True), y[cols].reset_index(drop=True))
