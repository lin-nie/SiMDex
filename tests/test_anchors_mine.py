"""Unit tests of robot anchors (simdex.anchors) and of the mining tables (simdex.mine)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from simdex import descriptor as D
from simdex import pool as P
from simdex.anchors import AnchorConfig, episode_anchors, window_hands
from simdex.mine import mine, union_table
from simdex.retrieval import RetrievalConfig

from test_pool import fake_encode, synth_episode


def test_window_hands():
    valid = np.ones((40, 2), bool)
    valid[10, 0] = False                       # left hand lost on frame 10
    wh = window_hands(valid, horizon=5)
    assert wh.shape == (35, 2)
    assert wh[:, 1].all()
    np.testing.assert_array_equal(np.nonzero(~wh[:, 0])[0], np.arange(5, 11))   # windows t..t+5 touching 10
    assert window_hands(np.ones((5, 2), bool), horizon=5).shape == (0, 2)


@pytest.fixture(scope="module")
def robot_file(tmp_path_factory):
    d = tmp_path_factory.mktemp("robot")
    segs = [{"start": 0, "end": 60, "text": "reach for the cup"}, {"start": 60, "end": 140, "text": "lift the cup"}]
    ep = synth_episode(3, T=150, task="move the cup", episode_id="robot/ep3", segments=segs, gap=(100, 104, 0))
    meta = json.loads(ep["meta_json"])
    meta["video"] = str(d / "missing.mp4")
    ep["meta_json"] = json.dumps(meta)
    f = d / "robot.simdex.npz"
    np.savez_compressed(f, **ep)
    return f


def test_episode_anchors_features_hands_and_text(robot_file):
    anchors = episode_anchors(robot_file, AnchorConfig(stride=1), encode=fake_encode)
    r = P.process_episode(robot_file, P.PoolConfig(mirror=False, require_both_hands=False), human=False)
    wh = window_hands(r["valid"])
    ts = np.array([a.meta["t"] for a in anchors])
    np.testing.assert_array_equal(ts, np.nonzero(wh.any(1))[0])            # D8: every frame with a hand
    f = D.stage2_features(r["wrist_pos"], r["wrist_rot"], r["p"], ts)
    for n in (0, 50, len(anchors) - 1):
        a = anchors[n]
        np.testing.assert_allclose(a.F_wr, f["F_wr"][n], atol=1e-6)
        np.testing.assert_allclose(a.w_tr, f["w_tr"][n], atol=1e-6)
        np.testing.assert_array_equal(a.hands, wh[a.meta["t"]])
    by_t = {a.meta["t"]: a for a in anchors}
    assert by_t[10].meta["text"] == "reach for the cup" and by_t[70].meta["text"] == "lift the cup"
    assert by_t[100].hands.tolist() == [False, True]                       # left hand lost on 100..103
    np.testing.assert_allclose(by_t[10].lang, fake_encode(["reach for the cup"])[0])
    assert by_t[10].meta["anchor_id"] == "robot/ep3:10"
    some = episode_anchors(robot_file, AnchorConfig(), frames=[5, 70, 9999], encode=fake_encode)
    assert [a.meta["t"] for a in some] == [5, 70]                          # frames without a window are dropped
    assert len(episode_anchors(robot_file, AnchorConfig(stride=30), encode=fake_encode)) == len(anchors[::30])


def test_robot_clips_are_speed_filtered_and_smoothed_within_runs_but_not_mirrored(tmp_path):
    """D19, against numbers worked out here: a left wrist 0.3 m off on frame 60 (9 m/s) drops frames
    59-61 of that hand; positions are smoothed by Savitzky-Golay, 9 frames, order 2, within each run of
    valid frames (never across the gap); the hands are never swapped. smooth_window=0 turns the
    smoothing off; AnchorConfig.paper() turns off both, as in the paper."""
    from scipy.signal import savgol_filter

    from test_pool import OPEN_LEFT, OPEN_RIGHT

    T = 120
    rng = np.random.default_rng(5)
    wave = 0.05 * np.sin(2 * np.pi * 0.5 * np.arange(T) / 30.0)[:, None]
    wp, ft = np.zeros((T, 2, 3)), np.zeros((T, 2, 5, 3))
    for h, (side, local) in enumerate(((1.0, OPEN_LEFT), (-1.0, OPEN_RIGHT))):
        wp[:, h] = np.array([0.4, 0.2 * side, 0.1]) + wave + rng.normal(0, 0.002, (T, 3))
        ft[:, h] = wp[:, h, None] + local[None] + rng.normal(0, 0.002, (T, 5, 3))
    wp[60, 0, 0] += 0.3                                                    # 9 m/s into and out of frame 60
    ep = synth_episode(5, T=T, task="move the cup", episode_id="robot/noisy")
    ep.update(wrist_pos=wp.astype(np.float32), fingertips=ft.astype(np.float32),
              wrist_rot=np.tile(np.eye(3, dtype=np.float32), (T, 2, 1, 1)))   # wrists that do not turn
    f = tmp_path / "noisy.simdex.npz"
    np.savez_compressed(f, **ep)
    wp, ft = ep["wrist_pos"].astype(np.float64), ep["fingertips"].astype(np.float64)
    swp, sft = wp.copy(), ft.copy()
    for h, runs in ((0, [(0, 59), (62, T)]), (1, [(0, T)])):
        for s, e in runs:
            swp[s:e, h] = savgol_filter(wp[s:e, h], 9, 2, axis=0)
            sft[s:e, h] = savgol_filter(ft[s:e, h], 9, 2, axis=0)

    def expect(a, t, wp, ft):
        k = np.arange(t + 1, t + 31)
        for h in range(2):
            np.testing.assert_allclose(a.F_wr[h], wp[k, h] - wp[t, h], atol=1e-6)
            np.testing.assert_allclose(a.F_ft[h], (ft[k, h] - wp[k, h, None]).reshape(30, 15), atol=1e-6)

    got = {a.meta["t"]: a for a in episode_anchors(f, AnchorConfig(), frames=[10, 40, 62], encode=fake_encode)}
    assert got[40].hands.tolist() == [False, True]                         # its next 30 frames hold 59-61
    for t in (10, 62):
        assert got[t].hands.tolist() == [True, True]
        expect(got[t], t, swp, sft)
    np.testing.assert_allclose(got[10].F_ft[0].reshape(30, 5, 3).mean(0), OPEN_LEFT, atol=0.002)   # left stays left
    raw = episode_anchors(f, AnchorConfig(smooth_window=0), frames=[10], encode=fake_encode)[0]
    expect(raw, 10, wp, ft)
    assert np.abs(raw.F_ft - got[10].F_ft).max() > 1e-3                    # the smoothing did something
    paper = {a.meta["t"]: a for a in episode_anchors(f, AnchorConfig.paper(), frames=[10, 40], encode=fake_encode)}
    assert paper[40].hands.tolist() == [True, True]                        # no speed filter: 59-61 stay
    for t in (10, 40):
        expect(paper[t], t, wp, ft)                                         # and no smoothing


@pytest.fixture(scope="module")
def small_pool(tmp_path_factory):
    d = tmp_path_factory.mktemp("minepool")
    files = []
    for i in range(6):
        f = d / f"h{i}.simdex.npz"
        np.savez_compressed(f, **synth_episode(10 + i, T=120, task=f"lift the cup {i}"))
        files.append(f)
    P.build_pool(files, d / "pool", P.PoolConfig(), human=True, workers=0, encode=fake_encode)
    return P.Pool(d / "pool")


def test_mine_tables(robot_file, small_pool):
    anchors = episode_anchors(robot_file, AnchorConfig(stride=40), encode=fake_encode)
    cfg = RetrievalConfig(k2=4)
    per_anchor, union, timings = mine(small_pool, anchors, cfg)
    assert len(per_anchor) == 4 * len(anchors)
    for col in ("anchor_id", "human_episode", "human_t", "mirrored", "rank", "rho", "r1_pose", "r1_lang",
                "s_wr", "r_wr", "s_amt", "r_amt", "s_lang", "r_lang", "s_flow", "r_flow", "path_R", "anchor_path_R"):
        assert col in per_anchor.columns, col
    assert per_anchor.groupby("anchor_id")["rank"].apply(lambda r: r.tolist() == [1, 2, 3, 4]).all()
    assert per_anchor["s_flow"].isna().all() and (per_anchor["r_flow"] == -1).all()   # no Stage III here
    # the union: each sample once, with its best rank and the number of anchors that found it
    assert union["sample"].is_unique
    assert set(union["sample"]) == set(per_anchor["sample"])
    best = per_anchor.groupby("sample")["rank"].min()
    assert (union.set_index("sample")["rank"] == best.loc[union["sample"]].values).all()
    assert union["n_anchors"].sum() == len(per_anchor)
    assert timings["anchors"] == len(anchors) and timings["stage1_s"]["n"] == len(anchors)


def test_mine_in_worker_processes_gives_the_same_tables(robot_file, small_pool):
    import pandas as pd

    from simdex.mine import mine_parallel

    anchors = episode_anchors(robot_file, AnchorConfig(stride=7), encode=fake_encode)
    cfg = RetrievalConfig(k1=50, k2=10)
    one, one_union, _ = mine(small_pool, anchors, cfg)
    many, many_union, _ = mine_parallel(small_pool.path, anchors, cfg, use_flow=False, workers=2, chunk=5)
    assert len(anchors) > 10 and len(one) > 0
    pd.testing.assert_frame_equal(one.reset_index(drop=True), many.reset_index(drop=True))
    pd.testing.assert_frame_equal(one_union.reset_index(drop=True), many_union.reset_index(drop=True))


def test_mine_k1_is_exact_when_given_and_grows_with_the_pool_otherwise(robot_file, small_pool, tmp_path, monkeypatch):
    import simdex.mine as M

    anchors = episode_anchors(robot_file, AnchorConfig(stride=40), encode=fake_encode)[:1]
    n = len(small_pool)
    _, _, t = mine(small_pool, anchors, RetrievalConfig(k1=10, k1_fraction=0.5, k2=4))
    assert t["n_candidates"] == min(max(10, round(0.5 * n)), n)
    monkeypatch.setattr(M, "episode_anchors",
                        lambda f, cfg, frames=None: episode_anchors(f, cfg, frames=frames, encode=fake_encode))
    args = ["--pool", str(small_pool.path), "--episode", str(robot_file), "--frames", "10", "--k2", "3"]
    M.main(args + ["--k1", "7", "--out", str(tmp_path / "given")])
    run = json.loads((tmp_path / "given" / "run.json").read_text())
    assert (run["retrieval_config"]["k1"], run["retrieval_config"]["k1_fraction"]) == (7, 0.0)
    assert run["timings"]["n_candidates"] == 7
    M.main(args + ["--out", str(tmp_path / "default")])
    run = json.loads((tmp_path / "default" / "run.json").read_text())
    assert run["retrieval_config"]["k1_fraction"] == RetrievalConfig().k1_fraction > 0
    assert run["timings"]["n_candidates"] == min(10_000, n)
    from simdex.figures import run_report_markdown

    assert f"K_I {min(10_000, n):,}," in run_report_markdown(tmp_path / "default")   # as used, not as asked


def test_union_table_tie_break():
    import pandas as pd

    pa = pd.DataFrame({"sample": [7, 7, 8], "rank": [2, 2, 1], "rho": [9, 5, 3], "anchor_id": ["a", "b", "a"]})
    u = union_table(pa)
    assert u["sample"].tolist() == [8, 7]
    assert u.set_index("sample").loc[7, "anchor_id"] == "b"                # same rank: smaller rank sum wins
    assert u.set_index("sample").loc[7, "n_anchors"] == 2
