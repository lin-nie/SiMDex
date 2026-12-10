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


def test_union_table_tie_break():
    import pandas as pd

    pa = pd.DataFrame({"sample": [7, 7, 8], "rank": [2, 2, 1], "rho": [9, 5, 3], "anchor_id": ["a", "b", "a"]})
    u = union_table(pa)
    assert u["sample"].tolist() == [8, 7]
    assert u.set_index("sample").loc[7, "anchor_id"] == "b"                # same rank: smaller rank sum wins
    assert u.set_index("sample").loc[7, "n_anchors"] == 2
