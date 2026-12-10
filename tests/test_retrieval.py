"""Unit tests of Stage I and Stage II on a hand-made pool with known answers."""
from __future__ import annotations

import numpy as np
import pytest

from simdex import retrieval as Rt
from simdex.retrieval import Anchor, RetrievalConfig


def test_competition_rank():
    v = np.array([3.0, 1.0, 2.0, 2.0])
    assert Rt.competition_rank(v, descending=True).tolist() == [1, 4, 2, 2]
    assert Rt.competition_rank(v, descending=False).tolist() == [4, 1, 2, 2]


def test_rrf_values():
    cfg = RetrievalConfig()
    assert np.isclose(Rt.rrf(np.array([1]), np.array([1]), cfg)[0], 1 / 61)
    assert np.isclose(Rt.rrf(np.array([1]), np.array([10_000]), cfg)[0], 0.5 / 61 + 0.5 / 10_060)


def test_top_k_ordered_ties():
    s = np.array([0.5, 0.9, 0.5, 0.5, 0.1])
    tb = np.array([3, 0, 1, 2, 0])
    assert Rt.top_k_ordered(s, 3, tb).tolist() == [1, 2, 3]   # 0.9, then ties ordered by tb
    assert Rt.top_k_ordered(s, 10, tb).tolist() == [1, 2, 3, 0, 4]
    assert Rt.top_k_ordered(np.array([1.0, 1.0, 1.0]), 2).tolist() == [0, 1]  # then by index


def test_dedup_by_group():
    order = np.array([5, 3, 1, 4, 0])
    group = np.array([9, 0, 6, 7, 8, 7])   # samples 5 and 3 share group 7
    assert Rt.dedup_by_group(order, group, 10).tolist() == [5, 1, 4, 0]
    assert Rt.dedup_by_group(order, group, 2).tolist() == [5, 1]


class FakePool:
    """Pool with per-sample features given directly."""

    def __init__(self, phat, sample_text, text_emb, feats, sample_episode):
        self.phat = phat
        self.sample_text = sample_text
        self.text_emb = text_emb
        self.feats = feats
        self.sample_episode = sample_episode

    def sample_lang_sim(self, sim_text):
        return sim_text[self.sample_text]

    def stage2_features(self, idx):
        return {k: v[idx] for k, v in self.feats.items()}


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def make_pool(M=12, seed=0):
    rng = np.random.default_rng(seed)
    phat = unit(rng.normal(size=(M, 2, 15))).astype(np.float32)
    text_emb = unit(rng.normal(size=(3, 384))).astype(np.float32)
    feats = {"F_wr": rng.normal(size=(M, 2, 30, 3)), "F_ft": rng.normal(size=(M, 2, 30, 15)),
             "w_tr": np.abs(rng.normal(size=(M, 2, 10))), "w_rot": np.abs(rng.normal(size=(M, 2, 10)))}
    sample_text = np.arange(M) % 3
    sample_episode = np.arange(M) // 2          # two samples per episode
    return FakePool(phat, sample_text, text_emb, feats, sample_episode)


def anchor_from(pool, i, hands=(True, True)):
    f = pool.stage2_features(np.array([i]))
    return Anchor(phat=pool.phat[i], hands=np.array(hands), lang=pool.text_emb[pool.sample_text[i]],
                  F_wr=f["F_wr"][0], F_ft=f["F_ft"][0], w_tr=f["w_tr"][0], w_rot=f["w_rot"][0])


def test_stage1_pose_and_language_ranks():
    pool = make_pool()
    a = anchor_from(pool, 4)
    s1 = Rt.stage1(pool, a, RetrievalConfig(k1=5))
    assert s1["cand"][0] == 4                              # itself: pose rank 1, language rank 1
    assert s1["r_pose"][0] == 1 and s1["r_lang"][0] == 1
    # every sample with the same text shares language rank 1 (competition ranking)
    same = np.nonzero(pool.sample_text == pool.sample_text[4])[0]
    sim = pool.text_emb @ a.lang
    r_lang = Rt.competition_rank(sim[pool.sample_text], descending=True)
    assert np.all(r_lang[same] == 1)
    assert r_lang.max() <= pool.phat.shape[0]
    # brute-force RRF agrees with the returned order
    d = np.linalg.norm(pool.phat - a.phat[None], axis=-1).sum(-1)
    r_pose = Rt.competition_rank(d, descending=False)
    s = 0.5 / (60 + r_pose) + 0.5 / (60 + r_lang)
    expect = sorted(range(len(s)), key=lambda i: (-s[i], r_pose[i], i))[:5]
    assert s1["cand"].tolist() == expect


def test_stage1_single_hand_anchor():
    pool = make_pool()
    a = anchor_from(pool, 7, hands=(False, True))
    a.phat = a.phat.copy()
    a.phat[0] = 0.0          # the missing hand carries no information
    s1 = Rt.stage1(pool, a, RetrievalConfig(k1=3))
    d = np.linalg.norm(pool.phat[:, 1] - pool.phat[7, 1], axis=-1)
    assert s1["d_pose"][0] == 0 and np.isclose(np.sort(d)[0], 0)


@pytest.mark.parametrize("cfg", [RetrievalConfig.paper(k1=12, k2=4), RetrievalConfig(k1=12, k2=4)],
                         ids=["paper", "default"])
def test_stage2_rank_sum_and_dedup(cfg):
    pool = make_pool()
    a = anchor_from(pool, 6)
    s1 = Rt.stage1(pool, a, cfg)
    res = Rt.stage2(pool, a, s1, cfg)
    assert res["sample"][0] == 6                    # itself: rank 1 in every component
    assert res["rho"][0] == len(cfg.components)
    eps = pool.sample_episode[res["sample"]]
    assert len(set(eps)) == len(eps) == 4           # one sample per episode, K_II entries
    # brute force: rank sum over the candidates, then dedup
    sims = Rt.component_scores(pool, a, s1["cand"], cfg)
    sims["lang"] = s1["sim_lang"]
    ranks = {c: Rt.competition_rank(sims[c], descending=True) for c in cfg.components}
    rho = sum(ranks.values())
    order = sorted(range(len(rho)), key=lambda i: (rho[i], s1["r_recall"][i], i))
    seen, expect = set(), []
    for i in order:
        e = pool.sample_episode[s1["cand"][i]]
        if e not in seen:
            seen.add(e)
            expect.append(s1["cand"][i])
    assert res["sample"].tolist() == expect[:4]
    assert np.all(np.diff(res["r_final"]) == 1)


def test_component_scores_sum_over_hands():
    """With equal hand weights (the paper) every component is the sum of the two one-hand scores."""
    pool = make_pool()
    cfg = RetrievalConfig.paper()
    a = anchor_from(pool, 0)
    both = Rt.component_scores(pool, a, np.arange(12), cfg)
    a.hands = np.array([True, False])
    left = Rt.component_scores(pool, a, np.arange(12), cfg)
    a.hands = np.array([False, True])
    right = Rt.component_scores(pool, a, np.arange(12), cfg)
    for c in ("wr", "ft", "tr", "rot", "amt"):
        assert np.allclose(both[c], left[c] + right[c]), c
    assert np.isclose(both["ft"][0], 2.0) and np.isclose(both["tr"][0], 2.0) and both["amt"][0] == 0.0


def test_path_length_and_hand_weights():
    line = np.zeros((30, 3))
    line[:, 0] = 0.01 * np.arange(1, 31)                # 1 cm per step along x
    zig = line.copy()
    zig[1::2, 1] = 0.01                                 # sideways and back on alternate steps
    assert np.isclose(Rt.path_length(line), 0.30)
    assert Rt.path_length(zig) > Rt.path_length(line)
    assert np.isclose(Rt.path_length(np.zeros((30, 3))), 0.0)
    cfg = RetrievalConfig(activity_floor=0.005)
    w = Rt.hand_weights(np.array([0.0, 0.1]), cfg)
    np.testing.assert_allclose(w, [2 * 0.005 / 0.11, 2 * 0.105 / 0.11])
    np.testing.assert_allclose(Rt.hand_weights(np.array([0.0, 0.1]), RetrievalConfig.paper()), [1.0, 1.0])
    with pytest.raises(ValueError):
        Rt.hand_weights(np.array([0.1]), RetrievalConfig(hand_weighting="nope"))


def _motion_pool(moves):
    """Samples whose two wrists go straight along the given 3-vectors (per hand), 30 equal steps."""
    M = len(moves)
    F_wr = np.zeros((M, 2, 30, 3))
    for i, (l, r) in enumerate(moves):
        F_wr[i, 0] = np.outer(np.arange(1, 31) / 30, l)
        F_wr[i, 1] = np.outer(np.arange(1, 31) / 30, r)
    rng = np.random.default_rng(0)
    feats = {"F_wr": F_wr, "F_ft": np.ones((M, 2, 30, 15)) + 0.01 * rng.normal(size=(M, 2, 30, 15)),
             "w_tr": np.ones((M, 2, 10)), "w_rot": np.ones((M, 2, 10))}
    return FakePool(unit(np.ones((M, 2, 15))).astype(np.float32), np.zeros(M, int), unit(np.ones((1, 384))),
                    feats, np.arange(M))


def test_resting_hand_direction_counts_little_and_amt_compares_how_far():
    rest_a, rest_b = np.array([0.002, 0.0, 0.0]), np.array([0.0, 0.002, 0.0])   # 2 mm of drift
    reach = np.array([0.0, 0.0, 0.15])
    pool = _motion_pool([
        (rest_a, reach),             # 0: the anchor
        (rest_b, reach),             # 1: same reach; the resting hand drifts another way
        (rest_a, -reach),            # 2: same drift; the moving hand goes the opposite way
        (-rest_a, reach),            # 3: opposite drift; same reach
        (reach, reach),              # 4: both hands move
    ])
    a = anchor_from(pool, 0)
    cand = np.arange(1, 5)
    equal = Rt.component_scores(pool, a, cand, RetrievalConfig.paper())
    act = Rt.component_scores(pool, a, cand, RetrievalConfig())
    np.testing.assert_allclose(equal["wr"][:3], [1.0, 0.0, 0.0], atol=1e-9)   # the drift counts as much as the reach
    assert act["wr"][2] > 1.8 and act["wr"][1] < -1.8                         # activity weights: the reach decides
    np.testing.assert_allclose(act["amt"][:3], 0.0, atol=1e-12)               # same path lengths
    assert act["amt"][3] < -3.0                                               # the resting hand moves: far off
    np.testing.assert_allclose(act["path"][:, 1], 0.15)


def test_stage2_language_component_and_unknown_component():
    pool = make_pool()
    a = anchor_from(pool, 6)
    cfg = RetrievalConfig(k1=12, k2=12)
    s1 = Rt.stage1(pool, a, cfg)
    res = Rt.stage2(pool, a, s1, cfg)
    order = np.argsort(res["sample"])
    want = Rt.competition_rank(s1["sim_lang"], descending=True)
    got = dict(zip(res["sample"].tolist(), res["r_lang"].tolist()))
    # the language rank among the candidates enters the rank sum (D17)
    assert all(got[c] == r for c, r in zip(s1["cand"].tolist(), want.tolist()) if c in got)
    assert order.size == len(set(pool.sample_episode))
    # Stage I ranks are kept apart, as ranks among all samples
    pos = {c: k for k, c in enumerate(s1["cand"].tolist())}
    assert [s1["r_lang"][pos[c]] for c in res["sample"].tolist()] == res["r1_lang"].tolist()
    big = dict(s1, r_lang=s1["r_lang"] + 1000, r_pose=s1["r_pose"] + 1000)   # as if the pool were larger
    rb = Rt.stage2(pool, a, big, cfg)
    n = s1["cand"].size
    assert rb["r_lang"].max() <= n and rb["r_ft"].max() <= n       # Stage II ranks: among the candidates
    assert rb["r1_lang"].min() > 1000 and rb["r1_pose"].min() > 1000
    with pytest.raises(ValueError):
        Rt.stage2(pool, a, s1, RetrievalConfig(components=("wr", "speed")))


def test_fast_rank_helpers_match_competition_rank():
    rng = np.random.default_rng(3)
    for n in (1, 2, 50, 3000):
        v = (rng.integers(0, 25, n) / 7).astype(np.float32)
        for desc in (True, False):
            np.testing.assert_array_equal(Rt.competition_rank_sorted(v, desc), Rt.competition_rank(v, desc))
    vals = np.array([0.5, 0.9, 0.5, -np.inf, 0.1], np.float32)
    counts = np.array([3, 1, 2, 5, 4])
    full = np.repeat(vals, counts)
    np.testing.assert_array_equal(np.repeat(Rt.group_competition_rank(vals, counts), counts),
                                  Rt.competition_rank(full, descending=True))
