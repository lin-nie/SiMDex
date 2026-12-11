"""Stage I on large pools ranks only the samples that can reach the top K_I, on several threads, and
Stage II scores many candidates on several threads: both must give exactly the plain results."""
from __future__ import annotations

import numpy as np
import pytest

from simdex import retrieval as Rt
from simdex.pool import Pool, instruction_pairs
from simdex.retrieval import Anchor, RetrievalConfig


class PairPool:
    """A pool with per-sample poses and instruction pairs, as simdex.pool.Pool keeps them."""
    lang_pair_sims = Pool.lang_pair_sims

    def __init__(self, phat, sample_text, text_emb, sample_episode, feats=None):
        self.phat, self.sample_text, self.text_emb, self.sample_episode = phat, sample_text, text_emb, sample_episode
        self._lang_pairs, self._lang_pair_of, self._lang_pair_count = instruction_pairs(sample_text, sample_episode)
        self.feats = feats

    def stage2_features(self, idx):
        return {k: v[idx] for k, v in self.feats.items()}


def make(n=4000, texts=5, episodes=60, seed=0, nan=0, dup=0):
    rng = np.random.default_rng(seed)
    phat = rng.normal(size=(n, 2, 15)).astype(np.float32)
    phat /= np.linalg.norm(phat, axis=-1, keepdims=True)
    if dup:                                             # exact pose ties
        phat[rng.choice(n, dup, replace=False)] = phat[rng.choice(n, 1)]
    if nan:
        phat[rng.choice(n, nan, replace=False), 0, 0] = np.nan
    ep = np.sort(rng.integers(0, episodes, n))
    first = rng.integers(0, texts, episodes)
    second = np.where(rng.random(episodes) < 0.3, rng.integers(0, texts, episodes), -1)
    sample_text = np.stack([first[ep], second[ep]], 1).astype(np.int32)
    emb = rng.normal(size=(texts, 384)).astype(np.float32)
    emb[1] = emb[0]                                     # two instructions with the same embedding
    emb /= np.linalg.norm(emb, axis=-1, keepdims=True)
    feats = {"F_wr": rng.normal(size=(n, 2, 30, 3)), "F_ft": rng.normal(size=(n, 2, 30, 15)),
             "w_tr": np.abs(rng.normal(size=(n, 2, 10))), "w_rot": np.abs(rng.normal(size=(n, 2, 10)))}
    return PairPool(phat, sample_text, emb, ep, feats)


def anchor(pool, i, hands=(True, True), lang=None):
    phat = np.nan_to_num(pool.phat[i])
    return Anchor(phat=phat, hands=np.array(hands), lang=pool.text_emb[0] if lang is None else lang,
                  F_wr=pool.feats["F_wr"][i], F_ft=pool.feats["F_ft"][i], w_tr=pool.feats["w_tr"][i],
                  w_rot=pool.feats["w_rot"][i])


def reference_stage1(pool, a, k1):
    """Stage I as it was before the bounded version (min ties): every sample ranked."""
    hands = np.nonzero(a.hands)[0]
    P = pool.phat if hands.size == pool.phat.shape[1] else pool.phat[:, hands, :]
    diff = P - a.phat[None, hands, :].astype(pool.phat.dtype)
    d_pose = np.sqrt((diff.astype(np.float32, copy=False) ** 2).sum(-1)).sum(-1)
    ps, pair_of, counts = pool.lang_pair_sims(pool.text_emb @ a.lang)
    r_lang = Rt.group_competition_rank(ps, counts, descending=True)[pair_of]
    r_pose = Rt.competition_rank_sorted(d_pose, descending=False)
    cand = Rt.top_k_ordered(Rt.rrf(r_pose, r_lang, RetrievalConfig()), k1, r_pose)
    return cand, d_pose[cand], r_pose[cand], r_lang[cand]


def same(x, y):
    assert x.keys() == y.keys()
    for k in x:
        np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]), err_msg=k)
        assert np.asarray(x[k]).dtype == np.asarray(y[k]).dtype, k


@pytest.fixture
def small_blocks(monkeypatch):
    monkeypatch.setattr(Rt, "BLOCK", 512)              # many blocks and threads on a small pool
    monkeypatch.setattr(Rt, "STAGE2_BLOCK", 64)


def test_instruction_pairs_as_np_unique():
    for pool in (make(seed=1), make(n=500, texts=3, episodes=7, seed=2)):
        want = np.unique(pool.sample_text, axis=0, return_inverse=True, return_counts=True)
        got = instruction_pairs(pool.sample_text, pool.sample_episode)
        for w, g in zip(want, got):
            np.testing.assert_array_equal(w.ravel(), np.asarray(g).ravel())
    st = np.array([[0, -1], [1, -1], [0, -1]], np.int32)     # one episode, two pairs: np.unique itself
    pairs, of, cnt = instruction_pairs(st, np.zeros(3, np.int64))
    assert pairs.tolist() == [[0, -1], [1, -1]] and of.tolist() == [0, 1, 0] and cnt.tolist() == [2, 1]


@pytest.mark.parametrize("ties", Rt.LANG_TIES)
@pytest.mark.parametrize("seed,nan,dup,hands,w", [(0, 0, 0, (True, True), (0.5, 0.5)),
                                                   (1, 7, 40, (True, True), (0.5, 0.5)),
                                                   (2, 0, 25, (True, False), (0.7, 0.3)),
                                                   (3, 3, 0, (False, True), (0.2, 0.8))])
def test_bounded_stage1_is_exact(small_blocks, monkeypatch, ties, seed, nan, dup, hands, w):
    pool = make(seed=seed, nan=nan, dup=dup)
    ran = []
    bounded = Rt._stage1_bounded

    def spy(*args, **kw):
        out = bounded(*args, **kw)
        ran.append(out is not None)
        return out

    monkeypatch.setattr(Rt, "_stage1_bounded", spy)
    for i, threads in ((5, 1), (77, 4)):
        cfg = RetrievalConfig(k1=40, k1_fraction=0.0, lang_ties=ties, w_pose=w[0], w_lang=w[1], threads=threads)
        a = anchor(pool, i, hands, lang=pool.text_emb[seed % 5])
        plain = Rt.stage1(pool, a, cfg, bounded=False)
        fast = Rt.stage1(pool, a, cfg, bounded=True)
        same(plain, fast)
        auto = Rt.stage1(pool, a, cfg)                     # 4 R < n: the bounded path by itself
        same(plain, auto)
        if ties == "min":
            cand, d, rp, rl = reference_stage1(pool, a, 40) if w == (0.5, 0.5) else (None,) * 4
            if cand is not None:
                for x, y in ((cand, fast["cand"]), (d, fast["d_pose"]), (rp, fast["r_pose"]), (rl, fast["r_lang"])):
                    np.testing.assert_array_equal(x, y)
    assert ran == [True] * 4                                # the bounded path ran, it did not fall back


def tied_at(n, tie_at, n_tied, quantize, seed):
    """A pool where n_tied samples share the pose at rank tie_at from sample 0's pose, so that one block
    of equal pose ranks lies across the place where the bounded Stage I can stop; with quantize, poses
    on a coarse grid give many more equal distances."""
    pool = make(n=n, texts=40, episodes=300, seed=seed)
    phat, q = pool.phat, pool.phat[0].copy()
    if quantize:
        phat = np.round(phat * 2) / 2
        phat = (phat / np.maximum(np.linalg.norm(phat, axis=-1, keepdims=True), 1e-8)).astype(np.float32)
    d = np.sqrt(((phat - q[None]) ** 2).sum(-1)).sum(-1)
    target = phat[np.argsort(d)[tie_at]].copy()
    phat[np.random.default_rng(seed + 100).choice(np.arange(1, n), n_tied, replace=False)] = target
    pool.phat = phat
    return pool, q


@pytest.mark.parametrize("tie_at,n_tied,quantize", [(50, 300, False), (140, 2000, True), (141, 300, True),
                                                    (142, 2000, False), (260, 300, False), (261, 2000, True),
                                                    (262, 300, True), (500, 2000, False)])
def test_bounded_stage1_is_exact_with_ties_across_its_cut(small_blocks, monkeypatch, tie_at, n_tied, quantize):
    """Hundreds of samples at one pose distance around where the bounded Stage I stops, many equal
    distances, one-sided weights, one hand: still exactly the plain Stage I."""
    ran = []
    bounded = Rt._stage1_bounded

    def spy(*args, **kw):
        out = bounded(*args, **kw)
        ran.append(out is not None)
        return out

    monkeypatch.setattr(Rt, "_stage1_bounded", spy)
    pool, q = tied_at(6000, tie_at, n_tied, quantize, seed=tie_at + n_tied)
    for ties in Rt.LANG_TIES:
        for w in ((0.5, 0.5), (0.9, 0.1), (0.1, 0.9), (0.0, 1.0), (1.0, 0.0)):
            for hands in ((True, True), (False, True)):
                for k1 in (40, 100):
                    cfg = RetrievalConfig(k1=k1, k1_fraction=0.0, lang_ties=ties, w_pose=w[0], w_lang=w[1], threads=3)
                    a = Anchor(phat=q, hands=np.array(hands), lang=pool.text_emb[3], F_wr=None, F_ft=None,
                               w_tr=None, w_rot=None)
                    same(Rt.stage1(pool, a, cfg, bounded=False), Rt.stage1(pool, a, cfg, bounded=True))
    assert len(ran) >= 50 and all(ran)                      # the bounded path ran, it did not fall back


def test_k1_fraction_and_paper():
    cfg = RetrievalConfig()                                          # the default grows with the pool (D18)
    assert cfg.k1_fraction == Rt.K1_SHARE == 0.015729
    assert Rt.stage1_size(cfg, 635_756) == 10_000 and Rt.stage1_size(cfg, 68_361_097) == 1_075_252
    assert Rt.stage1_size(cfg, 21_009) == 10_000                     # never below k1
    assert Rt.stage1_size(RetrievalConfig(k1=40, k1_fraction=0.0), 68_361_097) == 40
    assert Rt.stage1_size(RetrievalConfig.paper(k1_fraction=0.5), 10**6) == 10**6 // 2
    p = RetrievalConfig.paper()
    assert (p.k1_fraction, p.lang_ties, p.stage2_ties, p.k1) == (0.0, "min", "min", 10_000)
    assert Rt.stage1_size(p, 68_361_097) == 10_000


def test_stage1_reuses_its_big_arrays_safely(small_blocks, monkeypatch):
    monkeypatch.setattr(Rt, "BUFFER_MIN", 0)                # every pool reuses them here
    pool = make(seed=5, nan=7, dup=30)
    cfg = RetrievalConfig(k1=40, k1_fraction=0.0, threads=3)
    a1, a2 = anchor(pool, 3), anchor(pool, 50, hands=(False, True))
    fresh = {}
    monkeypatch.setattr(Rt, "BUFFER_MIN", 10**12)          # new arrays: the reference
    for name, a in (("a1", a1), ("a2", a2)):
        fresh[name] = (Rt.stage1(pool, a, cfg, bounded=True), Rt.stage1(pool, a, cfg, bounded=False))
    monkeypatch.setattr(Rt, "BUFFER_MIN", 0)
    first = Rt.stage1(pool, a1, cfg, bounded=True)
    kept = {k: np.copy(v) for k, v in first.items()}
    second = Rt.stage1(pool, a2, cfg, bounded=True)         # the same two arrays again
    same(first, kept)                                       # the first result does not share them
    same(first, fresh["a1"][0])
    same(second, fresh["a2"][0])
    same(Rt.stage1(pool, a2, cfg, bounded=False), fresh["a2"][1])
    entry = Rt._BUFFERS[pool]
    with Rt.stage1_buffers(pool, pool.phat.shape[0]) as (d1, s1):
        assert d1 is entry[1] and s1 is entry[2]
        with Rt.stage1_buffers(pool, pool.phat.shape[0]) as (d2, s2):    # a second search at the same time
            assert d2 is not d1 and s2 is not s1
    assert entry[0].acquire(blocking=False)                 # released again
    entry[0].release()


def test_kth_smallest_over_sorted_parts():
    rng = np.random.default_rng(3)
    for trial in range(20):
        x = (rng.random(rng.integers(1, 400)) * rng.choice([1e-6, 1.0, 1e6])).astype(np.float32)
        x[rng.random(x.size) < 0.3] = x[0]                                  # duplicates
        x[rng.random(x.size) < 0.1] = np.nan
        x[rng.random(x.size) < 0.05] = np.inf
        x[rng.random(x.size) < 0.05] = 0.0
        if trial % 3 == 1:
            x = -x                                                          # not distances: the sort path
        if trial % 3 == 2:
            x = x.astype(np.float64)                                        # not float32: the sort path
        parts = [np.sort(c) for c in np.array_split(x, rng.integers(1, 6))]
        finite = np.sort(x[~np.isnan(x)])
        for k in range(1, x.size + 2):
            got = Rt.kth_smallest(parts, k)
            if k > finite.size:
                assert got is None
            else:
                assert got == finite[k - 1] and got.dtype == x.dtype, (trial, k)


def test_recall_bound():
    assert Rt.recall_bound(RetrievalConfig(), 10_000) == 2 * 10_000 + 61
    assert Rt.recall_bound(RetrievalConfig(w_pose=0.0, lang_ties="average"), 100) is None


def test_language_ties():
    sim = np.array([0.9, 0.9, 0.9, 0.5, 0.5, 0.1])
    d = np.array([3.0, 1.0, 2.0, 0.5, 0.5, 9.0])
    assert Rt.lang_rank(sim, d, "min").tolist() == [1, 1, 1, 4, 4, 6]
    assert Rt.lang_rank(sim, d, "average").tolist() == [2, 2, 2, 4.5, 4.5, 6]
    assert Rt.lang_rank(sim, d, "pose").tolist() == [3, 1, 2, 4, 4, 6]   # closer in pose first; true ties share
    ps, cnt = np.array([0.9, 0.5, 0.9]), np.array([2, 3, 1])           # two pairs share 0.9
    assert Rt.pair_lang_rank(ps, cnt, "average").tolist() == [2, 5, 2]


@pytest.mark.parametrize("ties", ("min", "average"))
def test_threaded_stage2_is_exact(small_blocks, ties):
    pool = make(seed=4)
    a = anchor(pool, 11)
    cfg1 = RetrievalConfig(k1=900, k1_fraction=0.0, stage2_ties=ties, threads=1)
    cfg4 = RetrievalConfig(k1=900, k1_fraction=0.0, stage2_ties=ties, threads=4)
    s1 = Rt.stage1(pool, a, cfg1)
    assert s1["cand"].size == 900
    same(Rt.component_scores(pool, a, s1["cand"], cfg1), Rt.component_scores(pool, a, s1["cand"], cfg4))
    same(Rt.stage2(pool, a, s1, cfg1), Rt.stage2(pool, a, s1, cfg4))
