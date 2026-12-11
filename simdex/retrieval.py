"""Stage I (Recall) and Stage II (Ranking) of the SiMDex cascade (Sec. 3.2, App. A.2-A.3).

Both stages use only cached features; nothing here touches video. Stage III
(optical-flow re-ranking, verification only) lives in ``simdex.flow``.

Ranks follow one rule everywhere: competition ranking, rank = 1 + the number of
targets that are strictly better. Tied targets share a rank (see DEVIATIONS.md, D7).

Large pools: K_I grows with the pool beyond the EgoDex test split's size (D18). Stage I computes the
pose distance of every sample in blocks on several threads and then ranks only the samples that can
reach its top K_I (stage1); Stage II scores many candidates in blocks on several threads. Both give
exactly the results of the plain computation, whatever the threads.
"""
from __future__ import annotations

import math
import os
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from . import descriptor as D


STAGE2_COMPONENTS = ("wr", "ft", "tr", "rot", "amt", "lang")
LANG_TIES = ("min", "average", "pose")
# K_I grows with the pool (D18): the share that the paper's 10,000 candidates are of the EgoDex test
# split's 635,756 samples, so pools up to that size keep 10,000 and the whole of EgoDex gets 1,075,252.
K1_SHARE = 0.015729
# Blocks of Stage II small enough that every temporary array stays under 4 MiB: numpy asks the kernel
# for huge pages for larger ones, and on a busy server getting them stalled searches of all of EgoDex
# by seconds (16 threads: 2.3 s with 1,024 candidates a block; 8-14 s with 4,096).
BLOCK = 1 << 16                  # pool samples per block of Stage I's threaded scans
STAGE2_BLOCK = 1 << 10           # candidates per block of Stage II's threaded scoring
BUFFER_MIN = 1 << 22             # pools of this many samples or more reuse Stage I's two big arrays


@dataclass
class RetrievalConfig:
    kappa: float = 60.0          # reciprocal-rank-fusion constant
    w_pose: float = 0.5          # RRF weights of the pose and language rankings
    w_lang: float = 0.5
    k1: int = 10_000             # Stage I candidates per anchor (at least; see k1_fraction)
    k2: int = 100                # Stage II shortlist per anchor (after per-episode deduplication)
    # Stage II components, equal weight in the rank sum. The paper's four are wr, ft, tr, rot;
    # amt (how far each wrist moves) and lang (the Stage I language similarity) are ours (D16, D17).
    components: tuple = ("wr", "ft", "tr", "rot", "amt", "lang")
    # "activity": wr, tr and rot of the two hands are weighted by the anchor's share of wrist path
    # per hand, so a resting hand's direction noise counts little (D16); "equal": plain sum (paper).
    hand_weighting: str = "activity"
    activity_floor: float = 0.005  # m added to every 1-s wrist path before weighting or comparing (D16)
    # Language ranks of clips that share an instruction (D7): "min", the best rank for all of them
    # (competition ranking); "average", the mean of the places they hold; "pose", in the order of
    # their pose distance (their instruction first, then pose).
    lang_ties: str = "min"
    stage2_ties: str = "min"       # ties within a Stage II component: "min" or "average"
    k1_fraction: float = K1_SHARE  # > 0: K_I is this share of the pool when that is more than k1 (D18)
    threads: int = 0               # CPU threads for large pools; 0: up to 16. Results do not depend on it

    @classmethod
    def paper(cls, **kw) -> "RetrievalConfig":
        """The paper's settings, each written out: reciprocal-rank fusion with kappa 60 and weights 0.5 and
        0.5; K_I = 10,000 whatever the pool's size (D18); K_II = 100; Stage II with the four components,
        both hands summed with equal weight (D16, D17). Ties, which the paper leaves open, as in the
        defaults (D7)."""
        return cls(**{"kappa": 60.0, "w_pose": 0.5, "w_lang": 0.5, "k1": 10_000, "k2": 100,
                      "components": ("wr", "ft", "tr", "rot"), "hand_weighting": "equal", "lang_ties": "min",
                      "stage2_ties": "min", "k1_fraction": 0.0, **kw})


def stage1_size(cfg: RetrievalConfig, n_samples: int) -> int:
    """K_I for a pool of n_samples: cfg.k1, or with cfg.k1_fraction, that share of the pool if larger."""
    if cfg.k1_fraction > 0:
        return max(cfg.k1, int(round(cfg.k1_fraction * n_samples)))
    return cfg.k1


def _cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:                                    # not Linux
        return os.cpu_count() or 1


def n_threads(cfg: RetrievalConfig, n_rows: int, block: int | None = None) -> int:
    block = BLOCK if block is None else block
    want = cfg.threads if cfg.threads > 0 else min(16, _cpus())
    return max(1, min(want, -(-n_rows // block)))


def _spans(n: int, block: int) -> list[tuple[int, int]]:
    return [(lo, min(lo + block, n)) for lo in range(0, n, max(1, block))]


def _map(fn, items: list, threads: int) -> list:
    if threads <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(min(threads, len(items))) as ex:
        return list(ex.map(fn, items))


_BUFFERS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_BUFFERS_LOCK = threading.Lock()


@contextmanager
def stage1_buffers(pool, n: int):
    """Two float32 arrays of n samples for Stage I (pose distances, sorted parts), kept with the pool
    and reused by its next search: new arrays this large cost page faults on every search. One search
    at a time uses them; a search at the same time, or a small pool, gets new arrays."""
    entry = None
    if n >= BUFFER_MIN:
        try:
            with _BUFFERS_LOCK:
                entry = _BUFFERS.get(pool)
                if entry is None or entry[1].size != n:
                    entry = (threading.Lock(), np.empty(n, np.float32), np.empty(n, np.float32))
                    _BUFFERS[pool] = entry
        except TypeError:                                   # a pool object that takes no weak reference
            entry = None
    if entry is not None and entry[0].acquire(blocking=False):
        try:
            yield entry[1], entry[2]
        finally:
            entry[0].release()
    else:
        yield np.empty(n, np.float32), np.empty(n, np.float32)


def path_length(F_wr: np.ndarray) -> np.ndarray:
    """Wrist path length over the window from F_wr (..., H, 3) (positions relative to the start)."""
    z = np.zeros(F_wr.shape[:-2] + (1, 3), F_wr.dtype)
    return np.linalg.norm(np.diff(np.concatenate([z, F_wr], axis=-2), axis=-2), axis=-1).sum(-1)


def hand_weights(a_path: np.ndarray, cfg: "RetrievalConfig") -> np.ndarray:
    """Per-hand weights of the direction components for the anchor's used hands."""
    if cfg.hand_weighting == "equal":
        return np.ones_like(a_path)
    if cfg.hand_weighting != "activity":
        raise ValueError(f"unknown hand_weighting {cfg.hand_weighting!r}")
    w = a_path + cfg.activity_floor
    return w / w.sum() * w.size


def competition_rank(values: np.ndarray, descending: bool) -> np.ndarray:
    """1 + number of entries strictly better (larger if descending, smaller otherwise)."""
    v = np.asarray(values)
    s = np.sort(v)
    if descending:
        return (v.size - np.searchsorted(s, v, side="right") + 1).astype(np.int64)
    return (np.searchsorted(s, v, side="left") + 1).astype(np.int64)


def competition_rank_sorted(values: np.ndarray, descending: bool) -> np.ndarray:
    """Same result as competition_rank, from one stable argsort (faster for large arrays)."""
    v = np.asarray(values)
    key = -v if descending else v
    order = np.argsort(key, kind="stable")
    sk = key[order]
    n = v.size
    new = np.ones(n, bool)
    new[1:] = sk[1:] != sk[:-1]
    first = np.maximum.accumulate(np.where(new, np.arange(n), 0))
    r = np.empty(n, np.int64)
    r[order] = first + 1
    return r


def group_competition_rank(values: np.ndarray, counts: np.ndarray, descending: bool = True) -> np.ndarray:
    """Competition rank of each group value among all members: rank = 1 + number of members (groups
    weighted by `counts`) whose value is strictly better. Used for the language ranks, where every
    sample of one instruction (pair) shares a value."""
    v = np.asarray(values)
    key = -v if descending else v
    order = np.argsort(key, kind="stable")
    sk = key[order]
    c = np.asarray(counts)[order]
    before = np.cumsum(c) - c
    new = np.ones(v.size, bool)
    new[1:] = sk[1:] != sk[:-1]
    first = np.maximum.accumulate(np.where(new, np.arange(v.size), 0))
    r = np.empty(v.size, np.int64)
    r[order] = before[first] + 1
    return r


def average_rank(values: np.ndarray, descending: bool) -> np.ndarray:
    """The mean of the places that tied entries hold: competition rank + (number tied - 1) / 2."""
    v = np.asarray(values)
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    return competition_rank(v, descending) + (cnt[inv.ravel()] - 1) / 2.0


def lex_competition_rank(first: np.ndarray, then: np.ndarray) -> np.ndarray:
    """Competition rank by `first`, then `then` (both ascending): 1 + the number of entries smaller in
    `first`, or equal in it and smaller in `then`. NaN in `then` comes last, each NaN its own rank."""
    order = np.lexsort((then, first))
    a, b = first[order], then[order]
    n = a.size
    new = np.ones(n, bool)
    new[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    r = np.empty(n, np.int64)
    r[order] = np.maximum.accumulate(np.where(new, np.arange(n), 0)) + 1
    return r


def lang_rank(sim_lang: np.ndarray, d_pose: np.ndarray, ties: str) -> np.ndarray:
    """Language rank of every sample (descending similarity), ties as RetrievalConfig.lang_ties."""
    if ties == "min":
        return competition_rank(sim_lang, descending=True)
    if ties == "average":
        return average_rank(sim_lang, descending=True)
    if ties == "pose":
        return lex_competition_rank(-np.asarray(sim_lang, np.float64), d_pose)
    raise ValueError(f"unknown lang_ties {ties!r}")


def pair_lang_rank(ps: np.ndarray, counts: np.ndarray, ties: str) -> np.ndarray:
    """Language rank of the samples of each instruction pair (similarity ps, counts samples), among
    all samples: min or average ties. Pairs with the same similarity tie with each other too."""
    pr = group_competition_rank(ps, counts, descending=True)
    if ties == "min":
        return pr
    _, inv = np.unique(ps, return_inverse=True)
    tied = np.bincount(inv.ravel(), weights=counts)[inv.ravel()]            # samples sharing the value
    return pr + (tied - 1) / 2.0


def recall_bound(cfg: RetrievalConfig, k1: int) -> int | None:
    """R such that every sample in the top k1 by RRF ranks R or better in pose or in language.

    The k1 best samples by pose all score more than w_pose / (kappa + k1), and so (with ranks that put
    at least k1 samples at k1 or better: min and pose ties) do the k1 best by language with w_lang. A
    sample ranked worse than R in both scores less than (w_pose + w_lang) / (kappa + R), which is not
    more than max(w) / (kappa + k1) for this R; it cannot be in the top k1. None: no such bound."""
    wp, wl = cfg.w_pose, cfg.w_lang
    ref = wp if cfg.lang_ties == "average" else max(wp, wl)
    if ref <= 0 or wp < 0 or wl < 0:
        return None
    return int(math.ceil((wp + wl) * (cfg.kappa + k1) / ref - cfg.kappa)) + 1


def pose_distances(pool, a: "Anchor", threads: int = 1, out: np.ndarray | None = None) -> np.ndarray:
    """d_pose of every pool sample: the distances of the used hands' normalized fingertip poses, summed.
    In blocks of BLOCK samples, on `threads` threads; each value is computed as in one piece. out: a
    float32 array to write them into (default: a new one)."""
    hands = np.nonzero(a.hands)[0]
    P = pool.phat
    q = a.phat[None, hands, :].astype(P.dtype)
    every = hands.size == P.shape[1]
    out = np.empty(P.shape[0], np.float32) if out is None else out

    def block(span):
        lo, hi = span
        Pc = P[lo:hi] if every else P[lo:hi][:, hands, :]
        diff = Pc - q
        out[lo:hi] = np.sqrt((diff.astype(np.float32, copy=False) ** 2).sum(-1)).sum(-1)

    _map(block, _spans(P.shape[0], BLOCK), threads)
    return out


def rrf(r_pose: np.ndarray, r_lang: np.ndarray, cfg: RetrievalConfig) -> np.ndarray:
    return cfg.w_pose / (cfg.kappa + r_pose) + cfg.w_lang / (cfg.kappa + r_lang)


def top_k_ordered(score_desc: np.ndarray, k: int, *tiebreak_asc: np.ndarray) -> np.ndarray:
    """Indices of the k largest scores, ordered by score (descending), then by the tie-breakers
    (ascending), then by index. Deterministic."""
    n = score_desc.size
    k = min(k, n)
    if k < n:
        # keep every entry tied with the k-th score so the tie-breakers decide
        kth = np.partition(-score_desc, k - 1)[k - 1]
        cand = np.nonzero(-score_desc <= kth)[0]
    else:
        cand = np.arange(n)
    keys = [cand] + [t[cand] for t in reversed(tiebreak_asc)] + [-score_desc[cand]]
    order = np.lexsort(keys)
    return cand[order[:k]]


def dedup_by_group(order: np.ndarray, group: np.ndarray, k: int) -> np.ndarray:
    """Scan `order` (best first) and keep the first entry of each group, up to k entries."""
    g = group[order]
    _, first = np.unique(g, return_index=True)
    keep = np.sort(first)
    return order[keep[:k]]


@dataclass
class Anchor:
    """Features of one query sample (robot or human), as computed by simdex.descriptor."""
    phat: np.ndarray            # (2, 15)
    hands: np.ndarray           # (2,) bool, hands used for scoring (D12)
    lang: np.ndarray            # (384,) unit-norm sentence embedding
    F_wr: np.ndarray            # (2, 30, 3)
    F_ft: np.ndarray            # (2, 30, 15)
    w_tr: np.ndarray            # (2, 10)
    w_rot: np.ndarray           # (2, 10)
    meta: dict = field(default_factory=dict)


def stage1(pool, a: Anchor, cfg: RetrievalConfig, bounded: bool | None = None) -> dict:
    """Recall over the whole pool. Returns the candidate sample ids in recall order and their scores.

    bounded (default: when the pool has more than 4 R samples, R = recall_bound): rank only the
    samples within R of the top in pose or in language; the others cannot reach the top K_I. The
    candidates, their order and their scores are exactly those of ranking every sample."""
    if cfg.lang_ties not in LANG_TIES:
        raise ValueError(f"unknown lang_ties {cfg.lang_ties!r}")
    n = int(pool.phat.shape[0])
    with stage1_buffers(pool, n) as (d_buf, sort_buf):
        return _stage1(pool, a, cfg, bounded, n, d_buf, sort_buf)


def _stage1(pool, a: Anchor, cfg: RetrievalConfig, bounded: bool | None, n: int, d_buf: np.ndarray,
            sort_buf: np.ndarray) -> dict:
    """stage1 with its two big arrays given; nothing returned refers to them."""
    k1 = stage1_size(cfg, n)
    threads = n_threads(cfg, n)
    d_pose = pose_distances(pool, a, threads, out=d_buf)
    sim_text = pool.text_emb @ a.lang.astype(pool.text_emb.dtype)                # (U,)
    if hasattr(pool, "lang_pair_sims"):                                         # per instruction pair: fast
        ps, pair_of, counts = pool.lang_pair_sims(sim_text)
        R = recall_bound(cfg, k1)
        if bounded is not False and R is not None and (bounded or 4 * R < n):
            out = _stage1_bounded(d_pose, ps, pair_of, counts, cfg, k1, R, threads, sort_buf)
            if out is not None:
                return out
        sim_lang = ps[pair_of]
        if cfg.lang_ties == "pose":
            r_lang = lang_rank(sim_lang, d_pose, "pose")
        else:
            r_lang = pair_lang_rank(ps, counts, cfg.lang_ties)[pair_of]
    else:
        sim_lang = pool.sample_lang_sim(sim_text)                               # (M,)
        r_lang = lang_rank(sim_lang, d_pose, cfg.lang_ties)
    r_pose = competition_rank_sorted(d_pose, descending=False)
    s = rrf(r_pose, r_lang, cfg)
    cand = top_k_ordered(s, k1, r_pose)
    return {"cand": cand, "d_pose": d_pose[cand], "sim_lang": sim_lang[cand], "r_pose": r_pose[cand],
            "r_lang": r_lang[cand], "rrf": s[cand], "r_recall": np.arange(1, cand.size + 1),
            "n_lang_ties_top": int((sim_lang == sim_lang.max()).sum())}


def kth_smallest(parts: list[np.ndarray], k: int):
    """The k-th smallest value (k >= 1) over sorted float32 parts (NaN last), None if fewer than k are
    not NaN. Distances are >= 0, where the bits of a float32 grow with its value: a binary search over
    the bits, counting the values <= x in every part, finds it exactly."""
    count = lambda x: sum(int(np.searchsorted(p, x, side="right")) for p in parts)   # noqa: E731
    if count(np.float32(np.inf)) < k:
        return None
    if any(p.dtype != np.float32 or (p.size and not p[0] >= 0) for p in parts):  # not distances: sort
        heads = np.concatenate([p[:k] for p in parts])
        return np.partition(heads, k - 1)[k - 1]
    lo, hi = 0, int(np.float32(np.inf).view(np.int32))
    while lo < hi:
        mid = (lo + hi) // 2
        if count(np.int32(mid).view(np.float32)) >= k:
            hi = mid
        else:
            lo = mid + 1
    return np.int32(lo).view(np.float32)


def _stage1_bounded(d_pose: np.ndarray, ps: np.ndarray, pair_of: np.ndarray, counts: np.ndarray,
                    cfg: RetrievalConfig, k1: int, R: int, threads: int, sort_buf: np.ndarray | None = None
                    ) -> dict | None:
    """stage1 on the samples within R of the top in pose or in language (None: not possible here).
    sort_buf: a float32 array of the pool's size for the sorted parts (default: new arrays)."""
    n = d_pose.size
    spans = _spans(n, BLOCK)
    parts = _spans(n, -(-n // threads))
    sort_buf = np.empty(n, np.float32) if sort_buf is None else sort_buf

    def sort_part(sp):
        x = sort_buf[sp[0]:sp[1]]
        x[...] = d_pose[sp[0]:sp[1]]
        x.sort()
        return x

    srt = _map(sort_part, parts, threads)                                   # each part sorted, NaN last
    tau = kth_smallest(srt, R)                                              # the R-th smallest distance
    if tau is None:
        return None
    pose_side = np.concatenate(_map(lambda sp: sp[0] + np.flatnonzero(d_pose[sp[0]:sp[1]] <= tau), spans, threads))
    pr = group_competition_rank(ps, counts, descending=True)                # per pair, min ties
    pr_used = pair_lang_rank(ps, counts, "average") if cfg.lang_ties == "average" else pr
    near = pr_used <= R
    lang_side = np.concatenate(_map(lambda sp: sp[0] + np.flatnonzero(near[pair_of[sp[0]:sp[1]]]), spans, threads))
    C = np.concatenate([pose_side, lang_side])                              # two sorted runs: merge them
    C.sort(kind="stable")
    C = C[np.r_[True, C[1:] != C[:-1]]]                                     # sorted, unique: index order
    v = d_pose[C]
    order = np.argsort(v)                                                   # queries in order: faster searches
    vs = v[order]
    less_sorted = np.empty(C.size, np.int64)

    def count_less(sp):                                                     # each thread: a run of queries
        acc = np.zeros(sp[1] - sp[0], np.int64)
        for x in srt:
            acc += np.searchsorted(x, vs[sp[0]:sp[1]], side="left")
        less_sorted[sp[0]:sp[1]] = acc

    _map(count_less, _spans(C.size, max(1, -(-C.size // threads))), threads)
    less = np.empty(C.size, np.int64)
    less[order] = less_sorted
    r_pose = 1 + less
    nan = np.isnan(v)
    if nan.any():                                                           # NaN last, in index order
        nan_at = np.concatenate(_map(lambda sp: sp[0] + np.flatnonzero(np.isnan(d_pose[sp[0]:sp[1]])), spans, threads))
        r_pose[nan] = n - nan_at.size + 1 + np.searchsorted(nan_at, C[nan])
    pc = pair_of[C]
    if cfg.lang_ties == "pose":
        # a sample's own pair is near (all its samples are in C), or the sample is within tau in pose,
        # and so is every sample of its rank group closer in pose: the group's closer samples are in C
        g = pr[pc]
        within = lex_competition_rank(g, v) - np.searchsorted(np.sort(g), g, side="left")
        r_lang = g - 1 + within
    else:
        r_lang = pr_used[pc]
    s = rrf(r_pose, r_lang, cfg)
    pick = top_k_ordered(s, k1, r_pose)
    cand = C[pick]
    return {"cand": cand, "d_pose": v[pick], "sim_lang": ps[pc[pick]], "r_pose": r_pose[pick],
            "r_lang": r_lang[pick], "rrf": s[pick], "r_recall": np.arange(1, cand.size + 1),
            "n_lang_ties_top": int(counts[ps == ps.max()].sum())}


def component_scores(pool, a: Anchor, cand: np.ndarray, cfg: RetrievalConfig | None = None) -> dict:
    """Bimanual Stage II similarities for candidate samples (larger is better).

    wr, tr, rot: per-hand similarities, summed over the anchor's hands with hand_weights();
    ft: plain sum over the hands; amt: minus the summed |log| ratio of the hands' wrist path
    lengths (each plus activity_floor), 0 when both move equally far. Many candidates are scored in
    blocks of STAGE2_BLOCK on several threads, each row as in one piece.
    """
    cfg = cfg or RetrievalConfig()
    cand = np.asarray(cand)
    threads = n_threads(cfg, cand.size, STAGE2_BLOCK)
    if threads <= 1:
        return _component_scores(pool, a, cand, cfg)
    parts = _map(lambda sp: _component_scores(pool, a, cand[sp[0]:sp[1]], cfg), _spans(cand.size, STAGE2_BLOCK),
                 threads)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "anchor_path"}
    out["anchor_path"] = parts[0]["anchor_path"]
    return out


def _component_scores(pool, a: Anchor, cand: np.ndarray, cfg: RetrievalConfig) -> dict:
    feats = pool.stage2_features(cand)
    hands = np.nonzero(a.hands)[0]
    a_path = path_length(a.F_wr[hands].astype(np.float64))
    c_path = path_length(feats["F_wr"][:, hands].astype(np.float64))
    w = hand_weights(a_path, cfg)
    out = {}
    out["wr"] = (D.traj_similarity(a.F_wr[hands], feats["F_wr"][:, hands]) * w).sum(-1)
    out["ft"] = D.traj_similarity(a.F_ft[hands], feats["F_ft"][:, hands]).sum(-1)
    out["tr"] = (D.cosine(a.w_tr[None, hands], feats["w_tr"][:, hands]) * w).sum(-1)
    out["rot"] = (D.cosine(a.w_rot[None, hands], feats["w_rot"][:, hands]) * w).sum(-1)
    f = cfg.activity_floor
    out["amt"] = -np.abs(np.log((c_path + f) / (a_path + f))).sum(-1)
    out["path"] = c_path
    out["anchor_path"] = a_path
    return out


def stage2(pool, a: Anchor, s1: dict, cfg: RetrievalConfig) -> dict:
    """Ranking of the Stage I candidates, equal-weight rank sum, per-episode deduplication."""
    cand = s1["cand"]
    unknown = set(cfg.components) - set(STAGE2_COMPONENTS)
    if unknown:
        raise ValueError(f"unknown Stage II components {sorted(unknown)}")
    if cfg.stage2_ties not in ("min", "average"):
        raise ValueError(f"unknown stage2_ties {cfg.stage2_ties!r}")
    sims = component_scores(pool, a, cand, cfg)
    sims["lang"] = s1["sim_lang"]
    rank = competition_rank if cfg.stage2_ties == "min" else average_rank
    comps = list(cfg.components)
    ranks = dict(zip(comps, _map(lambda c: rank(sims[c], descending=True), comps,
                                 n_threads(cfg, cand.size, STAGE2_BLOCK))))
    rho = sum(ranks.values())
    order = np.lexsort((np.arange(cand.size), s1["r_recall"], rho))   # rho, then recall rank
    keep = dedup_by_group(order, pool.sample_episode[cand], cfg.k2)
    res = {"sample": cand[keep], "rho": rho[keep], "r_final": np.arange(1, keep.size + 1),
           "path": sims["path"][keep], "anchor_path": sims["anchor_path"]}
    for c in STAGE2_COMPONENTS:
        res[f"s_{c}"] = sims[c][keep]
        res[f"r_{c}"] = ranks[c][keep] if c in ranks else competition_rank(sims[c], descending=True)[keep]
    for k in ("d_pose", "sim_lang", "rrf", "r_recall"):
        res[k] = s1[k][keep]
    res["r1_pose"] = s1["r_pose"][keep]          # Stage I ranks, among all pool samples; r_<component>
    res["r1_lang"] = s1["r_lang"][keep]          # above are Stage II ranks among the K_I candidates
    return res


def retrieve(pool, a: Anchor, cfg: RetrievalConfig | None = None) -> dict:
    cfg = cfg or RetrievalConfig()
    s1 = stage1(pool, a, cfg)
    return stage2(pool, a, s1, cfg)
