"""Stage I (Recall) and Stage II (Ranking) of the SiMDex cascade (Sec. 3.2, App. A.2-A.3).

Both stages use only cached features; nothing here touches video. Stage III
(optical-flow re-ranking, verification only) lives in ``simdex.flow``.

Ranks follow one rule everywhere: competition ranking, rank = 1 + the number of
targets that are strictly better. Tied targets share a rank (see DEVIATIONS.md, D7).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import descriptor as D


STAGE2_COMPONENTS = ("wr", "ft", "tr", "rot", "amt", "lang")


@dataclass
class RetrievalConfig:
    kappa: float = 60.0          # reciprocal-rank-fusion constant
    w_pose: float = 0.5          # RRF weights of the pose and language rankings
    w_lang: float = 0.5
    k1: int = 10_000             # Stage I candidates per anchor
    k2: int = 100                # Stage II shortlist per anchor (after per-episode deduplication)
    # Stage II components, equal weight in the rank sum. The paper's four are wr, ft, tr, rot;
    # amt (how far each wrist moves) and lang (the Stage I language similarity) are ours (D16, D17).
    components: tuple = ("wr", "ft", "tr", "rot", "amt", "lang")
    # "activity": wr, tr and rot of the two hands are weighted by the anchor's share of wrist path
    # per hand, so a resting hand's direction noise counts little (D16); "equal": plain sum (paper).
    hand_weighting: str = "activity"
    activity_floor: float = 0.005  # m added to every 1-s wrist path before weighting or comparing (D16)

    @classmethod
    def paper(cls, **kw) -> "RetrievalConfig":
        """The paper's Stage II: the four components, both hands summed with equal weight."""
        return cls(**{"components": ("wr", "ft", "tr", "rot"), "hand_weighting": "equal", **kw})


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


def stage1(pool, a: Anchor, cfg: RetrievalConfig) -> dict:
    """Recall over the whole pool. Returns the candidate sample ids in recall order and their scores."""
    hands = np.nonzero(a.hands)[0]
    P = pool.phat if hands.size == pool.phat.shape[1] else pool.phat[:, hands, :]
    diff = P - a.phat[None, hands, :].astype(pool.phat.dtype)
    d_pose = np.sqrt((diff.astype(np.float32, copy=False) ** 2).sum(-1)).sum(-1)   # (M,)
    sim_text = pool.text_emb @ a.lang.astype(pool.text_emb.dtype)               # (U,)
    if hasattr(pool, "lang_ranks"):                                             # per instruction pair: fast
        sim_lang, r_lang = pool.lang_ranks(sim_text)
    else:
        sim_lang = pool.sample_lang_sim(sim_text)                               # (M,)
        r_lang = competition_rank(sim_lang, descending=True)
    r_pose = competition_rank_sorted(d_pose, descending=False)
    s = rrf(r_pose, r_lang, cfg)
    cand = top_k_ordered(s, cfg.k1, r_pose)
    return {"cand": cand, "d_pose": d_pose[cand], "sim_lang": sim_lang[cand], "r_pose": r_pose[cand],
            "r_lang": r_lang[cand], "rrf": s[cand], "r_recall": np.arange(1, cand.size + 1),
            "n_lang_ties_top": int((r_lang == 1).sum())}


def component_scores(pool, a: Anchor, cand: np.ndarray, cfg: RetrievalConfig | None = None) -> dict:
    """Bimanual Stage II similarities for candidate samples (larger is better).

    wr, tr, rot: per-hand similarities, summed over the anchor's hands with hand_weights();
    ft: plain sum over the hands; amt: minus the summed |log| ratio of the hands' wrist path
    lengths (each plus activity_floor), 0 when both move equally far.
    """
    cfg = cfg or RetrievalConfig()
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
    sims = component_scores(pool, a, cand, cfg)
    sims["lang"] = s1["sim_lang"]
    ranks = {c: competition_rank(sims[c], descending=True) for c in cfg.components}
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
