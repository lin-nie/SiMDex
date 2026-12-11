"""Human-to-human check: the pool is queried with its own samples.

1. Exact query: a pool sample, with its stored features, is used as the anchor.
   After per-episode deduplication its own episode must be ranked first.
2. Shifted query: the anchor is moved by a few frames inside the same episode.
   We record how often the episode still appears in the top 10 (no threshold).
3. Motion only: language switched off (no language in Stage I or II). Of the top 10 other
   episodes, the share from the query's own task. Recorded, no threshold; it tells whether the
   motion features alone pick out similar activity.
4. Stage III (with --flow, if the pool has a flow cache): the query's own clip must score 1.0
   and be first among its top K_II by flow similarity.

Queries are drawn at random (fixed seed), never picked by hand.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from .pool import Pool
from .retrieval import RetrievalConfig, stage1, stage2


def motion_only(cfg: RetrievalConfig) -> RetrievalConfig:
    return dataclasses.replace(cfg, w_lang=0.0, components=tuple(c for c in cfg.components if c != "lang"))


def run(pool: Pool, n_queries: int = 200, shifts=(-15, -5, 5, 15), seed: int = 0,
        cfg: RetrievalConfig | None = None, cross: bool = True, flow=None) -> dict:
    cfg = cfg or RetrievalConfig()
    cfg_motion = motion_only(cfg)
    task_of_ep = np.array([e["episode_id"].split("/")[0] for e in pool.episodes])
    same_task, flow_self, flow_first = [], [], []
    rng = np.random.default_rng(seed)
    M = len(pool)
    queries = np.sort(rng.choice(M, size=min(n_queries, M), replace=False))
    exact_rank1, exact_rank, t1, t2 = [], [], [], []
    shift_hits = {s: [] for s in shifts}
    shift_rank = {s: [] for s in shifts}
    ep_of = np.asarray(pool.sample_episode)
    t_of = np.asarray(pool.sample_t)
    for q in queries:
        a = pool.anchor(int(q))
        e = int(ep_of[q])
        ta = time.perf_counter()
        s1 = stage1(pool, a, cfg)
        tb = time.perf_counter()
        res = stage2(pool, a, s1, cfg)
        tc = time.perf_counter()
        t1.append(tb - ta)
        t2.append(tc - tb)
        eps = ep_of[res["sample"]]
        pos = np.nonzero(eps == e)[0]
        exact_rank.append(int(pos[0]) + 1 if pos.size else -1)
        exact_rank1.append(bool(pos.size and pos[0] == 0))
        if flow is not None and pos.size:
            sf = flow.scores(a.meta, res["sample"])
            flow_self.append(float(sf[pos[0]]))
            flow_first.append(bool(np.nanargmax(sf) == pos[0]))
        if cross:
            r = stage2(pool, a, stage1(pool, a, cfg_motion), cfg_motion)
            others = ep_of[r["sample"]]
            others = others[others != e][:10]
            same_task.append(float(np.mean(task_of_ep[others] == task_of_ep[e])) if others.size else 0.0)
        for s in shifts:
            # the sample of the same episode at t + s, if it exists
            cand = np.nonzero((ep_of == e) & (t_of == t_of[q] + s))[0]
            if cand.size == 0:
                continue
            b = pool.anchor(int(cand[0]))
            r = stage2(pool, b, stage1(pool, b, cfg), cfg)
            p2 = np.nonzero(ep_of[r["sample"]] == e)[0]
            shift_hits[s].append(bool(p2.size and p2[0] < 10))
            shift_rank[s].append(int(p2[0]) + 1 if p2.size else -1)
    out = {
        "n_queries": int(len(queries)), "seed": seed, "pool": str(pool.path), "pool_samples": M,
        "exact_rank1_rate": float(np.mean(exact_rank1)),
        "exact_failures": [{"sample": int(q), "rank": r, **pool.sample_info(int(q))}
                           for q, r, ok in zip(queries, exact_rank, exact_rank1) if not ok][:20],
        "shift_top10_rate": {str(s): (float(np.mean(v)) if v else None) for s, v in shift_hits.items()},
        "shift_n": {str(s): len(v) for s, v in shift_hits.items()},
        "shift_median_rank": {str(s): (float(np.median([x for x in v if x > 0])) if any(x > 0 for x in v) else None)
                              for s, v in shift_rank.items()},
        "motion_only_same_task_top10": float(np.mean(same_task)) if same_task else None,
        "stage3_own_clip_score_min": float(np.min(flow_self)) if flow_self else None,
        "stage3_own_clip_first_rate": float(np.mean(flow_first)) if flow_first else None,
        "seconds_stage1": {"median": float(np.median(t1)), "p90": float(np.percentile(t1, 90))},
        "seconds_stage2": {"median": float(np.median(t2)), "p90": float(np.percentile(t2, 90))},
        "config": dataclasses.asdict(cfg),
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pool", type=Path)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--paper", action="store_true",
                    help="the paper's settings: Stage II's four components with equal hand weights, "
                         "10,000 Stage I candidates")
    ap.add_argument("--flow", action="store_true", help="also check Stage III (needs the pool's flow cache)")
    args = ap.parse_args(argv)
    cfg = RetrievalConfig.paper() if args.paper else RetrievalConfig()
    pool = Pool(args.pool)
    flow = None
    if args.flow:
        from .flow import FlowScorer

        flow = FlowScorer(pool)
    res = run(pool, n_queries=args.n, seed=args.seed, cfg=cfg, flow=flow)
    text = json.dumps(res, indent=1)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    ok = res["exact_rank1_rate"] == 1.0
    if flow is not None:
        ok = ok and res["stage3_own_clip_first_rate"] == 1.0 and abs(res["stage3_own_clip_score_min"] - 1.0) < 1e-5
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
