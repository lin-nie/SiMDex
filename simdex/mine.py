"""Mine human samples for robot anchors: Stage I and II for every anchor, Stage III where there
is video, then the union.

    python -m simdex.mine --pool POOL_DIR --display EPISODES.json \\
        [--stride 1] --out RESULTS_DIR [--flow] [--workers 8] [--csv]
    python -m simdex.mine --pool POOL_DIR --season TASK/SEASON --out RESULTS_DIR ...
    python -m simdex.mine --pool POOL_DIR --episode FILE.simdex.npz [--frames 120,450] --out RESULTS_DIR

Writes RESULTS_DIR/per_anchor.parquet (one row per anchor and retrieved sample, best first),
RESULTS_DIR/mined.parquet (the union over anchors, one row per human sample, with the anchor
that ranked it best and how many anchors retrieved it), RESULTS_DIR/run.json (configuration,
anchors, per-stage timings).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .anchors import AnchorConfig, episode_anchors
from .descriptor import H as D_H
from .pool import Pool
from .retrieval import STAGE2_COMPONENTS, RetrievalConfig, _cpus, competition_rank, stage1, stage1_size, stage2
from .workers import process_pool


def mine_rows(pool: Pool, anchors, cfg: RetrievalConfig, flow=None) -> tuple[pd.DataFrame, dict]:
    """Rows of the per-anchor table and the per-anchor stage times (seconds)."""
    ep_of = np.asarray(pool.sample_episode)
    t_of = np.asarray(pool.sample_t)
    rows = []
    times = {"stage1": [], "stage2": [], "stage3": []}
    for a in anchors:
        t0 = time.perf_counter()
        s1 = stage1(pool, a, cfg)
        t1 = time.perf_counter()
        res = stage2(pool, a, s1, cfg)
        t2 = time.perf_counter()
        times["stage1"].append(t1 - t0)
        times["stage2"].append(t2 - t1)
        n = len(res["sample"])
        s_flow, r_flow = np.full(n, np.nan), np.full(n, -1, np.int64)
        if flow is not None:
            s_flow = flow.scores(a.meta, res["sample"])
            ok = np.isfinite(s_flow)
            if ok.any():
                r_flow[ok] = competition_rank(s_flow[ok], descending=True)
                times["stage3"].append(time.perf_counter() - t2)
        m = a.meta
        used = [h for h in range(2) if a.hands[h]]
        hands = "".join("LR"[h] for h in used)
        for k, i in enumerate(res["sample"]):
            e = pool.episodes[int(ep_of[i])]
            row = {"anchor_id": m["anchor_id"], "anchor_episode": m["episode_id"], "anchor_t": m["t"],
                   "anchor_text": m["text"], "anchor_hands": hands,
                   "rank": int(res["r_final"][k]), "sample": int(i), "human_episode": e["episode_id"],
                   "human_t": int(t_of[i]), "mirrored": bool(e["mirrored"]), "rho": int(res["rho"][k])}
            for c in STAGE2_COMPONENTS:
                row[f"s_{c}"] = float(res[f"s_{c}"][k])
                row[f"r_{c}"] = int(res[f"r_{c}"][k])
            for j, h in enumerate(used):
                row[f"path_{'LR'[h]}"] = float(res["path"][k][j])
                row[f"anchor_path_{'LR'[h]}"] = float(res["anchor_path"][j])
            for c in ("d_pose", "sim_lang", "rrf"):
                row[c] = float(res[c][k])
            for c in ("r1_pose", "r1_lang", "r_recall"):
                row[c] = int(res[c][k])
            row["n_lang_ties_top"] = s1["n_lang_ties_top"]
            row["s_flow"] = float(s_flow[k])
            row["r_flow"] = int(r_flow[k])
            rows.append(row)
    return pd.DataFrame(rows), times


def union_table(per_anchor: pd.DataFrame) -> pd.DataFrame:
    """One row per human sample: the (anchor, sample) row with the best rank, and n_anchors."""
    if per_anchor.empty:
        return per_anchor.copy()
    best = per_anchor.sort_values(["sample", "rank", "rho", "anchor_id"]).groupby("sample", sort=False)
    union = best.head(1).copy()
    union["n_anchors"] = union["sample"].map(per_anchor.groupby("sample").size())
    return union.sort_values(["rank", "rho", "anchor_id", "sample"]).reset_index(drop=True)


def summarize_times(times: dict, n_candidates: int) -> dict:
    out = {"anchors": len(times["stage1"]), "n_candidates": n_candidates}
    for k, v in times.items():
        if v:
            out[f"{k}_s"] = {"n": len(v), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                             "total": float(np.sum(v))}
    return out


def mine(pool: Pool, anchors, cfg: RetrievalConfig | None = None, flow=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Stage I and II for every anchor; Stage III too when `flow` (a simdex.flow.FlowScorer) is given."""
    cfg = cfg or RetrievalConfig()
    per_anchor, times = mine_rows(pool, anchors, cfg, flow)
    return per_anchor, union_table(per_anchor), summarize_times(times, int(min(stage1_size(cfg, len(pool)), len(pool))))


_W: dict = {}


def _init_worker(pool_dir, cfg, use_flow, whole_video=True):
    import cv2

    from .flow import FlowScorer

    cv2.setNumThreads(1)

    _W["pool"] = Pool(pool_dir)
    _W["cfg"] = cfg
    _W["flow"] = FlowScorer(_W["pool"], whole_video=whole_video) if use_flow else None


def _mine_chunk(anchors):
    return mine_rows(_W["pool"], anchors, _W["cfg"], _W["flow"])


def mine_parallel(pool_dir: Path, anchors, cfg: RetrievalConfig, use_flow: bool, workers: int,
                  chunk: int = 200, whole_video: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """mine() over worker processes; anchors are cut into contiguous chunks (so a worker keeps
    reading the same robot video for Stage III)."""
    chunks = [anchors[i:i + chunk] for i in range(0, len(anchors), chunk)]
    parts, times = [], {"stage1": [], "stage2": [], "stage3": []}
    if cfg.threads == 0:                         # the workers share the CPUs (results do not depend on it)
        cfg = replace(cfg, threads=max(1, _cpus() // max(1, workers)))
    with process_pool(workers, initializer=_init_worker, initargs=(pool_dir, cfg, use_flow, whole_video)) as ex:
        for df, t in ex.map(_mine_chunk, chunks):
            parts.append(df)
            for k in times:
                times[k].extend(t[k])
    per_anchor = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    n = len(np.load(Path(pool_dir) / "sample_frame.npy", mmap_mode="r"))
    return per_anchor, union_table(per_anchor), summarize_times(times, int(min(stage1_size(cfg, n), n)))


def display_files(display_json: Path) -> list[Path]:
    from . import paths

    d = json.loads(Path(display_json).read_text())
    root = paths.work("cache", "sharpadex_simdex")
    return [root / e["task"] / e["season"] / f"episode_{e['episode_index']:06d}.simdex.npz" for e in d["episodes"]]


def season_files(season: str) -> list[Path]:
    from . import paths

    return sorted(paths.work("cache", "sharpadex_simdex", season).glob("episode_*.simdex.npz"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--episode", type=Path, nargs="+", help="converted episode files")
    g.add_argument("--display", type=Path, help="JSON from scripts/pick_display_episodes.py")
    g.add_argument("--season", help="every episode of a converted SharpaDex season, TASK/SEASON")
    ap.add_argument("--frames", default=None, help="comma-separated anchor frames (with a single --episode)")
    ap.add_argument("--stride", type=int, default=AnchorConfig.stride, help="every n-th frame is an anchor (D8)")
    ap.add_argument("--k1", type=int, default=None,
                    help="Stage I candidates per anchor (default: 10,000, or 1.57%% of a larger pool; D18)")
    ap.add_argument("--k2", type=int, default=RetrievalConfig.k2)
    ap.add_argument("--paper", action="store_true",
                    help="the paper's settings: Stage II's four components with equal hand weights, "
                         "10,000 Stage I candidates, robot clips neither speed-filtered nor smoothed")
    ap.add_argument("--flow", action="store_true", help="Stage III from the pool's flow cache (anchors with video)")
    ap.add_argument("--workers", type=int, default=0, help="worker processes (0: in this process)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--csv", action="store_true", help="also write CSV copies")
    args = ap.parse_args(argv)
    if args.display:
        files = display_files(args.display)
    elif args.season:
        files = season_files(args.season)
    else:
        files = args.episode
    frames = [int(x) for x in args.frames.split(",")] if args.frames else None
    if frames is not None and len(files) != 1:
        raise SystemExit("--frames needs exactly one --episode")
    acfg = (AnchorConfig.paper if args.paper else AnchorConfig)(stride=args.stride)
    rcfg = (RetrievalConfig.paper if args.paper else RetrievalConfig)(k2=args.k2)
    if args.k1 is not None:
        rcfg = replace(rcfg, k1=args.k1, k1_fraction=0.0)
    t0 = time.perf_counter()
    anchors = [a for f in files for a in episode_anchors(f, acfg, frames=frames)]
    t_anchor = time.perf_counter() - t0
    t0 = time.perf_counter()
    if args.workers > 0:
        per_anchor, union, timings = mine_parallel(args.pool, anchors, rcfg, args.flow, args.workers,
                                                   whole_video=acfg.stride <= D_H)
    else:
        from .flow import FlowScorer

        pool = Pool(args.pool)
        flow = FlowScorer(pool, whole_video=acfg.stride <= D_H) if args.flow else None   # dense anchors: whole video once
        per_anchor, union, timings = mine(pool, anchors, rcfg, flow)
    timings["wall_s"] = time.perf_counter() - t0
    timings["anchor_features_s_total"] = t_anchor
    args.out.mkdir(parents=True, exist_ok=True)
    per_anchor.to_parquet(args.out / "per_anchor.parquet", index=False)
    union.to_parquet(args.out / "mined.parquet", index=False)
    if args.csv:
        per_anchor.to_csv(args.out / "per_anchor.csv", index=False)
        union.to_csv(args.out / "mined.csv", index=False)
    pool_n = len(np.load(Path(args.pool) / "sample_frame.npy", mmap_mode="r"))
    run = {"pool": str(args.pool), "pool_samples": pool_n, "files": [str(f) for f in files],
           "anchor_config": asdict(acfg), "retrieval_config": asdict(rcfg), "stage3": bool(args.flow),
           "workers": args.workers, "anchors": len(anchors), "rows": len(per_anchor), "mined_samples": len(union),
           "mined_episodes": int(union["human_episode"].nunique()) if len(union) else 0,
           "timings": timings, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (args.out / "run.json").write_text(json.dumps(run, indent=1))
    print(json.dumps({k: run[k] for k in ("anchors", "rows", "mined_samples", "mined_episodes", "timings")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
