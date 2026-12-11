#!/usr/bin/env python3
"""Compare Stage II settings on our own checks (the numbers behind D16 and D17 in DEVIATIONS.md).

For each setting, on random robot anchors (every --stride-th frame of the display episodes; for
"paper", neither speed-filtered nor smoothed, as with --paper, D19) and random human queries from the
pool:

* self@1           human query: its own episode ranked first (must be 1.0);
* same_task@10     human query, language switched off: share of the top 10 other episodes that
                   come from the query's task (does motion alone pick out similar activity?);
* hands_agree      share of the top 10 whose hands move or rest (1-s wrist path above or below
                   2 cm) like the query's, per hand (robot anchors and human queries);
* lang_cos         median language cosine of the robot anchors' top 10;
* log_path_ratio   median |log| ratio of 1-s wrist paths, top 10 vs anchor, hands that move in both.

    python scripts/compare_stage2.py --pool POOL --display LIST.json [--stride 300 --n 300 --seed 1] --out JSON
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simdex.anchors import AnchorConfig, episode_anchors  # noqa: E402
from simdex.mine import display_files  # noqa: E402
from simdex.pool import Pool  # noqa: E402
from simdex.retrieval import RetrievalConfig, stage1, stage2  # noqa: E402
from simdex.selfcheck import motion_only  # noqa: E402

MOVING = 0.02   # m of wrist path in 1 s

SETTINGS = {
    "paper": RetrievalConfig.paper(),
    "paper+lang": RetrievalConfig.paper(components=("wr", "ft", "tr", "rot", "lang")),
    "activity+amt": RetrievalConfig(components=("wr", "ft", "tr", "rot", "amt")),
    "default": RetrievalConfig(),
}


def top10(pool, a, cfg, k=10):
    res = stage2(pool, a, stage1(pool, a, dataclasses.replace(cfg, k2=max(cfg.k2, k + 1))), cfg)
    return {key: res[key][:k + 1] for key in ("sample", "sim_lang", "path")} | {"anchor_path": res["anchor_path"]}


def agree(res, n=10):
    ma = res["anchor_path"] > MOVING
    mc = res["path"][:n] > MOVING
    return float((mc == ma[None]).all(1).mean())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--display", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=300)
    ap.add_argument("--n", type=int, default=300, help="human queries")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    pool = Pool(args.pool)
    ep_of = np.asarray(pool.sample_episode)
    task_of_ep = np.array([e["episode_id"].split("/")[0] for e in pool.episodes])
    files = display_files(args.display)
    anchors = [a for f in files for a in episode_anchors(f, AnchorConfig(stride=args.stride))]
    paper_anchors = [a for f in files for a in episode_anchors(f, AnchorConfig.paper(stride=args.stride))]
    queries = np.sort(np.random.default_rng(args.seed).choice(len(pool), args.n, replace=False))
    out = {"pool": str(args.pool), "display": str(args.display), "stride": args.stride, "robot_anchors": len(anchors),
           "human_queries": int(args.n), "seed": args.seed, "settings": {}}
    t0 = time.time()
    for name, cfg in SETTINGS.items():
        r = {"robot_hands_agree": [], "robot_lang_cos": [], "robot_log_path_ratio": [],
             "self@1": [], "same_task@10": [], "human_hands_agree": []}
        for a in (paper_anchors if name == "paper" else anchors):
            res = top10(pool, a, cfg)
            r["robot_hands_agree"].append(agree(res))
            r["robot_lang_cos"].append(float(np.median(res["sim_lang"][:10])))
            both = (res["anchor_path"][None] > MOVING) & (res["path"][:10] > MOVING)
            r["robot_log_path_ratio"].extend(np.abs(np.log(res["path"][:10] / res["anchor_path"][None]))[both].tolist())
        cfg_m = motion_only(cfg)
        for i in queries:
            a = pool.anchor(int(i))
            own = ep_of[i]
            r["self@1"].append(bool(ep_of[top10(pool, a, cfg)["sample"][0]] == own))
            res = top10(pool, a, cfg_m)
            eps = ep_of[res["sample"]]
            keep = eps != own
            others = eps[keep][:10]
            r["same_task@10"].append(float(np.mean(task_of_ep[others] == task_of_ep[own])))
            r["human_hands_agree"].append(float((((res["path"][keep][:10] > MOVING) == (res["anchor_path"] > MOVING)[None]).all(1)).mean()))
        out["settings"][name] = {
            "config": dataclasses.asdict(cfg),
            "self@1": float(np.mean(r["self@1"])),
            "same_task@10": float(np.mean(r["same_task@10"])),
            "human_hands_agree": float(np.mean(r["human_hands_agree"])),
            "robot_hands_agree": float(np.mean(r["robot_hands_agree"])),
            "robot_lang_cos_median": float(np.median(r["robot_lang_cos"])),
            "robot_log_path_ratio_median": float(np.median(r["robot_log_path_ratio"])) if r["robot_log_path_ratio"] else None,
        }
        print(name, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in out["settings"][name].items()
                                if k != "config"}), f"({time.time() - t0:.0f} s)", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
