"""Compare two or more human pools on the same robot clips.

    python scripts/compare_pools.py --pool test=POOL_DIR --pool full=POOL_DIR --examples DIR --out DIR \
        [--paper] [--k1 N | --k1-fraction F] [--no-recall-check]

For every robot example in DIR (a folder of SiMDex files, as the demo page uses), at its default
frame (the moment the page shows first): Stage I and II in each pool, without Stage III, so that
the pools are compared alike. Writes compare.json (each pool's top results with their similarities,
the EgoDex part each result comes from, the search times, where one pool's top 3 rank in the
other, and whether one pool's top 1 is among the other's Stage I candidates) and compare.md
(summary tables).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simdex.anchors import AnchorConfig, episode_anchors  # noqa: E402
from simdex.app import Engine, default_frame  # noqa: E402
from simdex.mine import mine_rows  # noqa: E402
from simdex.pool import Pool  # noqa: E402
from simdex.retrieval import RetrievalConfig, stage1, stage1_size  # noqa: E402

SIMS = ("s_ft", "s_wr", "s_tr", "s_rot", "s_amt", "sim_lang")
NAMES = {"s_ft": "fingertip path", "s_wr": "wrist path", "s_tr": "speed profile", "s_rot": "turning profile",
         "s_amt": "amount of motion", "sim_lang": "language"}


def egodex_part(episode_id: str) -> str:
    """test for <task>/<n>; the part for <part>/<task>/<n> (simdex.sources.egodex.episode_id)."""
    return episode_id.split("/")[0] if episode_id.count("/") >= 2 else "test"


def run_pool(pool: Pool, anchors: dict, rcfg: RetrievalConfig, top: int) -> dict:
    """Stage I and II of every example in one pool, with the pool's own Stage I size (stage1_size)."""
    out = {}
    for label, a in anchors.items():
        rows, times = mine_rows(pool, [a], rcfg)
        rows = rows.sort_values("rank")
        keep = ["rank", "human_episode", "human_t", "mirrored", "rho", "r1_pose", "r1_lang"] + list(SIMS)
        res = []
        for r in rows[[k for k in keep if k in rows.columns]].to_dict("records"):
            r = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}
            r["part"] = egodex_part(r["human_episode"])
            res.append(r)
        out[label] = {"results": res[:top], "all": [(r["human_episode"], r["human_t"]) for r in res],
                      "parts_k2": dict(Counter(r["part"] for r in res)),
                      "stage1_s": round(times["stage1"][0], 3), "stage2_s": round(times["stage2"][0], 3)}
    return out


def recall_check(pools: dict, anchors: dict, rep: dict, cfgs: dict) -> dict:
    """For every pool b and example: Stage I of b, the number of samples tied at the best language
    rank, and where each other pool's top 1 (the same episode and frame) is in b's candidate list:
    {"in_pool": False} when b does not hold that sample, else its recall position (None: not recalled)."""
    out = {}
    for b, pool in pools.items():
        ep_arr, t_arr = np.asarray(pool.sample_episode), np.asarray(pool.sample_t)
        ep_index = {e["episode_id"]: k for k, e in enumerate(pool.episodes)}
        for lab in rep["examples"]:
            s1 = stage1(pool, anchors[lab], cfgs[b])
            out.setdefault(f"lang_ties_{b}", {})[lab] = int(s1["n_lang_ties_top"])
            for a in pools:
                if a == b:
                    continue
                top = rep["results"][a][lab]["results"][0]
                k = ep_index.get(top["human_episode"])
                hit = np.nonzero((ep_arr == k) & (t_arr == top["human_t"]))[0] if k is not None else []
                if len(hit) == 0:
                    rec = {"in_pool": False}
                else:
                    pos = np.nonzero(s1["cand"] == hit[0])[0]
                    rec = {"in_pool": True, "recall_pos": int(pos[0]) + 1 if pos.size else None,
                           "of": int(s1["cand"].size)}
                out.setdefault(f"{a}_top1_in_{b}", {})[lab] = rec
    return out


def cross_ranks(a: dict, b: dict, n: int = 3) -> list[dict]:
    """Where pool a's top n land in pool b's Stage II list (deduplicated, K_II long): the same
    one-second clip, and the same episode at any time."""
    pos_clip = {tuple(x): k + 1 for k, x in enumerate(b["all"])}
    pos_ep = {}
    for k, (e, _) in enumerate(b["all"]):
        pos_ep.setdefault(e, k + 1)
    return [{"episode": r["human_episode"], "t": r["human_t"], "clip_rank": pos_clip.get((r["human_episode"], r["human_t"])),
             "episode_rank": pos_ep.get(r["human_episode"])} for r in a["results"][:n]]


def summary_md(rep: dict) -> str:
    names = list(rep["pools"])
    lines = [f"# Pools compared on {len(rep['examples'])} robot examples (Stage I + II, default frame)", "",
             f"Retrieval settings: {rep['config']['setting']}; Stage II parts {', '.join(rep['config']['components'])}; "
             f"K_II {rep['config']['k2']}.", ""]
    lines += ["| pool | episodes | samples | distinct texts | K_I | Stage I s (median) | Stage II s (median) |",
              "|---|---|---|---|---|---|---|"]
    for p in names:
        info = rep["pools"][p]
        s1 = np.median([rep["results"][p][lab]["stage1_s"] for lab in rep["examples"]])
        s2 = np.median([rep["results"][p][lab]["stage2_s"] for lab in rep["examples"]])
        lines.append(f"| {p} | {info['episodes']:,} | {info['samples']:,} | {info['texts']:,} | {info['k1']:,} | "
                     f"{s1:.2f} | {s2:.2f} |")
    lines += ["", "Mean similarity of the top-1 result (larger is closer; amount of motion: 0 is equal):", "",
              "| pool | " + " | ".join(NAMES[s] for s in SIMS) + " |", "|---|" + "---|" * len(SIMS)]
    for p in names:
        vals = [np.mean([rep["results"][p][lab]["results"][0][s] for lab in rep["examples"]]) for s in SIMS]
        lines.append(f"| {p} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    if len(names) == 2:
        a, b = names
        lines += ["", f"| robot example (frame) | {a} #1 | {b} #1 | {b} #1 part | {a} top 3 in {b} (clip rank) "
                  f"| {a} #1 in {b}'s Stage I | fingertip path #1 {a} → {b} | wrist path #1 {a} → {b} |",
                  "|---|---|---|---|---|---|---|---|"]
        for lab in rep["examples"]:
            ra, rb = rep["results"][a][lab], rep["results"][b][lab]
            xa, xb = ra["results"][0], rb["results"][0]
            cr = ", ".join("-" if c["clip_rank"] is None else str(c["clip_rank"]) for c in rep["cross"][f"{a}_in_{b}"][lab])
            rc = rep.get("recall", {}).get(f"{a}_top1_in_{b}", {}).get(lab)
            rc = ("" if rc is None else "not in pool" if not rc["in_pool"]
                  else "not recalled" if rc["recall_pos"] is None else f"recall #{rc['recall_pos']:,}")
            lines.append(f"| {lab} ({rep['frames'][lab]}) | {xa['human_episode']} @{xa['human_t']} | "
                         f"{xb['human_episode']} @{xb['human_t']} | {xb['part']} | {cr} | {rc} | "
                         f"{xa['s_ft']:.3f} → {xb['s_ft']:.3f} | {xa['s_wr']:.3f} → {xb['s_wr']:.3f} |")
        parts = {}
        for lab in rep["examples"]:
            for r in rep["results"][b][lab]["results"][:3]:
                parts[r["part"]] = parts.get(r["part"], 0) + 1
        lines += ["", f"Parts of EgoDex the {b} pool's top 3 come from: "
                  + ", ".join(f"{k} {v}" for k, v in sorted(parts.items(), key=lambda kv: -kv[1]))]
        k2 = Counter()
        for lab in rep["examples"]:
            k2.update(rep["results"][b][lab].get("parts_k2", {}))
        if k2:
            n = sum(k2.values())
            lines += ["", f"Parts of the {b} pool's Stage II lists (top {rep['config']['k2']} of each example, "
                      f"{n:,} results): " + ", ".join(f"{k} {v / n:.1%}" for k, v in sorted(k2.items(), key=lambda kv: -kv[1]))]
        for p in names:
            ties = rep.get("recall", {}).get(f"lang_ties_{p}")
            if ties:
                lines += ["", f"Samples tied at the best language rank in {p} (median over examples): "
                          f"{int(np.median(list(ties.values()))):,}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", action="append", required=True, help="NAME=POOL_DIR (two or more)")
    ap.add_argument("--examples", type=Path, required=True, help="folder of robot examples (SiMDex files)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top", type=int, default=10, help="results kept per example and pool")
    ap.add_argument("--paper", action="store_true",
                    help="the paper's settings (RetrievalConfig.paper(), AnchorConfig.paper())")
    k1 = ap.add_mutually_exclusive_group()
    k1.add_argument("--k1", type=int, default=None,
                    help="Stage I candidates (default: 10,000, or 1.57%% of a larger pool; D18)")
    k1.add_argument("--k1-fraction", type=float, default=None,
                    help="Stage I candidates as a share of each pool's samples, e.g. 0.0157")
    ap.add_argument("--no-recall-check", action="store_true", help="skip the second Stage I run (recall_check)")
    args = ap.parse_args(argv)
    pools = dict(p.split("=", 1) for p in args.pool)

    first = Path(next(iter(pools.values())))
    acfg = AnchorConfig.paper() if args.paper else AnchorConfig()
    eng = Engine(first, args.examples, flow=False, out_dir=tempfile.mkdtemp(prefix="compare_pools_"), acfg=acfg)
    anchors, frames, texts = {}, {}, {}
    for label in sorted(eng.examples):
        q = eng.example(label)
        t = default_frame(q)
        anchors[label] = episode_anchors(q.episode, acfg, frames=[t])[0]
        frames[label] = int(t)
        texts[label] = anchors[label].meta.get("text", "")
    rcfg = RetrievalConfig.paper() if args.paper else RetrievalConfig()
    if args.k1:
        rcfg = replace(rcfg, k1=args.k1, k1_fraction=0.0)
    elif args.k1_fraction:
        rcfg = replace(rcfg, k1=1, k1_fraction=args.k1_fraction)
    setting = ("paper" if args.paper else "ours") + (
        f", K_I = {rcfg.k1_fraction:.2%} of each pool" + (f", at least {rcfg.k1:,}" if rcfg.k1 > 1 else "")
        if rcfg.k1_fraction else f", K_I = {rcfg.k1:,}")
    rep = {"examples": sorted(anchors), "frames": frames, "anchor_text": texts,
           "config": {"setting": setting, "k1": rcfg.k1, "k1_fraction": rcfg.k1_fraction, "k2": rcfg.k2,
                      "components": list(rcfg.components), "hand_weighting": rcfg.hand_weighting},
           "pools": {}, "results": {}, "cross": {}}
    cfgs = {}
    opened = {}
    for name, d in pools.items():
        t0 = time.time()
        pool = opened[name] = Pool(d)
        cfg = cfgs[name] = rcfg
        rep["pools"][name] = {"dir": str(d), "episodes": len(pool.episodes), "samples": int(len(pool)),
                              "texts": int(pool.text_emb.shape[0]), "k1": min(stage1_size(cfg, len(pool)), len(pool)),
                              "open_s": round(time.time() - t0, 2)}
        t0 = time.time()
        rep["results"][name] = run_pool(pool, anchors, cfg, args.top)
        rep["pools"][name]["search_all_s"] = round(time.time() - t0, 1)
        print(f"{name}: {len(pool):,} samples; {len(anchors)} examples in {rep['pools'][name]['search_all_s']} s", flush=True)
    for a in pools:
        for b in pools:
            if a != b:
                rep["cross"][f"{a}_in_{b}"] = {lab: cross_ranks(rep["results"][a][lab], rep["results"][b][lab])
                                               for lab in rep["examples"]}
    if not args.no_recall_check:
        rep["recall"] = recall_check(opened, anchors, rep, cfgs)
    for p in rep["results"].values():          # the full lists were only needed for the cross ranks
        for r in p.values():
            r.pop("all")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "compare.json").write_text(json.dumps(rep, indent=1))
    (args.out / "compare.md").write_text(summary_md(rep))
    print(f"wrote {args.out / 'compare.json'} and {args.out / 'compare.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
