"""End-to-end smoke test on real data: EgoDex test split -> small pool -> retrieval.

A fixed subset (every 16th episode of the sorted test split) is converted and pooled in a
temporary folder; fixed random queries are retrieved and their top 10 compared with the
archived result in tests/data/smoke_egodex_expected.json. Then one SharpaDex season is
converted from the downloaded files, two of its episodes become robot anchors (every 300th
frame) and their top 10 are compared too. The archive holds only sample IDs (episode, frame,
mirrored), rank sums and counts, no EgoDex data.

    python tests/smoke.py            # run and compare
    python tests/smoke.py --update   # run and rewrite the archive (after an intended change)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from simdex import paths  # noqa: E402
from simdex.pool import Pool, PoolConfig, build_pool  # noqa: E402
from simdex.retrieval import RetrievalConfig, stage1, stage2  # noqa: E402
from simdex.sources.egodex import EgoDexConfig, convert_episode  # noqa: E402

EXPECTED = Path(__file__).parent / "data" / "smoke_egodex_expected.json"
EVERY = 16
N_QUERIES = 8
TOP = 10
ROBOT_SEASON = "staple_paper/season_POC22048_2026_06_23_15_33_21_train"
ROBOT_EPISODES = (0, 50)
ROBOT_STRIDE = 300


def egodex_test_dir() -> Path | None:
    root = paths.maybe("EGODEX_DIR")
    if root is None:
        return None
    d = Path(root) / "test"
    return d if d.is_dir() else None


def sharpadex_season_dir() -> Path | None:
    root = paths.maybe("SHARPADEX_DIR")
    if root is None:
        return None
    d = Path(root) / ROBOT_SEASON
    return d if (d / "lerobot_v3.0" / "meta" / "info.json").exists() else None


def run_robot(work: Path, pool: Pool, cfg: RetrievalConfig) -> dict | None:
    from simdex import language
    from simdex.anchors import AnchorConfig, episode_anchors
    from simdex.mine import mine
    from simdex.sources.sharpadex import convert_season

    season_dir = sharpadex_season_dir()
    if season_dir is None:
        return None
    out = work / "sharpadex"
    report = convert_season(season_dir, out)
    files = [out / ROBOT_SEASON / f"episode_{e:06d}.simdex.npz" for e in ROBOT_EPISODES]
    anchors = [a for f in files for a in episode_anchors(f, AnchorConfig(stride=ROBOT_STRIDE),
                                                         encode=lambda t: language.encode(t, device="cpu"))]
    per_anchor, union, _ = mine(pool, anchors, cfg)
    res = []
    for aid, g in per_anchor.groupby("anchor_id", sort=True):
        g = g.sort_values("rank").head(TOP)
        res.append({"anchor_id": aid, "top": [{"episode_id": r.human_episode, "t": int(r.human_t),
                                               "mirrored": bool(r.mirrored), "rho": int(r.rho)} for r in g.itertuples()]})
    return {"season": ROBOT_SEASON, "converted": {k: report[k] for k in ("episodes", "frames", "written")},
            "issues": len(report["issues"]), "anchors": res, "mined_samples": int(len(union))}


def select_files(test_dir: Path) -> list[Path]:
    files = sorted(test_dir.rglob("*.hdf5"), key=lambda p: (p.parent.name, int(p.stem) if p.stem.isdigit() else p.stem))
    return files[::EVERY]


def run(work: Path) -> dict:
    from simdex import language

    test_dir = egodex_test_dir()
    src = work / "simdex"
    files = [f for f in (convert_episode(h5, src, EgoDexConfig()) for h5 in select_files(test_dir)) if f]
    meta = build_pool(sorted(files), work / "pool", PoolConfig(), human=True, workers=0,
                      encode=lambda texts: language.encode(texts, device="cpu"))
    pool = Pool(work / "pool")
    cfg = RetrievalConfig()
    rng = np.random.default_rng(0)
    queries = np.sort(rng.choice(len(pool), size=N_QUERIES, replace=False))
    ep_of = np.asarray(pool.sample_episode)
    out = []
    for q in queries:
        a = pool.anchor(int(q))
        res = stage2(pool, a, stage1(pool, a, cfg), cfg)
        top = [{"episode_id": pool.episodes[ep_of[i]]["episode_id"], "t": int(pool.sample_t[i]),
                "mirrored": bool(pool.episodes[ep_of[i]]["mirrored"]), "rho": int(r)}
               for i, r in zip(res["sample"][:TOP], res["rho"][:TOP])]
        out.append({"query": pool.sample_info(int(q)) | {"sample": int(q)}, "top": top,
                    "own_episode_first": bool(ep_of[res["sample"][0]] == ep_of[q])})
    for o in out:                                  # archive sample IDs only: no local paths, no EgoDex text
        o["query"].pop("video", None)
        o["query"].pop("task", None)
    stats = {k: meta["stats"][k] for k in ("episodes", "episodes_with_samples", "mirrored_episodes", "frames",
                                           "frames_removed_by_speed", "samples", "distinct_texts")}
    return {"every": EVERY, "files": len(files), "stats": stats, "queries": out, "robot": run_robot(work, pool, cfg)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    args = ap.parse_args(argv)
    if egodex_test_dir() is None:
        print("EgoDex test split not found (EGODEX_DIR); nothing to do")
        return 0
    with tempfile.TemporaryDirectory(prefix="simdex_smoke_") as tmp:
        got = run(Path(tmp))
    if args.update:
        EXPECTED.parent.mkdir(parents=True, exist_ok=True)
        EXPECTED.write_text(json.dumps(got, indent=1) + "\n")
        print(f"wrote {EXPECTED}")
        return 0
    want = json.loads(EXPECTED.read_text())
    ok = got == want
    print("smoke test:", "same as archive" if ok else "DIFFERS from archive")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
