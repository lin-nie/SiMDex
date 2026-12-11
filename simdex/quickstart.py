"""One query on a small example, starting from nothing.

    simdex quickstart [--out DIR] [--per-task 20] [--no-video] [--egodex-dir EGODEX_ROOT]

(`simdex demo` runs steps 1-3 the same way, into the same folder, and then opens the demo page.)

1. EgoDex: the first episodes of ten test-split tasks, read out of Apple's official zip (with the
   defaults 0.77 GB; 0.16 GB with --no-video). --egodex-dir uses a local EgoDex copy instead.
2. Converts them to the SiMDex format and builds a small human pool, plus the optical-flow cache
   for Stage III when the videos are there.
3. SharpaDex v1.0: the numeric part of one collection season and the head-camera video of one
   episode, from Hugging Face (about 100 MB).
4. One query: the robot clip (a frame of that episode and the next 30) against the pool. Prints
   the three most similar human clips with the rank of each part of the motion, and writes the
   side-by-side video DIR/result.mp4.

EgoDex is CC BY-NC-ND (Apple) and SharpaDex v1.0 is CC BY-NC 4.0 (Sharpa Robotics): both are
downloaded from their official sources for your own non-commercial use.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .fetch import QUICKSTART_ROBOT, QUICKSTART_TASKS

ROBOT_SEASON, ROBOT_EPISODE = QUICKSTART_ROBOT
DEFAULT_OUT = Path("~/simdex_demo").expanduser()       # shared by simdex quickstart and simdex demo


def egodex_files(root: Path, split: str, tasks, per_task: int) -> list[Path]:
    out = []
    for t in tasks:
        files = sorted((Path(root) / split / t).glob("*.hdf5"), key=lambda p: int(p.stem) if p.stem.isdigit() else -1)
        out += files[:per_task]
    return out


def prepare(out: Path, tasks=QUICKSTART_TASKS, per_task: int = 20, video: bool = True, flow: bool = True,
            egodex_dir: Path | None = None, sharpadex_dir: Path | None = None, season: str = ROBOT_SEASON,
            episode: int = ROBOT_EPISODE, workers: int | None = None, log=print) -> dict:
    """Steps 1-3: EgoDex example episodes -> human pool (and flow cache); one SharpaDex season -> robot
    clips. Steps already done by an earlier run are skipped."""
    from . import flow as F
    from .fetch import fetch_egodex, fetch_sharpadex
    from .pool import PoolConfig, build_pool
    from .sources import egodex as E
    from .sources.sharpadex import convert_season
    from .workers import process_pool

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    workers = workers or min(8, os.cpu_count() or 1)
    times, t_all = {}, time.time()

    t0 = time.time()
    root = Path(egodex_dir) if egodex_dir else out / "egodex"
    if egodex_dir is None:
        log("1/4  EgoDex: fetching the example episodes from Apple's official zip")
        fetch_egodex(root, "test", tasks, per_task, video, log=log)
    else:
        log(f"1/4  EgoDex: using the copy in {root}")
    files = egodex_files(root, "test", tasks, per_task)
    if not files:
        raise SystemExit(f"no EgoDex files under {root}/test for the tasks {list(tasks)}")
    times["egodex_fetch_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    log(f"2/4  converting {len(files)} EgoDex episodes and building the human pool")
    conv = out / "egodex_simdex"
    todo = [f for f in files if not (conv / f.parent.name / f"{f.stem}.simdex.npz").exists()]
    if todo:
        with process_pool(workers) as ex:
            res = list(ex.map(E._convert_one, [(f, conv, E.EgoDexConfig()) for f in todo], chunksize=4))
        errors = [r for r in res if r[0] == "error"]
        if errors:
            log(f"     {len(errors)} episodes could not be converted, e.g. {errors[0][1]}: {errors[0][2]}")
    simdex_files = [conv / f.parent.name / f"{f.stem}.simdex.npz" for f in files]
    simdex_files = [f for f in simdex_files if f.exists()]
    pool_dir = out / "pool"
    meta_file = pool_dir / "meta.json"
    if meta_file.exists() and json.loads(meta_file.read_text()).get("n_files") == len(simdex_files):
        meta = json.loads(meta_file.read_text())                 # built by an earlier run
    else:
        for f in ("flow_stats.npy", "flow_meta.json"):
            (pool_dir / f).unlink(missing_ok=True)
        meta = build_pool(simdex_files, pool_dir, PoolConfig(), human=True, workers=workers, device="cpu",
                          name="quickstart")
    st = meta["stats"]
    log(f"     pool: {st['samples']:,} one-second clips from {st['episodes_with_samples']} of the {st['episodes']} "
        "episodes (the others have no one-second stretch with well-tracked hands)")
    use_flow = flow and video
    if use_flow and not (pool_dir / "flow_stats.npy").exists():
        log("     Stage III: optical flow of the human videos")
        fm = F.build_cache(pool_dir, F.FlowConfig(), workers=workers)
        if fm["errors"]:
            log(f"     flow: {len(fm['errors'])} videos could not be read")
    times["pool_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    log("3/4  SharpaDex: one season (numeric) and one episode video from Hugging Face")
    src = Path(sharpadex_dir) / season if sharpadex_dir else None
    if src is None or not (src / "lerobot_v3.0" / "meta" / "info.json").exists():
        src = fetch_sharpadex(out / "sharpadex", season, [episode], log=log)
    robot_file = out / "sharpadex_simdex" / season / f"episode_{episode:06d}.simdex.npz"
    if not robot_file.exists():
        convert_season(src, out / "sharpadex_simdex")         # writes OUT/sharpadex_simdex/TASK/SEASON/episode_*.simdex.npz
    times["robot_s"] = round(time.time() - t0, 1)
    task = season.split("/")[0]
    return {"out": out, "files": files, "pool_dir": pool_dir, "meta": meta, "use_flow": use_flow,
            "robot_file": robot_file, "robot_dir": out / "sharpadex_simdex", "robot_label": f"{task} / episode {episode}",
            "times": times, "t_all": t_all}


def run(out: Path, tasks=QUICKSTART_TASKS, per_task: int = 20, video: bool = True, flow: bool = True,
        egodex_dir: Path | None = None, sharpadex_dir: Path | None = None, season: str = ROBOT_SEASON,
        episode: int = ROBOT_EPISODE, frame: int | None = None, workers: int | None = None, log=print) -> dict:
    """prepare(), then step 4: one query from the command line."""
    from .search import run as search

    out = Path(out)
    prep = prepare(out, tasks, per_task, video, flow, egodex_dir, sharpadex_dir, season, episode, workers, log)
    files, meta, times, t_all = prep["files"], prep["meta"], prep["times"], prep["t_all"]
    robot_file = prep["robot_file"]
    t0 = time.time()
    log("4/4  query\n")
    result = search(prep["pool_dir"], robot_file, frame=frame, video=out / "result.mp4", flow=prep["use_flow"], log=log)
    times["search_s"] = round(time.time() - t0, 1)
    times["total_s"] = round(time.time() - t_all, 1)
    summary = {"out": str(out), "egodex_episodes": len(files), "pool": meta["stats"], "robot_episode": str(robot_file),
               "result": result, "times": times}
    (out / "quickstart.json").write_text(json.dumps(summary, indent=1, default=str))
    log(f"\ndone in {times['total_s'] / 60:.1f} min; details in {out / 'quickstart.json'}")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for everything, about 1 GB (default: %(default)s)")
    ap.add_argument("--tasks", default=",".join(QUICKSTART_TASKS), help="EgoDex test tasks, comma-separated")
    ap.add_argument("--per-task", type=int, default=20, help="episodes per task")
    ap.add_argument("--no-video", action="store_true", help="EgoDex pose files only: faster, no Stage III, drawn human clips")
    ap.add_argument("--no-flow", action="store_true", help="skip Stage III")
    ap.add_argument("--egodex-dir", type=Path, default=None, help="local EgoDex root (holds test/) instead of downloading")
    ap.add_argument("--sharpadex-dir", type=Path, default=None, help="local SharpaDex v1.0 copy, if you have one")
    ap.add_argument("--season", default=ROBOT_SEASON, help="SharpaDex TASK/SEASON for the query")
    ap.add_argument("--episode", type=int, default=ROBOT_EPISODE)
    ap.add_argument("--frame", type=int, default=None, help="robot frame (default: where the hands clearly move)")
    ap.add_argument("--workers", type=int, default=None, help="processes (default: up to 8)")
    args = ap.parse_args(argv)
    run(args.out, [t for t in args.tasks.split(",") if t], args.per_task, not args.no_video, not args.no_flow,
        args.egodex_dir, args.sharpadex_dir, args.season, args.episode, args.frame, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
