"""The demo page on your own machine, starting from nothing.

    simdex demo [--out DIR] [--egodex-dir EGODEX_ROOT] [--port 7860]

Steps 1-3 of `simdex quickstart` (skipped when already done): the first 20 episodes of ten EgoDex
test-split tasks, read out of Apple's official zip, become a small human pool; one SharpaDex v1.0
collection season becomes the robot examples. Then the page opens on http://127.0.0.1:7860 with a
Sharpa Wave hand unscrewing a bottle cap and its three most similar human clips. Choose other frames
or episodes there, or upload your own episode. With --egodex-dir, a full EgoDex download (the folder
that holds test/) is used instead of downloading the example episodes.

EgoDex is CC BY-NC-ND (Apple) and SharpaDex v1.0 is CC BY-NC 4.0 (Sharpa Robotics): both are
downloaded from their official sources for your own non-commercial use.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .fetch import QUICKSTART_TASKS
from .quickstart import DEFAULT_OUT, ROBOT_EPISODE, ROBOT_SEASON, prepare


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for everything, about 1 GB (default: %(default)s)")
    ap.add_argument("--egodex-dir", type=Path, default=None, help="local EgoDex root (holds test/) instead of downloading")
    ap.add_argument("--sharpadex-dir", type=Path, default=None, help="local SharpaDex v1.0 copy, if you have one")
    ap.add_argument("--tasks", default=",".join(QUICKSTART_TASKS), help="EgoDex test tasks, comma-separated")
    ap.add_argument("--per-task", type=int, default=20, help="episodes per task")
    ap.add_argument("--no-video", action="store_true", help="EgoDex pose files only: faster, no Stage III, drawn human clips")
    ap.add_argument("--season", default=ROBOT_SEASON, help="SharpaDex TASK/SEASON for the robot examples")
    ap.add_argument("--episode", type=int, default=ROBOT_EPISODE, help="the episode the page opens with")
    ap.add_argument("--paper", action="store_true",
                    help="the paper's settings: Stage II's four components with equal hand weights, "
                         "10,000 Stage I candidates, robot clips neither speed-filtered nor smoothed")
    ap.add_argument("--workers", type=int, default=None, help="processes (default: up to 8)")
    ap.add_argument("--host", default="127.0.0.1", help="default: this machine only")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args(argv)
    prep = prepare(args.out, [t for t in args.tasks.split(",") if t], args.per_task, not args.no_video, True,
                   args.egodex_dir, args.sharpadex_dir, args.season, args.episode, args.workers)
    print(f"4/4  demo page: http://{args.host}:{args.port} (Ctrl+C to stop)")
    from .app import serve

    serve(prep["pool_dir"], prep["robot_dir"], featured=prep["robot_label"], paper=args.paper, flow=prep["use_flow"],
          host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
