#!/usr/bin/env python3
"""Pick SharpaDex episodes for figures and the demo at random (fixed seed), never by hand.

Chooses N tasks, one season per task and K episodes per season from the converted files,
writes the list as JSON and prints one TASK/SEASON:EPISODE per line, the form that
`scripts/download_sharpadex.py --video` takes.

    python scripts/pick_display_episodes.py [--n-tasks 12] [--per-task 2] [--seed 0] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simdex import paths  # noqa: E402


def pick(converted: Path, n_tasks: int, per_task: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    tasks = sorted(p.name for p in converted.iterdir() if p.is_dir())
    out = []
    for task in sorted(rng.choice(tasks, size=min(n_tasks, len(tasks)), replace=False)):
        seasons = sorted(p.name for p in (converted / task).iterdir() if p.is_dir())
        season = seasons[int(rng.integers(len(seasons)))]
        eps = sorted(int(f.name.split("_")[1].split(".")[0]) for f in (converted / task / season).glob("episode_*.simdex.npz"))
        for e in sorted(rng.choice(eps, size=min(per_task, len(eps)), replace=False)):
            out.append({"task": str(task), "season": season, "episode_index": int(e)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--converted", type=Path, default=None, help="default: SIMDEX_WORK/cache/sharpadex_simdex")
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    converted = Path(args.converted or paths.work("cache", "sharpadex_simdex"))
    picks = pick(converted, args.n_tasks, args.per_task, args.seed)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seed": args.seed, "n_tasks": args.n_tasks, "per_task": args.per_task,
                                        "episodes": picks}, indent=1))
    for p in picks:
        print(f"{p['task']}/{p['season']}:{p['episode_index']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
