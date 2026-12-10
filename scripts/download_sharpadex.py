#!/usr/bin/env python3
"""Download parts of SharpaDex v1.0 (Hugging Face: Sharpa-Robotics/SharpaDex-v1.0).

SharpaDex v1.0 is released under CC BY-NC 4.0 (non-commercial use, with
attribution). Files are written directly into --local-dir (no second copy in the
Hugging Face cache).

Examples:
    # one complete collection season (both LeRobot exports, all streams)
    python scripts/download_sharpadex.py --local-dir $SHARPADEX_DIR \
        --season staple_paper/season_POC22048_2026_06_23_15_33_21_train

    # numeric part (meta + data) of every season, LeRobot v3.0 export
    # (v3.0 stores a season in a few files; its numbers equal the v2.1 export)
    python scripts/download_sharpadex.py --local-dir $SHARPADEX_DIR --numeric

    # head-camera video of a few episodes
    python scripts/download_sharpadex.py --local-dir $SHARPADEX_DIR --video \
        staple_paper/season_POC22048_2026_06_23_15_33_21_train:3 ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = "Sharpa-Robotics/SharpaDex-v1.0"
NUMERIC_EXPORT = "lerobot_v3.0"   # few files per season
VIDEO_EXPORT = "lerobot_v2.1"     # one video file per episode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local-dir", type=Path, required=True)
    ap.add_argument("--revision", default="main", help="dataset revision (commit) to download")
    ap.add_argument("--season", action="append", default=[], help="TASK/SEASON to download completely")
    ap.add_argument("--numeric", action="store_true", help=f"meta/ and data/ of every season ({NUMERIC_EXPORT})")
    ap.add_argument("--video", nargs="*", default=[], metavar="TASK/SEASON:EPISODE",
                    help=f"head-camera videos of single episodes ({VIDEO_EXPORT})")
    ap.add_argument("--camera", default="observation.images.head_left")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    from huggingface_hub import snapshot_download

    patterns = ["README.md"]
    for season in args.season:
        patterns.append(season.rstrip("/") + "/*")
    if args.numeric:
        patterns += [f"*/*/{NUMERIC_EXPORT}/meta/*", f"*/*/{NUMERIC_EXPORT}/data/*"]
    for item in args.video:
        season, ep = item.rsplit(":", 1)
        patterns.append(f"{season}/{VIDEO_EXPORT}/videos/chunk-*/{args.camera}/episode_{int(ep):06d}.mp4")
    path = snapshot_download(REPO, repo_type="dataset", revision=args.revision, local_dir=args.local_dir,
                             allow_patterns=patterns, max_workers=args.workers)
    print(f"downloaded into {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
