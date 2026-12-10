"""One picture of a pool comparison (scripts/compare_pools.py): a row per robot example with the
middle frame of the robot clip and of each pool's best human clip, captioned below the frames
(nothing is drawn on them).

    python scripts/compare_figure.py --compare DIR/compare.json --examples DIR --out FIG.jpg \
        [--video-dir DIR [--fetch]]

A human clip's video is the one its pool records; when that file is not there, DIR/<split>/<task>/<n>.mp4
under --video-dir, which --fetch fills from Apple's EgoDex zips (only the videos needed).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import textwrap
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simdex.app import Engine, _cover, _fit  # noqa: E402
from simdex.fetch import fetch_egodex_episodes, split_episode_id  # noqa: E402

TILE = (320, 180)
LINES, WIDTH = 4, 50          # caption lines under each frame, characters per line


def caption(img: np.ndarray, lines: list[str]) -> np.ndarray:
    """The frame with a white band below it holding the text (wrapped; nothing is drawn on the frame)."""
    wrapped = [w for line in lines for w in (textwrap.wrap(line, WIDTH) or [""])][:LINES]
    band = np.full((10 + 18 * LINES, img.shape[1], 3), 255, np.uint8)
    for k, line in enumerate(wrapped):
        cv2.putText(band, line, (4, 17 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([img, band])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", type=Path, required=True)
    ap.add_argument("--examples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--video-dir", type=Path, default=None)
    ap.add_argument("--fetch", action="store_true", help="download missing videos into --video-dir")
    args = ap.parse_args(argv)
    rep = json.loads(args.compare.read_text())
    names = list(rep["pools"])

    def video_for(e):
        v = e.get("video")
        if v and Path(v).exists():
            return Path(v)
        if args.video_dir:
            split, task, n = split_episode_id(e["episode_id"])
            p = args.video_dir / split / task / f"{n}.mp4"
            return p if p.exists() else None
        return None

    engines = {p: Engine(rep["pools"][p]["dir"], args.examples, flow=False, human_view="video",
                         flip_mirrored=False, video_for=video_for, out_dir=tempfile.mkdtemp(prefix="compare_fig_"))
               for p in names}
    by_id = {p: {e["episode_id"]: e for e in engines[p].pool.episodes} for p in names}
    if args.fetch and args.video_dir:
        need = []
        for p in names:
            for lab in rep["examples"]:
                r = rep["results"][p][lab]["results"][0]
                e = by_id[p][r["human_episode"]]
                if video_for(e) is None:
                    need.append(r["human_episode"])
        if need:
            res = fetch_egodex_episodes(args.video_dir, sorted(set(need)))
            for f in res["failed"]:
                print("not fetched:", f)
    rows = []
    for lab in rep["examples"]:
        eng0 = engines[names[0]]
        q = eng0.example(lab)
        t = rep["frames"][lab]
        robot = eng0.robot_frames(q, t)
        text = rep.get("anchor_text", {}).get(lab, "")
        tiles = [caption(_cover(robot[len(robot) // 2], TILE, center_y=0.55), [f"{lab} @{t}", f'"{text}"'])]
        for p in names:
            r = rep["results"][p][lab]["results"][0]
            e = by_id[p][r["human_episode"]]
            frames, how = engines[p].human_clip(e, int(r["human_t"]), bool(r["mirrored"]))
            img = _fit(frames[len(frames) // 2], TILE)
            mirror = " (mirrored)" if r["mirrored"] else ""
            tiles.append(caption(img, [f"{r['human_episode']} @{r['human_t']}{mirror}",
                                       f"fingertip {r['s_ft']:.2f}  wrist {r['s_wr']:.2f}  "
                                       f"lang {r['sim_lang']:.2f}" + ("  [no video: drawn]" if how == "drawn" else ""),
                                       f'"{e.get("task", "")}"']))
        gap = np.full((tiles[0].shape[0], 8, 3), 255, np.uint8)
        row = tiles[0]
        for tl in tiles[1:]:
            row = np.hstack([row, gap, tl])
        rows.append(row)
        rows.append(np.full((10, row.shape[1], 3), 255, np.uint8))
    head = np.full((34, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, "robot clip | " + " | ".join(f"best human clip, {p} pool" for p in names) +
                "   (middle frame of each 1-second clip; Stage I + II)", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (30, 30, 30), 1, cv2.LINE_AA)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.vstack([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
