#!/usr/bin/env python3
"""D9 check: where is SharpaDex's `hand_base_link` (the TCP) in the Wave hand URDF?

Draws the Wave finger chains computed from the recorded joint angles into a head camera
(through the published camera-frame TCP poses) and into the wrist cameras (through their
fixed hand-base extrinsics), once for each hypothesis of the TCP origin along the hand's
+z axis: the flange (0 mm) and the hand's root link `*_hand_C_MC` (29.5 mm further).
The circle marks the flange under each hypothesis.

    python scripts/check_tcp_origin.py --season TASK/SEASON --episode 0 --frames 100,300 \\
        --camera head_left --out FIG.jpg

Needs the season's LeRobot v2.1 videos and its calibration (scripts/fetch_sharpadex_calibration.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simdex import paths  # noqa: E402
from simdex.sources.sharpadex import HAND_JOINT_SUFFIXES, HAND_SLICES, HANDS, WAVE_URDF_COMMIT  # noqa: E402
from simdex.urdf import URDF  # noqa: E402
from simdex.viz import read_frames  # noqa: E402

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HYPOTHESES = (("flange, 0 mm", 0.0, (0, 220, 255)), ("C_MC, 29.5 mm", 0.0295, (255, 80, 0)))


def flange_urdf(side: str) -> Path:
    """The `_with_flange` variant of the Wave URDF at the pinned commit (cached under work/)."""
    import requests

    d = paths.work("cache", "wave_urdf", WAVE_URDF_COMMIT[:12])
    f = d / f"{side}_sharpa_wave_with_flange.urdf"
    if not f.exists():
        url = (f"https://raw.githubusercontent.com/sharpa-robotics/sharpa-urdf-usd-xml/{WAVE_URDF_COMMIT}/wave_01/"
               f"{side}_sharpa_wave/{side}_sharpa_wave_with_flange.urdf")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        d.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    return f


def chains(season_dir: Path, episode: int):
    """Per hand: finger chains (flange first) and link positions (N, 3) in the flange frame."""
    df = pd.read_parquet(season_dir / "lerobot_v2.1" / "data" / f"chunk-{episode // 1000:03d}" / f"episode_{episode:06d}.parquet",
                         columns=["observation.state"])
    state = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
    out = {}
    for side in HANDS:
        u = URDF.load(flange_urdf(side))
        ch = {f: [f"{side}_hand_flange"] + [j.child for j in u.chain(f"{side}_{f}_fingertip")] for f in FINGERS}
        links = sorted({l for v in ch.values() for l in v})
        T = u.fk(state[:, HAND_SLICES[side]], [f"{side}_{s}" for s in HAND_JOINT_SUFFIXES], links)
        out[side] = (ch, {l: T[:, i, :3, 3] for i, l in enumerate(links)})
    return out


def draw(img, uv, color, zoom):
    pts = [(int(a * zoom), int(b * zoom)) for a, b in uv if np.isfinite(a) and np.isfinite(b)]
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, a, b, color, 1, cv2.LINE_AA)
    for q in pts[1:]:
        cv2.circle(img, q, 3, color, -1, cv2.LINE_AA)
    if pts:
        cv2.circle(img, pts[0], 6, color, 2, cv2.LINE_AA)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", required=True, help="TASK/SEASON")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--frames", default="100,300,500")
    ap.add_argument("--camera", default="head_left", choices=("head_left", "head_right", "wrist_left", "wrist_right"))
    ap.add_argument("--zoom", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    season_dir = paths.get("SHARPADEX_DIR") / args.season
    calib_dir = paths.work("data", "sharpadex_calib", args.season)
    calib = json.loads((calib_dir / "lerobot_v3.0" / "meta" / "camera_calibration.json").read_text())
    cam = calib["calibrations"][0]["cameras"][args.camera]
    K = np.array(cam["camera_matrix"], dtype=np.float64)
    geo = chains(season_dir, args.episode)
    video = (season_dir / "lerobot_v2.1" / "videos" / f"chunk-{args.episode // 1000:03d}" /
             f"observation.images.{args.camera}" / f"episode_{args.episode:06d}.mp4")
    frames = [int(x) for x in args.frames.split(",")]
    imgs = read_frames(video, frames)
    ctcp = np.load(calib_dir / "camera_tcp" / f"episode_{args.episode:06d}.npz") if args.camera.startswith("head") else None
    tiles = []
    for fr in frames:
        big = cv2.resize(imgs[fr], None, fx=args.zoom, fy=args.zoom, interpolation=cv2.INTER_CUBIC)
        sides = HANDS if ctcp is not None else (args.camera.split("_")[1],)
        for side in sides:
            if ctcp is not None:
                pose = ctcp[f"{side}_arm_tcp_in_{args.camera}_camera"][fr].astype(np.float64)
                R, t = Rotation.from_rotvec(pose[3:]).as_matrix(), pose[:3]
            else:
                T = np.array(cam["T_camera_hand_base"], dtype=np.float64)
                R, t = T[:3, :3], T[:3, 3]
            ch, pos = geo[side]
            for _, off, color in HYPOTHESES:
                for f in FINGERS:
                    P = np.stack([pos[l][fr] for l in ch[f]]) - np.array([0.0, 0.0, off])   # in hand_base_link
                    Xc = P @ R.T + t
                    if ctcp is not None:
                        uv = (Xc[:, :2] / Xc[:, 2:]) @ K[:2, :2].T + K[:2, 2]
                    else:
                        Xc = np.where(Xc[:, 2:] > 1e-3, Xc, np.nan)
                        uv, _ = cv2.fisheye.projectPoints(np.nan_to_num(Xc).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K,
                                                          np.array(cam["dist_coeffs"], dtype=np.float64).reshape(4, 1))
                        uv = np.where(np.isfinite(Xc[:, :1]), uv.reshape(-1, 2), np.nan)
                    draw(big, uv, color, args.zoom)
        cv2.putText(big, f"{args.camera} ep {args.episode} frame {fr}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(big)
    legend = np.zeros((34, tiles[0].shape[1] * len(tiles), 3), np.uint8)
    x = 10
    for name, _, color in HYPOTHESES:
        cv2.circle(legend, (x + 8, 17), 7, color, -1)
        cv2.putText(legend, f"TCP origin = {name}", (x + 22, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        x += 330
    cv2.putText(legend, "open circle: the flange under that hypothesis", (x, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.concatenate([legend, np.concatenate(tiles, axis=1)], axis=0))
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
