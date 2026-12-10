#!/usr/bin/env python3
"""Check the Humanoid Everyday H1 conversion against its own camera.

Draws the converted wrists and fingertips (configs/lerobot/humanoid_everyday_h1.json) into the
egocentric RealSense video. The camera pose is the H1-2 URDF's `camera_link` (on the torso, after
the waist yaw), in ROS body axes (x forward, y left, z up) turned into OpenCV axes, plus the
depth-to-colour offset; the colour intrinsics are those of the dataset README for H1. If the
fingertips land on the robot's fingers, the forward kinematics and the hand order are right.
Right hand red-orange, left hand blue-green; the colour of each fingertip follows simdex.viz.

    python scripts/check_h1_overlay.py --dataset DIR --converted DIR --episode 3764 --frames 0,150,300 --out FIG.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simdex.pool import load_simdex  # noqa: E402
from simdex.sources.lerobot import LeRobotDataset, Spec, fetch, joint_values  # noqa: E402
from simdex.urdf import URDF  # noqa: E402
from simdex.viz import FINGER_BGR, label, project_pose, read_frames  # noqa: E402

SPEC = Path(__file__).resolve().parents[1] / "configs" / "lerobot" / "humanoid_everyday_h1.json"
K_H1 = np.array([[606.8150634765625, 0.0, 321.4926452636719],
                 [0.0, 606.3350219726562, 247.55596923828125],
                 [0.0, 0.0, 1.0]])
DEPTH_TO_COLOR_T = np.array([0.014403801411390305, -0.00011738666944438592, 0.0005498263635672629])
ROS_TO_OPENCV = np.array([[0.0, 0.0, 1.0],      # columns: OpenCV x (right) = -y, y (down) = -z, z = x
                          [-1.0, 0.0, 0.0],
                          [0.0, -1.0, 0.0]])
HAND_BGR = {"left": (200, 160, 40), "right": (40, 90, 230)}


def camera_poses(spec: Spec, cols: dict) -> np.ndarray:
    """T_pelvis_camera (T, 4, 4), OpenCV axes, at the colour sensor."""
    body = URDF.load(fetch(spec["urdf"]["body"], spec.dir))
    q = joint_values(spec, cols)
    names = [n for n in q if n in body.by_name]
    T = body.relative(np.stack([q[n] for n in names], 1), names, spec["base_link"], ["camera_link"])[:, 0]
    C = np.eye(4)
    C[:3, :3] = ROS_TO_OPENCV
    C[:3, 3] = ROS_TO_OPENCV @ DEPTH_TO_COLOR_T
    return T @ C


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--converted", type=Path, required=True, help="folder with humanoid_everyday_h1/episode_*.simdex.npz")
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--frames", default="0,100,200")
    ap.add_argument("--spec", type=Path, default=SPEC)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    spec = Spec.load(args.spec)
    ds = LeRobotDataset(args.dataset)
    ep = next(e for e in ds.episodes() if int(e["episode_index"]) == args.episode)
    cols, _ = ds.frames(ep, spec.columns())
    cam = camera_poses(spec, cols)
    conv = load_simdex(args.converted / spec["name"] / f"episode_{args.episode:06d}.simdex.npz")
    frames = [int(f) for f in args.frames.split(",")]
    imgs = read_frames(ds.video_file(ep, spec["video_key"]), frames)
    tiles = []
    for t in frames:
        img = imgs[t].copy()
        for h, side in enumerate(("left", "right")):
            if not conv["valid"][t, h]:
                continue
            uv_w, _ = project_pose(conv["wrist_pos"][t, h], cam[t], K_H1)
            uv_f, _ = project_pose(conv["fingertips"][t, h], cam[t], K_H1)
            if np.isfinite(uv_w).all():
                w = tuple(int(round(v)) for v in uv_w)
                cv2.circle(img, w, 7, HAND_BGR[side], 2)
                for f in range(5):
                    if np.isfinite(uv_f[f]).all():
                        p = tuple(int(round(v)) for v in uv_f[f])
                        cv2.line(img, w, p, HAND_BGR[side], 1)
                        cv2.circle(img, p, 5, FINGER_BGR[f], -1)
        tiles.append(label(img, f"episode {args.episode} frame {t}"))
    sheet = np.concatenate(tiles, axis=1)
    sheet = label(sheet, "right hand: red ring, left hand: blue ring; tips: thumb red, index orange, middle green, "
                         "ring blue, little purple", y=470, scale=0.45)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet)
    print(args.out, json.dumps({"task": conv["meta"]["task"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
