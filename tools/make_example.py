#!/usr/bin/env python3
"""Write a synthetic episode in SiMDex format v0.1, plus broken variants.

Usage:
    python make_example.py OUT_DIR

Writes ``good.simdex.npz`` (a two-hand reach-and-grasp, 3 s at 30 fps) and a
few variants with typical mistakes. They are used by the tests of
``simdex_check.py`` and as a template for converters.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

FPS = 30
T = 90

# Open-hand fingertips in the canonical wrist frame of the RIGHT hand, meters:
# +x from the wrist toward the base of the middle finger, +z out of the palm,
# +y = z × x, so the right thumb lies at y < 0.
OPEN_RIGHT = np.array([
    [0.060, -0.050, 0.020],  # thumb
    [0.170, -0.025, 0.000],  # index
    [0.180, 0.000, 0.000],   # middle
    [0.170, 0.020, 0.000],   # ring
    [0.150, 0.040, 0.000],   # little
])
# Closed hand: fingertips curl toward the palm (+z) and back toward the wrist.
CLOSED_RIGHT = np.array([
    [0.080, -0.020, 0.050],
    [0.090, -0.020, 0.070],
    [0.090, 0.000, 0.075],
    [0.085, 0.020, 0.070],
    [0.080, 0.035, 0.060],
])
MIRROR_Y = np.array([1.0, -1.0, 1.0])


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# Wrist axes in the world frame for a palm-down hand with fingers along +X:
# x = +X, z (out of the palm) = -Z, y = z × x = -Y. Columns are the axes.
PALM_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


def make_episode() -> dict:
    t = np.arange(T) / FPS
    close = np.clip((t - 1.0) / 1.0, 0.0, 1.0)[:, None, None]  # close during 1-2 s
    wrist_pos = np.zeros((T, 2, 3))
    wrist_rot = np.zeros((T, 2, 3, 3))
    fingertips = np.zeros((T, 2, 5, 3))
    for h, side in enumerate((1.0, -1.0)):  # left at +Y, right at -Y
        wrist_pos[:, h] = np.stack([
            0.30 + 0.10 * np.minimum(t, 1.0),   # reach forward for 1 s
            side * 0.20 + 0.0 * t,
            0.90 - 0.05 * np.minimum(t, 1.0),   # and down a little
        ], axis=-1)
        yaw = side * 0.3 * np.sin(2 * np.pi * t / 3.0)
        wrist_rot[:, h] = np.stack([rot_z(a) @ PALM_DOWN for a in yaw])
        tips_right = (1 - close) * OPEN_RIGHT + close * CLOSED_RIGHT
        local = tips_right * (MIRROR_Y if h == 0 else 1.0)  # mirror for the left hand
        fingertips[:, h] = wrist_pos[:, h, None, :] + np.einsum("nij,nfj->nfi", wrist_rot[:, h], local)
    meta = {
        "format": "simdex-format/0.1",
        "episode_id": "synthetic_000",
        "source": "synthetic",
        "embodiment": "synthetic_hand",
        "fps": FPS,
        "task": "pick up the cup with both hands",
        "segments": [
            {"start": 0, "end": 30, "text": "reach the cup"},
            {"start": 30, "end": 90, "text": "grasp the cup"},
        ],
    }
    return {
        "wrist_pos": wrist_pos.astype(np.float32),
        "wrist_rot": wrist_rot.astype(np.float32),
        "fingertips": fingertips.astype(np.float32),
        "valid": np.ones((T, 2), dtype=bool),
        "meta_json": np.array(json.dumps(meta)),
    }


def variants(ep: dict) -> dict:
    out = {"good": ep}

    def copy():
        return {k: v.copy() for k, v in ep.items()}

    v = copy()  # millimeters instead of meters -> warning
    v["wrist_pos"] = v["wrist_pos"] * 1000
    v["fingertips"] = v["fingertips"] * 1000
    out["warn_units_mm"] = v

    v = copy()  # hands swapped -> index/little order reversed -> warning
    for k in ("wrist_pos", "wrist_rot", "fingertips", "valid"):
        v[k] = v[k][:, ::-1].copy()
    out["warn_hands_swapped"] = v

    v = copy()  # wrist x axis points backward (rotated 180 deg about z) -> warning
    v["wrist_rot"] = np.einsum("nhij,jk->nhik", v["wrist_rot"], rot_z(np.pi)).astype(np.float32)
    out["warn_axes_flipped"] = v

    v = copy()  # right fingertips mirrored behind the wrist in a quarter of the frames -> warning
    R, o = v["wrist_rot"][: T // 4, 1].astype(float), v["wrist_pos"][: T // 4, 1].astype(float)
    local = np.einsum("nji,nfj->nfi", R, v["fingertips"][: T // 4, 1] - o[:, None])
    local[..., 0] *= -1
    v["fingertips"][: T // 4, 1] = o[:, None] + np.einsum("nij,nfj->nfi", R, local)
    out["warn_middle_behind"] = v

    v = copy()  # timestamps at 30 fps, meta says 60 -> warning
    meta = json.loads(str(v["meta_json"]))
    meta["fps"] = 60
    v["meta_json"] = np.array(json.dumps(meta))
    v["timestamps"] = np.arange(T) / FPS
    out["warn_fps_timestamps"] = v

    v = copy()  # task given as an identifier -> note
    meta = json.loads(str(v["meta_json"]))
    meta["task"] = "pick_place_cup"
    v["meta_json"] = np.array(json.dumps(meta))
    out["note_task_identifier"] = v

    v = copy()  # video path that does not exist -> note
    meta = json.loads(str(v["meta_json"]))
    meta["video"] = "videos/missing.mp4"
    v["meta_json"] = np.array(json.dumps(meta))
    out["note_video_missing"] = v

    v = copy()  # one hand only -> note, still passes
    v["valid"][:, 0] = False
    v["wrist_pos"][:, 0] = np.nan
    out["note_single_hand"] = v

    v = copy()  # scaled rotation matrices -> error
    v["wrist_rot"] = v["wrist_rot"] * 1.1
    out["error_not_rotation"] = v

    v = copy()  # mirror matrix instead of rotation -> error
    v["wrist_rot"] = v["wrist_rot"] * np.array([1.0, 1.0, -1.0], dtype=np.float32)
    out["error_reflection"] = v

    v = copy()  # missing task -> error
    meta = json.loads(str(v["meta_json"]))
    del meta["task"]
    v["meta_json"] = np.array(json.dumps(meta))
    out["error_no_task"] = v

    v = copy()  # NaN inside frames marked valid -> error
    v["fingertips"][10, 1, 2] = np.nan
    out["error_nan_in_valid"] = v

    v = copy()  # fingers missing -> error (four fingertips instead of five)
    v["fingertips"] = v["fingertips"][:, :, :4]
    out["error_four_fingers"] = v
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 1
    out_dir = Path(argv[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ep in variants(make_episode()).items():
        meta = json.loads(str(ep["meta_json"]))
        meta["episode_id"] = f"synthetic_{name}"           # unique ids: the checker rejects duplicates
        np.savez(out_dir / f"{name}.simdex.npz", **{**ep, "meta_json": np.array(json.dumps(meta))})
    print(f"wrote examples to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
