#!/usr/bin/env python3
"""Estimate the fixed rotation from EgoDex (ARKit) wrist-joint axes to the SiMDex wrist frame (D1).

The canonical wrist frame (format/simdex_format_v0.1.md): +x from the wrist to the middle-finger
knuckle, +z the palm normal (out of the palm), +y = z x x. For each well-tracked frame of a
random set of episodes, those axes are measured in the ARKit wrist-joint coordinates from the
knuckle positions; the frames are averaged and projected onto SO(3). The result was frozen in
simdex/sources/egodex.py (C_ARKIT); this script shows where it came from and compares.

    python scripts/estimate_wrist_frames.py [--egodex-dir DIR] [--n-episodes 60] [--seed 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simdex import paths  # noqa: E402
from simdex.geometry import project_to_so3, relative_angle  # noqa: E402
from simdex.sources.egodex import C_ARKIT  # noqa: E402


def local(R, o, q):
    """R^T (q - o) per frame."""
    return np.einsum("nji,nj->ni", R, q - o)


def measure(files, side: str, min_conf: float):
    """Per-frame canonical axes (columns) in ARKit wrist coordinates, and hand sizes."""
    axes, sizes = [], []
    for p in files:
        with h5py.File(p, "r") as f:
            tr = f["transforms"]
            W = tr[f"{side}Hand"][()]
            R, o = W[:, :3, :3], W[:, :3, 3]
            knuckle = {n: tr[f"{side}{n}FingerKnuckle"][()][:, :3, 3] for n in ("Index", "Middle", "Little")}
            mid_tip = tr[f"{side}MiddleFingerTip"][()][:, :3, 3]
            conf = f["confidences"][f"{side}Hand"][()] if "confidences" in f else np.ones(len(W))
        m = conf > min_conf
        if m.sum() < 10:
            continue
        vm, vi, vl = (local(R[m], o[m], knuckle[n][m]) for n in ("Middle", "Index", "Little"))
        x = vm / np.linalg.norm(vm, axis=1, keepdims=True)
        n = np.cross(vi, vl) * (1.0 if side == "right" else -1.0)          # palm normal, out of the palm
        z = n - (n * x).sum(1, keepdims=True) * x
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        y = np.cross(z, x)
        axes.append(np.stack([x, y, z], axis=-1))
        sizes.append((np.linalg.norm(vm, axis=1).mean(), np.linalg.norm(local(R[m], o[m], mid_tip[m]), axis=1).mean()))
    return np.concatenate(axes), np.array(sizes), len(axes)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--egodex-dir", type=Path, default=None, help="default: EGODEX_DIR/test")
    ap.add_argument("--n-episodes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-conf", type=float, default=0.8)
    args = ap.parse_args(argv)
    root = args.egodex_dir or Path(paths.get("EGODEX_DIR")) / "test"
    files = sorted(root.rglob("*.hdf5"))
    rng = np.random.default_rng(args.seed)
    files = [files[i] for i in rng.choice(len(files), min(args.n_episodes, len(files)), replace=False)]
    np.set_printoptions(precision=3, suppress=True)
    for side in ("left", "right"):
        C, sizes, n_ep = measure(files, side, args.min_conf)
        Cbar = project_to_so3(C.mean(0))
        spread = np.degrees(relative_angle(C, np.broadcast_to(Cbar, C.shape)))
        print(f"=== {side}: {len(C)} frames from {n_ep} episodes")
        print("canonical axes in ARKit wrist coordinates (columns x, y, z):")
        print(Cbar)
        print(f"per-frame spread around the mean: median {np.median(spread):.2f} deg, 95% {np.percentile(spread, 95):.2f} deg")
        print(f"angle to the frozen C_ARKIT['{side}']: {np.degrees(relative_angle(Cbar, C_ARKIT[side])):.3f} deg")
        print(f"wrist -> middle knuckle {sizes[:, 0].mean() * 100:.1f} cm; wrist -> middle tip {sizes[:, 1].mean() * 100:.1f} cm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
