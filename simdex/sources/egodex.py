"""EgoDex (HDF5 + MP4) -> SiMDex format v0.1.

EgoDex (Hoque et al., Apple) is available under CC BY-NC-ND terms. This converter writes
processed files for local use; do not redistribute them.

What it does, per episode (App. B.1 steps (i) and the confidence part of (ii);
the remaining steps run in ``simdex.pool`` for every source alike):

* (i) body-centred frame. EgoDex transforms are in a stationary world frame
  (the ARKit origin), so head motion does not enter the hand trajectories. We
  re-express them in a static per-episode body frame: origin at the median hip
  position, +z up (gravity), +x the hip's forward direction projected on the
  floor, +y = z × x (to the person's left). See DEVIATIONS.md, D2.
* canonical wrist frame: R = R_arkit @ C[hand] (D1).
* (ii, part) validity: a hand is valid in a frame when its hand confidence
  reaches ``min_hand_conf`` and its transforms are finite (D3).
* language: ``llm_description``; for reversible tasks, ``llm_description2`` as
  an alternative, unless the file says which one applies (D14).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np

from ..geometry import project_to_so3

FINGERS = ("Thumb", "IndexFinger", "MiddleFinger", "RingFinger", "LittleFinger")
HANDS = ("left", "right")
# Constant intrinsics of the EgoDex videos (1920 x 1080); some files store an empty matrix.
INTRINSICS = np.array([[736.6339, 0.0, 960.0], [0.0, 736.6339, 540.0], [0.0, 0.0, 1.0]])
VIDEO_SIZE = (1920, 1080)

# D1. Columns: the canonical wrist x, y, z axes in ARKit wrist-joint coordinates.
# +x points from the wrist to the middle-finger knuckle, +z is the palm normal
# from the knuckle plane, +y = z × x. Estimated once on the test split
# (scripts/estimate_wrist_frames.py; per-frame spread 0.4-0.6 deg) and frozen here.
_C_LEFT = np.array([[0.996, -0.091, 0.013],
                    [-0.018, -0.051, 0.999],
                    [-0.090, -0.995, -0.052]])
_C_RIGHT = np.array([[-0.996, -0.090, -0.013],
                     [0.017, -0.051, -0.999],
                     [0.089, -0.995, 0.052]])
C_ARKIT = {"left": project_to_so3(_C_LEFT), "right": project_to_so3(_C_RIGHT)}


@dataclass
class EgoDexConfig:
    min_hand_conf: float = 0.5        # D3: hand-level confidence threshold
    keep_without_confidence: bool = True   # D3: episodes that have no confidences at all
    body_frame: str = "static_hip"    # D2: "static_hip" | "world"


def _decode(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        return [_decode(x) for x in v.tolist()]
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def body_frame(hip: np.ndarray, mode: str = "static_hip") -> np.ndarray:
    """4x4 pose of the body frame in the ARKit world frame (world +y is up)."""
    T = np.eye(4)
    if mode == "world":
        # The ARKit world frame itself, with axes renamed to z up: x = world -z, y = world -x, z = world +y.
        T[:3, :3] = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
        return T
    if mode != "static_hip":
        raise ValueError(f"unknown body frame {mode!r}")
    ok = np.isfinite(hip).all(axis=(1, 2))
    hip = hip[ok]
    up = np.array([0.0, 1.0, 0.0])
    fwd = np.median(hip[:, :3, 2], axis=0)          # hip z axis points forward
    fwd = fwd - up * (fwd @ up)
    if np.linalg.norm(fwd) < 1e-6:
        fwd = np.array([0.0, 0.0, -1.0])
    x = fwd / np.linalg.norm(fwd)
    z = up
    y = np.cross(z, x)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = np.median(hip[:, :3, 3], axis=0)
    return T


def episode_id(task: str, index: str, split: str = "test") -> str:
    """EgoDex numbers episodes again from 0 in every part of the dataset, and most task names occur
    both in the test split and in one training part. IDs therefore carry the part (part1/<task>/<n>),
    except in the test split, whose IDs stay <task>/<n> as before."""
    return f"{task}/{index}" if split == "test" else f"{split}/{task}/{index}"


def descriptions(attrs) -> tuple[str, list[str]]:
    """An episode's instruction and its alternatives (D14). Reversible tasks carry a second description
    (llm_description2): used alone when which_llm_description says 2, left out when it says 1, and
    otherwise kept as an alternative, so that a candidate's language similarity is the better of the two."""
    desc1 = attrs.get("llm_description") or attrs.get("description") or attrs.get("task", "")
    desc2 = attrs.get("llm_description2")
    which = attrs.get("which_llm_description")
    if isinstance(desc2, str) and desc2.strip() and desc2 != "None":
        if str(which) == "2":
            return str(desc2), []
        if str(which) != "1":
            return str(desc1), [desc2]
    return str(desc1), []


def read_episode(h5_path: Path, cfg: EgoDexConfig = EgoDexConfig(), split: str = "test") -> dict:
    """Read one EgoDex episode and return simdex-format arrays plus metadata. split: the part of
    EgoDex it belongs to (test, part1 ... part5, extra), which goes into its episode ID."""
    with h5py.File(h5_path, "r") as f:
        tr = f["transforms"]
        wrist = {h: tr[f"{h}Hand"][()].astype(np.float64) for h in HANDS}
        tips = {h: np.stack([tr[f"{h}{fn}Tip"][()][:, :3, 3] for fn in FINGERS], axis=1).astype(np.float64)
                for h in HANDS}
        hip = tr["hip"][()].astype(np.float64)
        camera = tr["camera"][()].astype(np.float64)
        has_conf = "confidences" in f
        conf = {h: f["confidences"][f"{h}Hand"][()].astype(np.float64) for h in HANDS} if has_conf else None
        K = f["camera"]["intrinsic"][()] if "camera" in f and "intrinsic" in f["camera"] else np.zeros((0, 3))
        attrs = {k: _decode(v) for k, v in f.attrs.items()}

    T = camera.shape[0]
    Tb = body_frame(hip, cfg.body_frame)
    Rb, ob = Tb[:3, :3], Tb[:3, 3]

    wrist_pos = np.zeros((T, 2, 3))
    wrist_rot = np.zeros((T, 2, 3, 3))
    fingertips = np.zeros((T, 2, 5, 3))
    valid = np.zeros((T, 2), dtype=bool)
    for i, h in enumerate(HANDS):
        W = wrist[h]
        wrist_pos[:, i] = (W[:, :3, 3] - ob) @ Rb                      # Rb^T (x - ob)
        wrist_rot[:, i] = np.einsum("ji,njk,kl->nil", Rb, W[:, :3, :3], C_ARKIT[h])
        fingertips[:, i] = (tips[h] - ob) @ Rb
        finite = (np.isfinite(W).all(axis=(1, 2)) & np.isfinite(tips[h]).all(axis=(1, 2))
                  & (np.abs(W[:, :3, 3]).sum(1) > 0))
        if has_conf:
            ok = conf[h] >= cfg.min_hand_conf
        else:
            ok = np.full(T, cfg.keep_without_confidence)
        valid[:, i] = finite & ok
    cam_body = np.einsum("ij,njk->nik", np.linalg.inv(Tb), camera)

    desc1, alternatives = descriptions(attrs)
    which = attrs.get("which_llm_description")
    task_name = attrs.get("task") or h5_path.parent.name
    meta = {
        "format": "simdex-format/0.1",
        "episode_id": episode_id(h5_path.parent.name, h5_path.stem, split),
        "task": str(desc1),
        "task_alternatives": alternatives,
        "fps": 30,
        "source": "EgoDex",
        "embodiment": "human",
        "license": "CC BY-NC-ND (EgoDex, Apple); processed copy for local use only",
        "video": str(h5_path.with_suffix(".mp4").resolve()),
        "egodex": {
            "task": task_name,
            "index": h5_path.stem,
            "split": split,
            "llm_type": attrs.get("llm_type"),
            "which_llm_description": which,
            "has_confidences": has_conf,
            "intrinsics_from_file": bool(np.asarray(K).shape == (3, 3)),
            "body_frame": cfg.body_frame,
            "config": asdict(cfg),
        },
    }
    return {
        "wrist_pos": wrist_pos.astype(np.float32),
        "wrist_rot": wrist_rot.astype(np.float32),
        "fingertips": fingertips.astype(np.float32),
        "valid": valid,
        "meta_json": np.array(json.dumps(meta)),
        "camera_pose": cam_body.astype(np.float32),        # extra key: camera-to-body; camera axes x right, y down, z forward
        "camera_intrinsics": (np.asarray(K) if np.asarray(K).shape == (3, 3) else INTRINSICS).astype(np.float32),
        "hand_confidence": (np.stack([conf[h] for h in HANDS], 1) if has_conf
                            else np.full((T, 2), np.nan)).astype(np.float32),
    }


def convert_episode(h5_path: Path, out_dir: Path, cfg: EgoDexConfig = EgoDexConfig(),
                    split: str = "test") -> Path | None:
    """Write <out_dir>/<task>/<index>.simdex.npz; returns None (writes nothing) if no frame is valid."""
    ep = read_episode(h5_path, cfg, split)
    if not ep["valid"].any():
        return None
    out = out_dir / h5_path.parent.name / f"{h5_path.stem}.simdex.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **ep)
    return out


def _convert_one(args):
    h5, out_dir, cfg, *rest = args
    try:
        return ("ok" if convert_episode(h5, out_dir, cfg, *rest) else "empty"), str(h5), ""
    except Exception as exc:  # noqa: BLE001 - report and continue
        return "error", str(h5), repr(exc)


def main(argv=None) -> int:
    """Convert an EgoDex split: python -m simdex.sources.egodex --split test --workers 16"""
    import argparse
    import time
    from ..workers import process_pool

    from .. import paths

    ap = argparse.ArgumentParser(description="EgoDex -> SiMDex format v0.1")
    ap.add_argument("--egodex-dir", type=Path, default=None, help="EgoDex root (default: EGODEX_DIR)")
    ap.add_argument("--split", default="test", help="test, part1 ... part5 or extra (also part of the episode IDs)")
    ap.add_argument("--out", type=Path, default=None, help="default: SIMDEX_WORK/cache/egodex_simdex/<split>")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="convert only the first N episodes (sorted)")
    ap.add_argument("--min-hand-conf", type=float, default=EgoDexConfig.min_hand_conf)
    args = ap.parse_args(argv)

    root = Path(args.egodex_dir or paths.get("EGODEX_DIR")) / args.split
    out = Path(args.out or paths.work("cache", "egodex_simdex", args.split))
    files = sorted(root.rglob("*.hdf5"), key=lambda p: (p.parent.name, int(p.stem) if p.stem.isdigit() else p.stem))
    if args.limit:
        files = files[: args.limit]
    cfg = EgoDexConfig(min_hand_conf=args.min_hand_conf)
    t0 = time.time()
    with process_pool(args.workers) as pool:
        results = list(pool.map(_convert_one, [(f, out, cfg, args.split) for f in files], chunksize=8))
    report = {
        "source": str(root), "out": str(out), "config": asdict(cfg), "seconds": round(time.time() - t0, 1),
        "episodes": len(files), "written": sum(r[0] == "ok" for r in results),
        "skipped_no_valid_frames": [r[1] for r in results if r[0] == "empty"],
        "errors": [f"{r[1]}: {r[2]}" for r in results if r[0] == "error"],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "conversion_report.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {report['written']} of {len(files)} episodes into {out}; "
          f"{len(report['skipped_no_valid_frames'])} without any valid frame skipped; {len(report['errors'])} errors")
    for e in report["errors"][:20]:
        print("  error:", e)
    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
