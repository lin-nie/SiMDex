#!/usr/bin/env python3
"""Check episode files in SiMDex format v0.1 (hand trajectories).

Usage:
    python simdex_check.py PATH [PATH ...] [--json]

PATH is a ``.simdex.npz`` file or a folder, searched recursively for
``*.simdex.npz``. For every file the script prints PASS or FAIL, followed by
errors (the file cannot be used) and warnings (the file can be used, but
something looks wrong, often a unit, an axis or the hand order).

Exit code 0 when every file passes (warnings allowed), 1 otherwise.
Only numpy is needed. Files are opened without pickle, so they are safe to
check even when they come from someone else.

The format is described in format/simdex_format_v0.1.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

FORMAT = "simdex-format/0.1"
HANDS = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "little")
REQUIRED = ("wrist_pos", "wrist_rot", "fingertips", "valid", "meta_json")

ROT_TOL = 1e-2              # allowed error of R^T R = I and det R = 1
TIP_DIST_RANGE = (0.03, 0.30)  # median wrist-to-fingertip distance, meters
MAX_WRIST_SPEED = 3.0       # m/s, 99th percentile
FPS_RANGE = (10.0, 240.0)
WINDOW_S = 1.0              # one sample = current frame + 30 steps at 30 fps
MID_X_MAX_SHARE = 0.10      # share of frames with the middle fingertip behind the wrist (0 in our data)


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def _read_meta(data, T, errors, warnings, notes):
    try:
        meta = json.loads(str(data["meta_json"]))
    except (ValueError, TypeError) as exc:
        errors.append(f"meta_json is not valid JSON: {exc}")
        return None
    if not isinstance(meta, dict):
        errors.append("meta_json must be a JSON object")
        return None

    if meta.get("format") != FORMAT:
        errors.append(f'meta "format" must be "{FORMAT}", got {meta.get("format")!r}')
    for field in ("episode_id", "task"):
        value = meta.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f'meta "{field}" must be a non-empty string')
    task = meta.get("task")
    if isinstance(task, str) and task.strip() and " " not in task.strip():
        notes.append(f'meta "task" is {task.strip()!r}, an identifier rather than a sentence; a short sentence '
                     '("pour water into the cup") matches language much better')

    segments = meta.get("segments", [])
    if not isinstance(segments, list):
        errors.append('meta "segments" must be a list')
        return meta
    spans = []
    for i, seg in enumerate(segments):
        if not isinstance(seg, dict):
            errors.append(f"segment {i} must be an object with start, end, text")
            continue
        s, e, text = seg.get("start"), seg.get("end"), seg.get("text")
        if not (isinstance(s, int) and isinstance(e, int) and 0 <= s < e <= T):
            errors.append(f"segment {i}: need integers 0 <= start < end <= {T} (end exclusive), got {s}, {e}")
            continue
        if not isinstance(text, str) or not text.strip():
            errors.append(f"segment {i}: text must be a non-empty string")
        spans.append((s, e))
    spans.sort()
    if any(b[0] < a[1] for a, b in zip(spans, spans[1:])):
        warnings.append("segments overlap; each frame should have at most one sub-task instruction")
    return meta


def _effective_fps(data, meta, T, errors, warnings):
    if "timestamps" in data:
        ts = np.asarray(data["timestamps"], dtype=np.float64)
        if ts.shape != (T,):
            errors.append(f"timestamps has shape {ts.shape}, expected ({T},)")
            return None
        if not np.all(np.diff(ts) > 0):
            errors.append("timestamps must be strictly increasing (seconds)")
            return None
        fps = (T - 1) / (ts[-1] - ts[0])
        given = meta.get("fps") if meta else None
        if isinstance(given, (int, float)) and not isinstance(given, bool) and given > 0 \
                and abs(given - fps) > 0.05 * fps:
            warnings.append(f'meta "fps" is {given} but the timestamps give {fps:.1f} fps; the timestamps are used')
    else:
        fps = meta.get("fps") if meta else None
        if not isinstance(fps, (int, float)) or isinstance(fps, bool) or not fps > 0:
            errors.append('meta "fps" must be a positive number (or give a timestamps array)')
            return None
        fps = float(fps)
    if not FPS_RANGE[0] <= fps <= FPS_RANGE[1]:
        warnings.append(f"frame rate {fps:.1f} fps is unusual; expected {FPS_RANGE[0]:.0f}-{FPS_RANGE[1]:.0f}")
    return fps


def check_episode(path, name: str | None = None) -> dict:
    """Check one file: a path, or the file's bytes (then `name` labels the report)."""
    errors, warnings, notes = [], [], []
    is_path = isinstance(path, (str, Path))
    report = {"file": str(path) if is_path else (name or "<bytes>"), "status": "FAIL", "errors": errors,
              "warnings": warnings, "notes": notes}
    try:
        import io

        with np.load(path if is_path else io.BytesIO(path), allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    except Exception as exc:  # noqa: BLE001 - report any read problem
        errors.append(f"cannot read the file as .npz (without pickle): {exc}")
        return report

    missing = [k for k in REQUIRED if k not in data]
    if missing:
        errors.append("missing keys: " + ", ".join(missing))
        return report

    wp, wr, ft, va = (data[k] for k in ("wrist_pos", "wrist_rot", "fingertips", "valid"))
    T = wp.shape[0] if wp.ndim >= 1 else 0
    shapes = {"wrist_pos": (T, 2, 3), "wrist_rot": (T, 2, 3, 3),
              "fingertips": (T, 2, 5, 3), "valid": (T, 2)}
    for key, shape in shapes.items():
        if data[key].shape != shape:
            errors.append(f"{key} has shape {data[key].shape}, expected {shape} "
                          "(hand order [left, right]; fingers thumb, index, middle, ring, little)")
    if errors:
        return report
    if T < 2:
        errors.append("the episode needs at least 2 frames")
        return report
    for key in ("wrist_pos", "wrist_rot", "fingertips"):
        if not np.issubdtype(data[key].dtype, np.floating):
            errors.append(f"{key} must be a float array, got {data[key].dtype}")
    if va.dtype != np.bool_:
        if np.issubdtype(va.dtype, np.integer) and np.isin(va, (0, 1)).all():
            notes.append("valid uses 0/1 integers; bool is preferred")
            va = va.astype(bool)
        else:
            errors.append(f"valid must be a bool array, got {va.dtype}")
    if errors:
        return report

    meta = _read_meta(data, T, errors, warnings, notes)
    if meta:
        report["episode_id"] = meta.get("episode_id")
        video = meta.get("video")
        if video is not None:
            if not isinstance(video, str) or not video.strip():
                warnings.append('meta "video" must be a path (absolute, or relative to this file)')
            elif is_path and not (Path(video) if Path(video).is_absolute() else Path(path).parent / video).exists():
                notes.append(f"video {video} not found (only needed for Stage III and the side-by-side views)")
    fps = _effective_fps(data, meta, T, errors, warnings)

    wp = wp.astype(np.float64)
    wr = wr.astype(np.float64)
    ft = ft.astype(np.float64)

    if not va.any():
        errors.append("no valid frames for either hand")
        return report

    # Values must be finite where valid.
    for h, hand in enumerate(HANDS):
        m = va[:, h]
        if m.any():
            if not (np.isfinite(wp[m, h]).all() and np.isfinite(wr[m, h]).all()
                    and np.isfinite(ft[m, h]).all()):
                errors.append(f"{hand} hand: NaN or Inf in frames marked valid")

    # Rotations must be proper rotation matrices where valid.
    for h, hand in enumerate(HANDS):
        m = va[:, h]
        if not m.any():
            continue
        R = wr[m, h]
        if not np.isfinite(R).all():
            continue
        ortho = np.abs(np.einsum("nji,njk->nik", R, R) - np.eye(3)).max()
        det = np.linalg.det(R)
        if ortho > ROT_TOL:
            errors.append(f"{hand} hand: wrist_rot is not orthonormal (max |R^T R - I| = {ortho:.3g})")
        if (det < 0).any():
            errors.append(f"{hand} hand: wrist_rot has det < 0 (a reflection, not a rotation)")
        elif np.abs(det - 1).max() > ROT_TOL:
            errors.append(f"{hand} hand: det(wrist_rot) differs from 1 by up to {np.abs(det - 1).max():.3g}")

    if errors:
        return report

    # Plausibility checks: warnings only.
    for h, hand in enumerate(HANDS):
        m = va[:, h]
        frac = m.mean()
        if not m.any():
            notes.append(f"single-hand data: the {hand} hand has no valid frames")
            continue
        if frac < 0.5:
            warnings.append(f"{hand} hand: only {frac:.0%} of frames are valid")

        R, o, q = wr[m, h], wp[m, h], ft[m, h]
        local = np.einsum("nji,nfj->nfi", R, q - o[:, None, :])  # R^T (q - o)
        dist = np.linalg.norm(local, axis=-1)
        med = float(np.median(dist))
        if not TIP_DIST_RANGE[0] <= med <= TIP_DIST_RANGE[1]:
            warnings.append(f"{hand} hand: median wrist-to-fingertip distance is {med:.4g}; "
                            "expected about 0.05-0.25 if units are meters")
        behind = float(np.mean(local[:, 2, 0] <= 0))
        if behind > MID_X_MAX_SHARE:
            warnings.append(f"{hand} hand: the middle fingertip has x <= 0 in the wrist frame in {behind:.0%} of "
                            "valid frames; +x should point from the wrist toward the fingers")
        # Handedness: the index fingertip lies on the thumb side of the little fingertip
        # (right hand: smaller y; left hand: larger y). Unlike the thumb tip, which crosses
        # the midline in pinches and grasps, this holds for open and closed hands alike.
        sign = -1.0 if hand == "right" else 1.0
        share = float(np.mean(sign * (local[:, 1, 1] - local[:, 4, 1]) > 0))
        if share < 0.5:
            side = "smaller" if hand == "right" else "larger"
            warnings.append(f"{hand} hand: the index fingertip has {side} y than the little fingertip in only "
                            f"{share:.0%} of valid frames; check the hand order [left, right] and the y/z axes "
                            "(+z out of the palm)")

        if fps is not None:
            both = m[1:] & m[:-1]
            if both.any():
                speed = np.linalg.norm(np.diff(wp[:, h], axis=0), axis=-1)[both] * fps
                p99 = float(np.percentile(speed, 99))
                if p99 > MAX_WRIST_SPEED:
                    warnings.append(f"{hand} hand: wrist speed reaches {p99:.3g} m/s (99th percentile); "
                                    "check units, the fixed frame, or jumps between frames")

    if fps is not None:
        need = math.ceil(WINDOW_S * fps) + 1
        runs = [_longest_run(va[:, h]) for h in range(2)]
        if max(runs) < need:
            warnings.append(f"no run of {need} consecutive valid frames (about 1 s): "
                            "this episode will give no 30-step samples")

    report["status"] = "PASS" if not errors else "FAIL"
    report["frames"] = int(T)
    report["fps"] = fps
    return report


def _collect(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(sorted(p.rglob("*.simdex.npz")))
        else:
            files.append(p)
    return files


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check files in SiMDex format v0.1.")
    parser.add_argument("paths", nargs="+", help="files or folders")
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    parser.add_argument("--workers", type=int, default=1, help="check files in parallel processes")
    args = parser.parse_args(argv)

    files = _collect(args.paths)
    if not files:
        print("no *.simdex.npz files found", file=sys.stderr)
        return 1
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.workers) as ex:
            reports = list(ex.map(check_episode, files, chunksize=16))
    else:
        reports = [check_episode(f) for f in files]

    by_id = {}
    for r in reports:
        if r.get("episode_id"):
            by_id.setdefault(r["episode_id"], []).append(r)
    for eid, rs in by_id.items():
        if len(rs) > 1:
            for r in rs:
                r["errors"].append(f"episode_id {eid!r} is used by {len(rs)} files; ids must be unique")
                r["status"] = "FAIL"

    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for r in reports:
            print(f"{r['status']}  {r['file']}")
            for e in r["errors"]:
                print(f"  error:   {e}")
            for w in r["warnings"]:
                print(f"  warning: {w}")
            for n in r["notes"]:
                print(f"  note:    {n}")
        n_pass = sum(r["status"] == "PASS" for r in reports)
        print(f"\n{n_pass} of {len(reports)} files pass.")
    return 0 if all(r["status"] == "PASS" for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
