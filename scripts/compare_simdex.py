"""Compare two conversions of the same episodes, for example from two converters.

    python scripts/compare_simdex.py A.simdex.npz B.simdex.npz [A2 B2 ...] [--out report.json]

Per pair: whether the valid masks agree, the largest position differences, the mean angle between
the two wrist frames per hand (a fixed offset means the two converters chose different fixed
rotations), and the largest difference of the wrist-local fingertips p_t.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simdex.pool import load_simdex  # noqa: E402


def compare(a_path: Path, b_path: Path) -> dict:
    a, b = load_simdex(a_path), load_simdex(b_path)
    out = {"a": str(a_path), "b": str(b_path), "frames": [int(a["valid"].shape[0]), int(b["valid"].shape[0])],
           "task": [a["meta"].get("task"), b["meta"].get("task")]}
    if a["valid"].shape != b["valid"].shape:
        out["error"] = "different numbers of frames"
        return out
    both = a["valid"] & b["valid"]
    out["valid_equal"] = bool((a["valid"] == b["valid"]).all())
    for k in ("wrist_pos", "fingertips"):
        d = np.abs(a[k].astype(np.float64) - b[k].astype(np.float64))
        out[f"{k}_max_diff_m"] = float(d[both].max()) if both.any() else None
    Ra, Rb = a["wrist_rot"].astype(np.float64), b["wrist_rot"].astype(np.float64)
    M = np.einsum("thji,thjk->thik", Rb, Ra)
    ang = np.degrees(np.arccos(np.clip((np.trace(M, axis1=2, axis2=3) - 1) / 2, -1, 1)))
    out["wrist_frame_angle_deg"] = [round(float(ang[both[:, h], h].mean()), 2) if both[:, h].any() else None
                                    for h in range(2)]
    out["wrist_frame_angle_spread_deg"] = round(float(ang[both].std()), 3) if both.any() else None
    pa = np.einsum("thji,thfj->thfi", Ra, a["fingertips"] - a["wrist_pos"][:, :, None])
    pb = np.einsum("thji,thfj->thfi", Rb, b["fingertips"] - b["wrist_pos"][:, :, None])
    out["p_max_diff_cm"] = round(100 * float(np.abs(pa - pb)[both].max()), 2) if both.any() else None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="pairs: A B [A2 B2 ...]")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if len(args.files) % 2:
        ap.error("give the files in pairs")
    rows = [compare(args.files[i], args.files[i + 1]) for i in range(0, len(args.files), 2)]
    text = json.dumps(rows, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
