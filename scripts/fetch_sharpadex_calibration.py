#!/usr/bin/env python3
"""Fetch the SharpaDex v1.0 camera calibration supplement.

1. The camera-parameter package (2 MB): calibration JSON of all four cameras for every
   season, checked against the published SHA-256 sums.
2. Optionally, for chosen seasons only, the camera-frame TCP poses (`camera_tcp/`) out of
   the 2.9 GB package, read through HTTP range requests so the rest is never downloaded.

    python scripts/fetch_sharpadex_calibration.py --out DIR [--camera-tcp TASK/SEASON ...]

Files keep the package layout under OUT: <task>/<season>/{lerobot_v3.0/meta/camera_calibration.json, camera_tcp/...}.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simdex import paths  # noqa: E402
from simdex.httpzip import HttpRangeFile  # noqa: E402

REPO = "Sharpa-Robotics/SharpaDex-v1.0"
REVISION = "549f933019c4bbe0c7fe3788c8a1a1005b88d9ef"
CALIB = "calibration/20261112"
SMALL = "camera-parameters-json.zip"
LARGE = "camera-calibration-and-tcp.zip"


def url(name: str, revision: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{CALIB}/{name}"


def sha256sums(revision: str) -> dict[str, str]:
    r = requests.get(url("SHA256SUMS", revision), timeout=60)
    r.raise_for_status()
    out = {}
    for line in r.text.splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out[name.strip().lstrip("*").split("/")[-1]] = digest
    return out


def safe_extract(zf: zipfile.ZipFile, members: list[zipfile.ZipInfo], out: Path) -> int:
    n = 0
    root = out.resolve()
    for m in members:
        target = (out / m.filename).resolve()
        if root not in target.parents:
            raise ValueError(f"unsafe path in zip: {m.filename}")
        if m.is_dir():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(m) as src, open(target, "wb") as dst:
            dst.write(src.read())
        n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help="default: SIMDEX_WORK/data/sharpadex_calib")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--camera-tcp", nargs="*", default=[], metavar="TASK/SEASON")
    args = ap.parse_args(argv)
    out = Path(args.out or paths.work("data", "sharpadex_calib"))
    out.mkdir(parents=True, exist_ok=True)

    sums = sha256sums(args.revision)
    r = requests.get(url(SMALL, args.revision), timeout=300)
    r.raise_for_status()
    digest = hashlib.sha256(r.content).hexdigest()
    if sums.get(SMALL) != digest:
        raise SystemExit(f"{SMALL}: SHA-256 {digest} does not match the published {sums.get(SMALL)}")
    (out / SMALL).write_bytes(r.content)
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        n = safe_extract(zf, zf.infolist(), out)
    print(f"{SMALL}: {len(r.content) / 1e6:.2f} MB, SHA-256 ok, {n} files extracted into {out}")

    if args.camera_tcp:
        f = HttpRangeFile(url(LARGE, args.revision))
        with zipfile.ZipFile(f) as zf:
            infos = zf.infolist()
            for season in args.camera_tcp:
                prefix = season.strip("/") + "/camera_tcp/"
                members = [m for m in infos if m.filename.startswith(prefix)]
                if not members:
                    print(f"{season}: no camera_tcp files in {LARGE}")
                    continue
                n = safe_extract(zf, members, out)
                print(f"{season}: {n} camera_tcp files")
        print(f"{LARGE}: {f.n_requests} range requests, {f.n_bytes / 1e6:.1f} MB of {f.size / 1e9:.2f} GB read")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
