#!/usr/bin/env python3
"""Check a local copy of EgoDex against the official release, and time reading it.

The official release is a set of zip files on Apple's CDN (see apple/ml-egodex).
This script reads only their central directories, using HTTP range requests, so
it downloads a few MB per zip and no data. It then

1. lists, for every official zip, the number and total size of HDF5 and MP4 files;
2. compares a local extracted split (for example ``test/``) with the official
   listing of that split: missing files, extra files, size mismatches;
3. optionally compares a local zip (for example ``test.zip``) with the official one;
4. optionally reads every local HDF5 file once, end to end, and checks its CRC-32
   against the official listing; the wall time of that pass is the "read the pose
   files once" time.

Usage:
    python scripts/egodex_inventory.py --local-dir $EGODEX_DIR --split test \
        [--local-zip $EGODEX_DIR/test.zip] [--crc] [--workers 8] --out report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simdex.httpzip import HttpRangeFile  # noqa: E402

CDN = "https://ml-site.cdn-apple.com/datasets/egodex"
ZIPS = ("part1", "part2", "part3", "part4", "part5", "test", "extra")


def listing(zf: zipfile.ZipFile) -> dict:
    """name -> (size, crc) for the files of a zip, without the top folder."""
    out = {}
    for info in zf.infolist():
        if info.is_dir() or "__MACOSX" in info.filename or Path(info.filename).name.startswith("._"):
            continue
        out[info.filename] = (info.file_size, info.CRC, info.compress_type)
    return out


def summarize(entries: dict) -> dict:
    stats = Counter()
    tasks = set()
    for name, (size, _crc, _ct) in entries.items():
        ext = Path(name).suffix.lower().lstrip(".") or "other"
        stats[f"n_{ext}"] += 1
        stats[f"bytes_{ext}"] += size
        parts = Path(name).parts
        if len(parts) >= 2:
            tasks.add(parts[-2])
    stats["n_tasks"] = len(tasks)
    return dict(stats)


def crc32_file(path: Path) -> tuple[int, int]:
    crc, n = 0, 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 22)
            if not chunk:
                break
            crc = zlib.crc32(chunk, crc)
            n += len(chunk)
    return crc & 0xFFFFFFFF, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local-dir", type=Path, required=True, help="folder that holds the extracted split")
    ap.add_argument("--split", default="test", help="which split is extracted locally (folder name)")
    ap.add_argument("--local-zip", type=Path, help="local zip of that split, to compare with the official one")
    ap.add_argument("--crc", action="store_true", help="read every local HDF5 once and check its CRC-32")
    ap.add_argument("--workers", type=int, default=1, help="threads for the CRC pass")
    ap.add_argument("--zips", nargs="*", default=list(ZIPS), help="official zips to list")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    report = {"official": {}, "split": args.split}
    official_split = None
    for name in args.zips:
        url = f"{CDN}/{name}.zip"
        t0 = time.time()
        f = HttpRangeFile(url)
        with zipfile.ZipFile(f) as zf:
            entries = listing(zf)
        summ = summarize(entries)
        summ.update(zip_bytes=f.size, last_modified=f.last_modified, n_requests=f.n_requests,
                    bytes_downloaded=f.n_bytes, seconds=round(time.time() - t0, 1),
                    stored_hdf5=sum(1 for k, v in entries.items() if k.endswith(".hdf5") and v[2] == zipfile.ZIP_STORED))
        report["official"][name] = summ
        print(f"{name}.zip: {json.dumps(summ)}", flush=True)
        if name == args.split:
            official_split = entries

    # Local extracted folder vs the official listing of the split.
    root = args.local_dir / args.split
    local_files = {str(p.relative_to(args.local_dir)): p.stat().st_size
                   for p in root.rglob("*") if p.is_file()}
    if official_split is not None:
        off = {k: v for k, v in official_split.items()}
        # The zip may or may not have the split name as its top folder.
        if not any(k.startswith(args.split + "/") for k in off):
            off = {f"{args.split}/{k}": v for k, v in off.items()}
        missing = sorted(set(off) - set(local_files))
        extra = sorted(set(local_files) - set(off))
        size_mismatch = sorted(k for k in set(off) & set(local_files) if off[k][0] != local_files[k])
        report["local_vs_official"] = {
            "n_local": len(local_files), "n_official": len(off),
            "missing": missing, "extra": extra, "size_mismatch": size_mismatch,
        }
        print(f"local {args.split}/ vs official: {len(local_files)} local files, {len(off)} official, "
              f"{len(missing)} missing, {len(extra)} extra, {len(size_mismatch)} size mismatches", flush=True)

        if args.crc:
            h5 = sorted(k for k in local_files if k.endswith(".hdf5"))
            t0 = time.time()
            with ThreadPoolExecutor(args.workers) as pool:
                results = list(pool.map(lambda k: crc32_file(args.local_dir / k), h5))
            dt = time.time() - t0
            nbytes = sum(n for _, n in results)
            bad = [k for k, (crc, _) in zip(h5, results) if k in off and off[k][1] != crc]
            report["hdf5_read"] = {"files": len(h5), "bytes": nbytes, "seconds": round(dt, 1),
                                   "MB_per_s": round(nbytes / dt / 1e6, 1), "workers": args.workers,
                                   "crc_mismatch": bad}
            print(f"read {len(h5)} HDF5 files ({nbytes / 1e9:.2f} GB) in {dt:.1f} s "
                  f"= {nbytes / dt / 1e6:.1f} MB/s with {args.workers} threads; {len(bad)} CRC mismatches", flush=True)

    if args.local_zip:
        with zipfile.ZipFile(args.local_zip) as zf:
            loc = listing(zf)
        report["local_zip"] = summarize(loc)
        report["local_zip"]["zip_bytes"] = args.local_zip.stat().st_size
        if official_split is not None:
            diff = sorted(k for k in set(loc) | set(official_split)
                          if loc.get(k, (None, None))[:2] != official_split.get(k, (None, None))[:2])
            report["local_zip_vs_official"] = {
                "only_local": sorted(set(loc) - set(official_split)),
                "only_official": sorted(set(official_split) - set(loc)),
                "different": [k for k in diff if k in loc and k in official_split],
            }
            d = report["local_zip_vs_official"]
            print(f"local zip vs official zip: {len(d['only_local'])} only local, {len(d['only_official'])} only official, "
                  f"{len(d['different'])} differ in size or CRC", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
