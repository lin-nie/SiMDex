"""Fetch the public datasets, or parts of them, from their official sources.

EgoDex (Apple, CC BY-NC-ND): selected episodes of one split, read out of the official zip on
Apple's CDN with HTTP range requests, so only those episodes are downloaded. SharpaDex v1.0
(Sharpa Robotics, CC BY-NC 4.0): the numeric part of one collection season and the head-camera
video of one episode, from Hugging Face. Both datasets keep their own licences; this code only
downloads from the official sources and redistributes nothing.

    python -m simdex.fetch egodex --out DIR [--tasks a,b,...] [--per-task 20] [--no-video]
    python -m simdex.fetch egodex --out DIR --split all --tasks all --per-task 0 --only hdf5   (all pose files)
    python -m simdex.fetch sharpadex --out DIR --season TASK/SEASON --episode 0
"""
from __future__ import annotations

import argparse
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .httpzip import HttpRangeFile

EGODEX_CDN = "https://ml-site.cdn-apple.com/datasets/egodex"
EGODEX_SPLITS = ("test", "part1", "part2", "part3", "part4", "part5", "extra")   # the official zips
SHARPADEX_REPO = "Sharpa-Robotics/SharpaDex-v1.0"
SHARPADEX_REVISION = "549f933019c4bbe0c7fe3788c8a1a1005b88d9ef"   # the revision this code was checked with

# A few EgoDex test tasks with everyday table-top motions (pick and place, cups, lids, caps);
# with 20 episodes per task 177 episodes and 0.77 GB (0.16 GB without the videos).
QUICKSTART_TASKS = ("stack_unstack_cups", "pick_place_food", "add_remove_lid", "pour", "open_close_insert_remove_box",
                    "pick_up_and_put_down_case_or_bag", "stack_unstack_bowls", "vertical_pick_place",
                    "screw_unscrew_bottle_cap", "insert_remove_cups_from_rack")
# A SharpaDex season and episode for the quickstart query (the season's numeric part is about 75 MB).
QUICKSTART_ROBOT = ("unscrew_bottle_cap/season_POC22048_2026_06_29_13_44_42_train", 0)


def egodex_members(split: str = "test") -> tuple[list[zipfile.ZipInfo], str]:
    """The official listing of one EgoDex split: ZipInfo of every .hdf5 and .mp4."""
    url = f"{EGODEX_CDN}/{split}.zip"
    with zipfile.ZipFile(HttpRangeFile(url)) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir() and "__MACOSX" not in i.filename
                 and not Path(i.filename).name.startswith("._") and Path(i.filename).suffix in (".hdf5", ".mp4")]
    return infos, url


def _episode_key(name: str) -> tuple[str, int]:
    p = Path(name)
    return p.parent.name, int(p.stem) if p.stem.isdigit() else -1


_LOCAL_HEADER = struct.Struct("<4s5H3I2H")       # signature ... name length, extra length (30 bytes)
_SLACK = 1024                                     # bytes asked beyond the name, for the local extra field


def fetch_member(session, url: str, info: zipfile.ZipInfo, dest: Path, retries: int = 4) -> int:
    """Download one member of a remote zip with a single range request (local header + data), unpack it
    on the fly, check its size and CRC-32 against the zip's directory, and move it into place.
    Returns the number of bytes downloaded."""
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"{info.filename}: compression method {info.compress_type} not supported")
    name_len = len(info.filename.encode("utf-8"))
    start = info.header_offset
    end = start + _LOCAL_HEADER.size + name_len + _SLACK + info.compress_size       # exclusive; may run past the data
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        try:
            got = _fetch_member_once(session, url, info, start, end, part)
            part.replace(dest)
            return got
        except (OSError, ValueError, zlib.error, requests.RequestException) as err:
            part.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise IOError(f"{info.filename}: {type(err).__name__}: {err}") from err
            time.sleep(2 ** attempt * 3)
    return 0


def _fetch_member_once(session, url, info, start, end, part: Path) -> int:
    r = session.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, stream=True, timeout=(30, 120))
    try:
        r.raise_for_status()
        if r.status_code != 206:
            raise ValueError(f"server ignored the range request ({r.status_code})")
        chunks = r.iter_content(1 << 20)
        buf = b""
        while len(buf) < _LOCAL_HEADER.size:
            buf += next(chunks)
        sig, *_, n_name, n_extra = _LOCAL_HEADER.unpack_from(buf)
        if sig != b"PK\x03\x04":
            raise ValueError("no local file header at the listed offset")
        skip = _LOCAL_HEADER.size + n_name + n_extra
        left = info.compress_size                       # compressed bytes still to read
        inflate = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
        crc, size, received = 0, 0, len(buf)
        with open(part, "wb") as out:
            def write(data: bytes):
                nonlocal crc, size
                if data:
                    crc = zlib.crc32(data, crc)
                    size += len(data)
                    out.write(data)

            def feed(packed: bytes):
                write(inflate.decompress(packed) if inflate else packed)

            pending = buf[skip:] if len(buf) > skip else b""
            to_skip = max(0, skip - len(buf))
            for chunk in chunks:
                received += len(chunk)
                if to_skip:
                    cut = min(to_skip, len(chunk))
                    chunk, to_skip = chunk[cut:], to_skip - cut
                pending += chunk
                if len(pending) >= left:
                    break
                if pending:
                    feed(pending)
                    left -= len(pending)
                    pending = b""
            if len(pending) < left:                     # the local extra field was longer than the slack
                tail = session.get(url, headers={"Range": f"bytes={end}-{end + left - len(pending) - 1}"}, timeout=(30, 300))
                tail.raise_for_status()
                received += len(tail.content)
                pending += tail.content
            feed(pending[:left])
            if inflate:
                write(inflate.flush())
        for _ in chunks:                                # read the few slack bytes, so that the connection
            pass                                        # goes back to the pool instead of being closed
        if size != info.file_size or (crc & 0xFFFFFFFF) != info.CRC:
            raise ValueError(f"size or CRC-32 does not match the zip directory ({size} vs {info.file_size})")
        return received
    finally:
        r.close()


def _safe_dest(root: Path, split: str, name: str) -> Path:
    """out/<split>/<task>/<file>; the zip's own top folder (the split name) is not repeated."""
    p = Path(name)
    parts = p.parts[1:] if p.parts and p.parts[0] == split else p.parts
    if not parts or any(x in ("..", "") for x in parts) or p.is_absolute():
        raise ValueError(f"unexpected name in the zip: {name!r}")
    return root / split / Path(*parts)


def fetch_egodex(out: Path, split: str = "test", tasks=QUICKSTART_TASKS, per_task: int = 20, video: bool = True,
                 threads: int = 6, log=print, only: str | None = None, report_every: float = 60.0) -> dict:
    """Download EgoDex episodes into out/<split>/<task>/: the first `per_task` episodes (by number) of each
    task in `tasks`; tasks=None (or "all") takes every task, per_task=0 every episode. `only` = "hdf5" or
    "mp4" limits the kind of file (video=False is the same as only="hdf5"). Each file comes with one range
    request on the official zip, is checked against the zip's CRC-32, and is skipped when it is already
    there with the right size, so an interrupted run resumes where it stopped."""
    import threading

    t0 = time.time()
    out = Path(out)
    if only is None and not video:
        only = "hdf5"
    infos, url = egodex_members(split)
    by_task: dict[str, dict[int, list[zipfile.ZipInfo]]] = {}
    for i in infos:
        task, n = _episode_key(i.filename)
        by_task.setdefault(task, {}).setdefault(n, []).append(i)
    if tasks is None or tasks == "all" or list(tasks) == ["all"]:
        tasks = sorted(by_task)
    missing = [t for t in tasks if t not in by_task]
    if missing:
        raise KeyError(f"not in EgoDex {split}: {missing}")
    want = []
    for t in tasks:
        numbers = sorted(by_task[t])
        for n in (numbers[:per_task] if per_task else numbers):
            want += [i for i in by_task[t][n] if only is None or i.filename.endswith("." + only)]
    todo = []
    for i in want:
        dest = _safe_dest(out, split, i.filename)
        if not (dest.exists() and dest.stat().st_size == i.file_size):
            todo.append((i, dest))
    todo.sort(key=lambda x: x[0].header_offset)
    total = sum(i.file_size for i, _ in todo)
    log(f"EgoDex {split}: {len(want)} files of {len(tasks)} tasks; {len(todo)} to download "
        f"({total / 1e9:.2f} GB unpacked, {sum(i.compress_size for i, _ in todo) / 1e9:.2f} GB packed)")

    local = threading.local()
    lock = threading.Lock()
    state = {"files": 0, "bytes": 0, "net": 0, "failed": [], "last": time.time()}

    def job(item):
        info, dest = item
        if not hasattr(local, "session"):
            local.session = requests.Session()
        try:
            got = fetch_member(local.session, url, info, dest)
        except IOError as err:
            with lock:
                state["failed"].append(str(err))
            return
        with lock:
            state["files"] += 1
            state["bytes"] += info.file_size
            state["net"] += got
            now = time.time()
            if now - state["last"] >= report_every:
                state["last"] = now
                dt = now - t0
                log(f"  {split}: {state['files']}/{len(todo)} files, {state['bytes'] / 1e9:.1f} GB unpacked, "
                    f"{state['net'] / 1e9:.1f} GB downloaded ({state['net'] / dt / 1e6:.0f} MB/s), "
                    f"{len(state['failed'])} failed, {dt / 60:.0f} min")

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(job, todo))
    dt = time.time() - t0
    log(f"EgoDex {split}: downloaded {state['files']} files ({state['bytes'] / 1e9:.2f} GB) in {dt:.0f} s; "
        f"{len(state['failed'])} failed")
    for line in state["failed"][:20]:
        log(f"  failed: {line}")
    return {"split": split, "files": len(want), "downloaded": state["files"], "bytes": state["bytes"],
            "bytes_downloaded": state["net"], "failed": state["failed"], "seconds": round(dt, 1)}


def split_episode_id(episode_id: str) -> tuple[str, str, str]:
    """A pool's EgoDex episode ID -> (split, task, number): <task>/<n> is the test split,
    <part>/<task>/<n> another part (simdex.sources.egodex.episode_id)."""
    parts = str(episode_id).strip("/").split("/")
    if len(parts) == 2:
        return "test", parts[0], parts[1]
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    raise ValueError(f"not an EgoDex episode ID: {episode_id!r}")


def fetch_egodex_episodes(out: Path, episode_ids, only: str | None = "mp4", threads: int = 8, log=print) -> dict:
    """Download given EgoDex episodes into out/<split>/<task>/<n>.<ext>, e.g. the videos of search
    results when the pool was built from the pose files alone. episode_ids as in the pool
    (split_episode_id); only: "mp4", "hdf5" or None for both. Files already there with the right
    size are skipped; each file is checked against the zip's CRC-32."""
    out = Path(out)
    want: dict[str, set[tuple[str, int]]] = {}
    for eid in episode_ids:
        split, task, n = split_episode_id(eid)
        want.setdefault(split, set()).add((task, int(n)))
    done, failed = [], []
    for split, keys in sorted(want.items()):
        infos, url = egodex_members(split)
        todo = []
        for i in infos:
            if _episode_key(i.filename) in keys and (only is None or i.filename.endswith("." + only)):
                dest = _safe_dest(out, split, i.filename)
                if not (dest.exists() and dest.stat().st_size == i.file_size):
                    todo.append((i, dest))
                else:
                    done.append(str(dest))
        found = {_episode_key(i.filename) for i in infos}
        failed += [f"{split}: {t}/{n} not in the zip" for t, n in sorted(keys - found)]

        def job(item, url=url):
            info, dest = item
            try:
                fetch_member(requests.Session(), url, info, dest)
                return str(dest), None
            except IOError as err:
                return str(dest), str(err)

        with ThreadPoolExecutor(threads) as ex:
            for dest, err in ex.map(job, todo):
                (failed.append(err) if err else done.append(dest))
        log(f"EgoDex {split}: {len(todo)} files downloaded or tried, {len(keys)} episodes asked")
    return {"files": sorted(done), "failed": failed}


def fetch_sharpadex(out: Path, season: str, episodes=(0,), camera: str = "observation.images.head_left",
                    revision: str = SHARPADEX_REVISION, log=print) -> Path:
    """Numeric part (LeRobot v3.0 export) of one season and the head video of some episodes (v2.1).
    Only the season's own folder is listed, not the whole dataset."""
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    api = HfApi()
    files = [f.path for f in api.list_repo_tree(SHARPADEX_REPO, path_in_repo=f"{season}/lerobot_v3.0", recursive=True,
                                                repo_type="dataset", revision=revision)
             if getattr(f, "size", None) is not None                      # files only
             and ("/lerobot_v3.0/meta/" in f.path or "/lerobot_v3.0/data/" in f.path)]
    files += [f"{season}/lerobot_v2.1/videos/chunk-{int(e) // 1000:03d}/{camera}/episode_{int(e):06d}.mp4" for e in episodes]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda f: hf_hub_download(SHARPADEX_REPO, f, repo_type="dataset", revision=revision, local_dir=out),
                    files))
    log(f"SharpaDex {season}: {len(files)} files in {time.time() - t0:.0f} s")
    return Path(out) / season


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    e = sub.add_parser("egodex", help="episodes of EgoDex tasks, from the official zips")
    e.add_argument("--out", type=Path, required=True, help="EgoDex root to fill (out/<split>/<task>/...)")
    e.add_argument("--split", default="test",
                   help=f"one split or a comma-separated list; 'all' = {','.join(EGODEX_SPLITS)}")
    e.add_argument("--tasks", default=",".join(QUICKSTART_TASKS), help="comma-separated task names, or 'all'")
    e.add_argument("--per-task", type=int, default=20, help="episodes per task (0 = all)")
    e.add_argument("--no-video", action="store_true", help="pose files only (no Stage III, drawn human clips)")
    e.add_argument("--only", choices=("hdf5", "mp4"), help="one kind of file only (mp4: the videos of a pose-only copy)")
    e.add_argument("--threads", type=int, default=6, help="parallel downloads")
    s = sub.add_parser("sharpadex", help="one SharpaDex season (numeric) and episode videos")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--season", required=True, help="TASK/SEASON")
    s.add_argument("--episode", type=int, nargs="+", default=[0])
    args = ap.parse_args(argv)
    if args.what == "egodex":
        splits = EGODEX_SPLITS if args.split == "all" else [x for x in args.split.split(",") if x]
        tasks = None if args.tasks == "all" else [t for t in args.tasks.split(",") if t]
        failed = 0
        for split in splits:
            res = fetch_egodex(args.out, split, tasks, args.per_task, not args.no_video, threads=args.threads,
                               only=args.only)
            failed += len(res["failed"])
        return 1 if failed else 0
    else:
        fetch_sharpadex(args.out, args.season, args.episode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
