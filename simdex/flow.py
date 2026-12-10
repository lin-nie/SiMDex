"""Stage III (Re-ranking, verification only): clip-level optical-flow descriptors (App. A.4, D13).

Per frame pair, dense Farnebäck flow on a small grayscale copy of the video, minus the frame's
median flow (a cheap correction for head motion, D13), is reduced to per-frame statistics:

* where:      mean flow magnitude in each cell of a G x G grid (G = 4),
* direction:  a magnitude-weighted histogram of flow directions (8 bins of 45 degrees),
* magnitude:  the mean flow magnitude of the frame.

Magnitudes are in image widths per frame, so videos of different resolution compare. A clip
(frame t and the next 30) sums the 30 rows of `where` and `direction`, keeps the magnitude
profile resampled to 10 values, and two clips are compared by a fixed weighted sum of the three
cosine similarities (weights 0.4, 0.4, 0.2: a little more on position and direction).

The human side is cached once per pool (`python -m simdex.flow cache --pool POOL`), one row per
pool frame; a sample that the pool mirrored (D5) uses its rows flipped left-right. The robot side
is computed from the anchor's video when it is there; otherwise Stage III is skipped.

Stage III does not change what Stage I and II retrieved: it adds a score and a rank within each
anchor's shortlist.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from . import descriptor as D
from .workers import process_pool


@dataclass
class FlowConfig:
    width: int = 160                 # flow is computed on frames resized to this width
    grid: int = 4                    # G x G cells for "where"
    bins: int = 8                    # direction bins (45 degrees each, centred on 0, 45, ...)
    compensate: str = "median"       # "median": subtract each frame's median flow; "none"
    profile_len: int = 10            # magnitude profile resampled to this many values
    weights: tuple = (0.4, 0.4, 0.2)  # where, direction, magnitude profile


def stat_size(cfg: FlowConfig) -> int:
    return cfg.grid * cfg.grid + cfg.bins + 1 + 2


def _small_gray(img: np.ndarray, width: int) -> np.ndarray:
    h = int(round(img.shape[0] * width / img.shape[1]))
    return cv2.cvtColor(cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def pair_stats(g0: np.ndarray, g1: np.ndarray, cfg: FlowConfig) -> np.ndarray:
    """Statistics of the flow from gray frame g0 to g1: [where (G*G), direction (bins), magnitude, median (2)]."""
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 9, 3, 5, 1.1, 0)
    return flow_stats(flow, cfg)


def flow_stats(flow: np.ndarray, cfg: FlowConfig) -> np.ndarray:
    h, w = flow.shape[:2]
    f = flow.reshape(-1, 2).astype(np.float64) / w
    med = np.median(f, axis=0)
    if cfg.compensate == "median":
        f = f - med
    elif cfg.compensate != "none":
        raise ValueError(f"unknown compensate {cfg.compensate!r}")
    mag = np.linalg.norm(f, axis=1)
    G = cfg.grid
    rows = np.minimum((np.arange(h) * G) // h, G - 1)
    cols = np.minimum((np.arange(w) * G) // w, G - 1)
    cell = (rows[:, None] * G + cols[None, :]).ravel()
    where = np.bincount(cell, weights=mag, minlength=G * G) / np.maximum(np.bincount(cell, minlength=G * G), 1)
    ang = np.arctan2(f[:, 1], f[:, 0])                       # image axes: x right, y down
    b = np.round(ang / (2 * np.pi / cfg.bins)).astype(np.int64) % cfg.bins
    direction = np.bincount(b, weights=mag, minlength=cfg.bins) / mag.size
    return np.concatenate([where, direction, [mag.mean()], med]).astype(np.float32)


def flip_stats(S: np.ndarray, cfg: FlowConfig) -> np.ndarray:
    """The statistics of the left-right mirrored video: grid columns reversed, directions θ -> π - θ."""
    G, B = cfg.grid, cfg.bins
    out = S.copy()
    out[..., :G * G] = S[..., :G * G].reshape(S.shape[:-1] + (G, G))[..., ::-1].reshape(S.shape[:-1] + (G * G,))
    k = np.arange(B)
    out[..., G * G + ((B // 2 - k) % B)] = S[..., G * G + k]
    out[..., -2] = -S[..., -2]
    return out


def video_stats(video: str | Path, cfg: FlowConfig, start: int = 0, stop: int | None = None) -> np.ndarray:
    """Per-frame statistics for frames start..stop-1 of a video: row k is the flow from frame k to k+1
    (NaN for the last frame and for frames the video does not have)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stop = n if stop is None else stop
    out = np.full((max(0, stop - start), stat_size(cfg)), np.nan, np.float32)
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    prev = None
    for k in range(start, stop + 1):
        ok, img = cap.read()
        if not ok:
            break
        g = _small_gray(img, cfg.width)
        if prev is not None:
            out[k - 1 - start] = pair_stats(prev, g, cfg)
        prev = g
    cap.release()
    return out


def frames_stats(frames: list[np.ndarray], cfg: FlowConfig) -> np.ndarray:
    """Like `video_stats` for frames already in memory (BGR): row k is the flow k -> k+1, the last row NaN."""
    out = np.full((len(frames), stat_size(cfg)), np.nan, np.float32)
    prev = None
    for k, img in enumerate(frames):
        g = _small_gray(img, cfg.width)
        if prev is not None:
            out[k - 1] = pair_stats(prev, g, cfg)
        prev = g
    return out


def clip_descriptor(S: np.ndarray, cfg: FlowConfig) -> dict | None:
    """S: (30, stat_size) rows of one clip -> unit vectors where, direction, profile; None if any row is missing."""
    if S.shape[0] == 0 or not np.isfinite(S).all():
        return None
    G2, B = cfg.grid * cfg.grid, cfg.bins
    prof = S[:, G2 + B]
    edges = np.linspace(0, S.shape[0], cfg.profile_len + 1).round().astype(int)
    prof = np.array([prof[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])

    def unit(v):
        n = np.linalg.norm(v)
        return v / n if n > D.EPS else np.zeros_like(v)
    return {"where": unit(S[:, :G2].sum(0)), "direction": unit(S[:, G2:G2 + B].sum(0)), "profile": unit(prof)}


def similarity(a: dict, b: dict, cfg: FlowConfig) -> float:
    if a is None or b is None:
        return float("nan")
    return float(sum(w * float(a[k] @ b[k]) for w, k in zip(cfg.weights, ("where", "direction", "profile"))))


# ---------------------------------------------------------------- pool cache

def _episode_job(args):
    e, cfg = args
    cv2.setNumThreads(1)          # one thread per worker process: the server is shared
    try:
        S = video_stats(e["video"], cfg, 0, e["n_frames"] if e.get("source_frame") is None else None)
        if e.get("source_frame") is not None:
            src = np.asarray(e["source_frame"])
            S = S[np.clip(src, 0, len(S) - 1)]
            S[src >= len(S)] = np.nan
        return e["episode_id"], S, None
    except Exception as exc:  # noqa: BLE001
        return e["episode_id"], None, repr(exc)


def build_cache(pool_dir: Path, cfg: FlowConfig = FlowConfig(), workers: int = 16, limit: int | None = None) -> dict:
    """One statistics row per pool frame, in the pool's frame order: POOL/flow_stats.npy (+ flow_meta.json)."""
    pool_dir = Path(pool_dir)
    episodes = json.loads((pool_dir / "episodes.json").read_text())
    n_frames = int(np.load(pool_dir / "frames_valid.npy", mmap_mode="r").shape[0])
    out = np.lib.format.open_memmap(pool_dir / "flow_stats.npy.part", mode="w+", dtype=np.float32,
                                    shape=(n_frames, stat_size(cfg)))
    out[:] = np.nan
    todo = [e for e in episodes if e.get("video") and e["n_frames"] > 0][:limit]
    t0 = time.time()
    errors, done = [], 0
    by_id = {e["episode_id"]: e for e in todo}
    with process_pool(workers) as ex:
        for eid, S, err in ex.map(_episode_job, [(e, cfg) for e in todo], chunksize=1):
            e = by_id[eid]
            if err:
                errors.append(f"{eid}: {err}")
                continue
            m = min(len(S), e["n_frames"])
            out[e["frame_start"]:e["frame_start"] + m] = S[:m]
            done += 1
    out.flush()
    del out
    (pool_dir / "flow_stats.npy.part").rename(pool_dir / "flow_stats.npy")
    meta = {"config": asdict(cfg), "episodes": done, "errors": errors, "seconds": round(time.time() - t0, 1),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (pool_dir / "flow_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


class FlowScorer:
    """Stage III scores for (anchor, human samples) pairs, from the pool's flow cache."""

    def __init__(self, pool, cfg: FlowConfig | None = None, whole_video: bool = False):
        meta = json.loads((Path(pool.path) / "flow_meta.json").read_text())
        self.cfg = cfg or FlowConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta["config"].items()})
        self.stats = np.load(Path(pool.path) / "flow_stats.npy", mmap_mode="r")
        self.pool = pool
        self.whole_video = whole_video     # True when many anchors of one video follow each other (mining)
        self._anchor_cache: dict = {}

    def anchor_descriptor(self, meta: dict) -> dict | None:
        """Descriptor of the anchor's clip. With whole_video, the statistics of the anchor's whole
        video are computed once and kept (for the last two videos); otherwise only its 31 frames."""
        if meta.get("flow_stats") is not None:            # already computed, e.g. from an uploaded video
            S = np.asarray(meta["flow_stats"])
            return clip_descriptor(flip_stats(S, self.cfg) if meta.get("mirrored") else S, self.cfg)
        video = meta.get("video")
        if not video or not Path(video).exists():
            return None
        t = meta["t"] if meta.get("source_frame") is None else meta["source_frame"]
        if not self.whole_video:
            S = video_stats(video, self.cfg, t, t + D.H)
        else:
            if video not in self._anchor_cache:
                if len(self._anchor_cache) >= 2:
                    self._anchor_cache.pop(next(iter(self._anchor_cache)))
                self._anchor_cache[video] = video_stats(video, self.cfg)
            S = self._anchor_cache[video][t:t + D.H]
        if meta.get("mirrored"):          # a pool sample used as a query (human-to-human check)
            S = flip_stats(S, self.cfg)
        return clip_descriptor(S, self.cfg)

    def sample_descriptor(self, i: int) -> dict | None:
        g = int(self.pool.sample_frame[i])
        S = np.asarray(self.stats[g:g + D.H], dtype=np.float32)
        if self.pool.episodes[int(self.pool.sample_episode[i])]["mirrored"]:
            S = flip_stats(S, self.cfg)
        return clip_descriptor(S, self.cfg)

    def scores(self, anchor_meta: dict, samples) -> np.ndarray:
        a = self.anchor_descriptor(anchor_meta)
        if a is None:
            return np.full(len(samples), np.nan)
        return np.array([similarity(a, self.sample_descriptor(int(i)), self.cfg) for i in samples])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache", help="flow statistics for every frame of a pool")
    c.add_argument("--pool", type=Path, required=True)
    c.add_argument("--workers", type=int, default=16)
    c.add_argument("--limit", type=int, default=None, help="first N episodes only (for a test)")
    args = ap.parse_args(argv)
    meta = build_cache(args.pool, FlowConfig(), args.workers, args.limit)
    print(json.dumps({k: meta[k] for k in ("episodes", "seconds")} | {"errors": len(meta["errors"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
