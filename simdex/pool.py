"""Build and load a pool of samples from files in SiMDex format v0.1.

The same steps run for every source, after the source converter (which did the
body frame and source-specific validity, App. B.1 steps (i) and part of (ii)):

  resample to 30 fps (D11) -> wrist-speed filter (rest of (ii), D3)
  -> temporal smoothing ((iii), D4)
  -> random left-right mirror per episode ((v), D5; human pools only)
  -> wrist-local retargeting ((iv))
  -> slicing at unit stride: a sample is frame t plus 30 future steps.

The paper retargets (iv) before it mirrors (v). The order does not matter: the fingertips of a mirrored
episode, taken in its mirrored wrist frames, are the wrist-local fingertips mirrored
(tests/test_descriptor.py).

A pool is a folder of arrays that can be memory-mapped:

  frames_wrist_pos (G, 2, 3), frames_wrist_rot (G, 2, 3, 3), frames_p (G, 2, 15), frames_valid (G, 2)
  sample_frame (M,) global frame of t, sample_episode (M,), sample_t (M,), sample_text (M, K)
  phat (M, 2, 15)                      Stage I pose descriptor
  w_tr, w_rot (M, 2, 10)               Stage II waveforms (trajectories are cut from the frames on demand)
  text_emb (U, 384), texts.json        sentence embeddings of the U distinct instructions
  episodes.json, meta.json             per-episode table; config, statistics, versions
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

from . import descriptor as D
from .geometry import mirror_world, project_to_so3
from .workers import process_pool

TARGET_FPS = 30.0


@dataclass
class PoolConfig:
    max_wrist_speed: float | None = 2.5   # D3, m/s; frames entering or leaving a faster step are invalid (None: off)
    smooth_window: int = 9           # D4, frames at 30 fps (odd); 0 disables smoothing
    smooth_order: int = 2            # D4, Savitzky-Golay polynomial order
    mirror: bool = True              # D5, random left-right mirror per episode (human pools)
    mirror_seed: int = 0             # D5
    mirror_language: bool = True     # D5, swap the words "left" and "right" in a mirrored episode's instructions
    require_both_hands: bool = True  # human pools: a sample needs both hands valid on all 31 frames
    horizon: int = D.H
    min_run: int = 0                 # drop valid runs shorter than this many frames (0 = keep)


# ---------------------------------------------------------------- loading

def load_simdex(path, name: str | None = None) -> dict:
    """A SiMDex file from a path, or from bytes or a file object (an upload; nothing is written)."""
    is_path = isinstance(path, (str, Path))
    src = io.BytesIO(path) if isinstance(path, (bytes, bytearray)) else path
    with np.load(src, allow_pickle=False) as z:
        ep = {k: z[k] for k in z.files}
    ep["meta"] = json.loads(str(ep.pop("meta_json")))
    video = ep["meta"].get("video")
    if is_path and video and not Path(video).is_absolute():     # a path relative to the file
        ep["meta"]["video"] = str((Path(path).parent / video).resolve())
    ep["path"] = str(path) if is_path else (name or "<upload>")
    return ep


def _source_times(ep: dict) -> np.ndarray:
    T = ep["wrist_pos"].shape[0]
    if "timestamps" in ep:
        return np.asarray(ep["timestamps"], dtype=np.float64)
    return np.arange(T) / float(ep["meta"]["fps"])


# ---------------------------------------------------------------- steps

def resample(ep: dict, fps: float = TARGET_FPS) -> dict:
    """Linear (positions) and slerp (rotations) resampling to a uniform `fps` grid (D11).

    A new frame is valid when the source frames it is interpolated from (one or two) are
    valid and, for two, less than 2.5 median source periods apart. Episodes already on a
    uniform `fps` grid (every step within 10% of 1/fps) are returned unchanged.
    """
    meta = ep["meta"]
    ts = _source_times(ep)
    dt = np.diff(ts)
    if dt.size == 0 or np.all(np.abs(dt - 1.0 / fps) < 0.1 / fps):
        return ep                                   # already a uniform grid at `fps`
    grid = np.arange(ts[0], ts[-1] + 1e-9, 1.0 / fps)
    j = np.clip(np.searchsorted(ts, grid, side="right") - 1, 0, len(ts) - 2)
    a = np.clip((grid - ts[j]) / np.maximum(ts[j + 1] - ts[j], 1e-9), 0.0, 1.0)
    period = np.median(np.diff(ts))
    out = dict(ep)
    for key in ("wrist_pos", "fingertips"):
        x = ep[key].astype(np.float64)
        x = np.where(np.isfinite(x), x, 0.0)        # invalid frames enter with weight 0 only
        shape = (-1,) + (1,) * (x.ndim - 1)
        out[key] = ((1 - a).reshape(shape) * x[j] + a.reshape(shape) * x[j + 1]).astype(np.float32)
    rot = np.zeros((len(grid), 2, 3, 3))
    valid = np.zeros((len(grid), 2), bool)
    for h in range(2):
        v = ep["valid"][:, h]
        uses_j, uses_j1 = a < 1.0 - 1e-6, a > 1e-6
        ok = (v[j] | ~uses_j) & (v[j + 1] | ~uses_j1) & (~(uses_j & uses_j1) | ((ts[j + 1] - ts[j]) < 2.5 * period))
        valid[:, h] = ok
        R = ep["wrist_rot"][:, h].astype(np.float64)
        R = np.where(np.isfinite(R).all(axis=(1, 2))[:, None, None], R, np.eye(3))
        slerp = Slerp(ts, Rotation.from_matrix(project_to_so3(R)))
        rot[:, h] = slerp(np.clip(grid, ts[0], ts[-1])).as_matrix()
    out["wrist_rot"] = rot.astype(np.float32)
    out["valid"] = valid
    out["source_frame"] = j + np.round(a).astype(int)       # nearest source frame, for video lookup
    out["meta"] = dict(meta, fps=fps, resampled_from=float(1.0 / period))
    out.pop("timestamps", None)
    return out


def speed_filter(wrist_pos: np.ndarray, valid: np.ndarray, max_speed: float | None,
                 fps: float = TARGET_FPS) -> np.ndarray:
    """Mark frames invalid when the wrist moves faster than max_speed into or out of them (D3); None: no
    filter."""
    valid = valid.copy()
    if max_speed is None:
        return valid
    step = np.linalg.norm(np.diff(wrist_pos.astype(np.float64), axis=0), axis=-1) * fps   # (T-1, 2)
    both = valid[1:] & valid[:-1]
    fast = both & (step > max_speed)
    valid[1:] &= ~fast
    valid[:-1] &= ~fast
    return valid


def valid_runs(v: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) runs of True."""
    if not v.any():
        return []
    d = np.diff(np.r_[0, v.astype(np.int8), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def smooth(ep: dict, window: int, order: int) -> dict:
    """Savitzky-Golay smoothing of positions and rotations within each valid run (D4).

    Rotations are smoothed entry-wise and projected back onto SO(3). Runs shorter
    than the window use the largest odd window that fits (no smoothing below order + 2).
    """
    if window <= 1:
        return ep
    out = dict(ep)
    wp, wr, ft = (ep[k].astype(np.float64).copy() for k in ("wrist_pos", "wrist_rot", "fingertips"))
    for h in range(2):
        for s, e in valid_runs(ep["valid"][:, h]):
            n = e - s
            w = min(window, n if n % 2 else n - 1)
            if w <= order + 1:
                continue
            wp[s:e, h] = savgol_filter(wp[s:e, h], w, order, axis=0)
            ft[s:e, h] = savgol_filter(ft[s:e, h], w, order, axis=0)
            wr[s:e, h] = project_to_so3(savgol_filter(wr[s:e, h], w, order, axis=0))
    out["wrist_pos"], out["wrist_rot"], out["fingertips"] = (x.astype(np.float32) for x in (wp, wr, ft))
    return out


_LEFT_RIGHT = re.compile(r"\b(left|right)\b", flags=re.IGNORECASE)


def swap_left_right(text: str) -> str:
    """Exchange the whole words 'left' and 'right', keeping their capitalization (D5)."""
    def sub(m):
        w = m.group(0)
        o = "right" if w.lower() == "left" else "left"
        return o.upper() if w.isupper() else (o.capitalize() if w[0].isupper() else o)
    return _LEFT_RIGHT.sub(sub, text)


def mirror_draw(episode_id: str, seed: int) -> bool:
    """Deterministic fair coin per episode (D5)."""
    h = hashlib.sha256(f"{seed}:{episode_id}".encode()).digest()
    return bool(np.random.default_rng(int.from_bytes(h[:8], "little")).random() < 0.5)


def frame_texts(ep: dict) -> tuple[list[str], np.ndarray]:
    """Instructions of an episode and, per frame, the indices (K = 2) of the ones that apply.

    A frame inside a segment gets the segment text; otherwise the episode task and its
    alternatives (D10, D14). Index -1 means none.
    """
    meta = ep["meta"]
    T = ep["wrist_pos"].shape[0]
    texts = [meta["task"]] + list(meta.get("task_alternatives", []))[:1]
    ids = np.full((T, 2), -1, np.int32)
    ids[:, 0] = 0
    if len(texts) > 1:
        ids[:, 1] = 1
    for seg in meta.get("segments", []) or []:
        k = len(texts)
        texts.append(seg["text"])
        ids[seg["start"]:seg["end"], 0] = k
        ids[seg["start"]:seg["end"], 1] = -1
    return texts, ids


def process_episode(path, cfg: PoolConfig, human: bool = True) -> dict | None:
    """All per-episode steps; returns per-frame arrays and the sample starts, or None if no sample.

    `path` is a file, or an episode already loaded with `load_simdex` (left unchanged)."""
    ep = dict(path) if isinstance(path, dict) else load_simdex(path)
    T0 = ep["wrist_pos"].shape[0]
    ep = resample(ep)
    valid0 = ep["valid"].copy()
    ep["valid"] = speed_filter(ep["wrist_pos"], ep["valid"], cfg.max_wrist_speed)
    removed_speed = int((valid0 & ~ep["valid"]).sum())
    if cfg.min_run > 0:
        for h in range(2):
            for s, e in valid_runs(ep["valid"][:, h]):
                if e - s < cfg.min_run:
                    ep["valid"][s:e, h] = False
    ep = smooth(ep, cfg.smooth_window, cfg.smooth_order)
    episode_id = ep["meta"]["episode_id"]
    mirrored = bool(human and cfg.mirror and mirror_draw(episode_id, cfg.mirror_seed))
    wp, wr, ft, valid = ep["wrist_pos"], ep["wrist_rot"], ep["fingertips"], ep["valid"]
    wp = np.where(valid[..., None], wp, 0.0)
    ft = np.where(valid[..., None, None], ft, 0.0)
    wr = np.where(valid[..., None, None], wr, np.eye(3, dtype=np.float32))
    if mirrored:
        wp, wr, ft, valid = mirror_world(wp, wr, ft, valid)
    p = D.fingertips_local(wp, wr, ft)
    hands = (0, 1) if (human and cfg.require_both_hands) else tuple(h for h in range(2) if valid[:, h].any())
    ts = D.sample_starts(valid, hands=hands, horizon=cfg.horizon) if hands else np.zeros(0, np.int64)
    texts, ids = frame_texts(ep)
    if mirrored and cfg.mirror_language:
        texts = [swap_left_right(t) for t in texts]
    return {
        "episode_id": episode_id, "path": ep["path"], "mirrored": mirrored,
        "video": ep["meta"].get("video"), "source": ep["meta"].get("source"), "task": ep["meta"]["task"],
        "wrist_pos": wp.astype(np.float32), "wrist_rot": wr.astype(np.float32), "p": p.astype(np.float32),
        "valid": valid, "ts": ts, "texts": texts, "text_ids": ids,
        "source_frame": ep.get("source_frame"),
        "stats": {"frames_in": T0, "frames": int(valid.shape[0]), "valid_frames": valid.sum(0).tolist(),
                  "removed_by_speed": removed_speed, "samples": int(ts.size)},
    }


def _process(args):
    path, cfg, human = args
    try:
        return process_episode(path, cfg, human)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{path}: {exc!r}"}


# ---------------------------------------------------------------- build

def build_pool(files: list[Path], out_dir: Path, cfg: PoolConfig = PoolConfig(), human: bool = True,
               workers: int = 8, device: str | None = None, name: str = "", encode=None) -> dict:
    """Process every file, slice, compute the stored features and embed the instructions.

    `encode(texts) -> (n, 384)` unit vectors; default: the sentence encoder of simdex.language.
    """
    from . import language

    encoder = {"model": language.MODEL, "revision": language.REVISION} if encode is None else {"model": "custom"}
    encode = encode or (lambda texts: language.encode(texts, device=device))

    t0 = time.time()
    jobs = [(f, cfg, human) for f in files]
    if workers > 0:
        with process_pool(workers) as ex:
            results = list(ex.map(_process, jobs, chunksize=8))
    else:
        results = [_process(j) for j in jobs]
    errors = [r["error"] for r in results if "error" in r]
    eps = [r for r in results if "error" not in r]
    t_proc = time.time() - t0

    text_index: dict[str, int] = {}
    G = sum(r["valid"].shape[0] for r in eps)
    out = {k: np.zeros(s, dt) for k, s, dt in (
        ("frames_wrist_pos", (G, 2, 3), np.float32), ("frames_wrist_rot", (G, 2, 3, 3), np.float32),
        ("frames_p", (G, 2, 15), np.float32), ("frames_valid", (G, 2), bool))}
    s_frame, s_ep, s_t, s_text = [], [], [], []
    episodes = []
    g0 = 0
    for e_idx, r in enumerate(eps):
        T = r["valid"].shape[0]
        sl = slice(g0, g0 + T)
        out["frames_wrist_pos"][sl] = r["wrist_pos"]
        out["frames_wrist_rot"][sl] = r["wrist_rot"]
        out["frames_p"][sl] = r["p"]
        out["frames_valid"][sl] = r["valid"]
        local = np.array([text_index.setdefault(t, len(text_index)) for t in r["texts"]], np.int32)
        ids = np.where(r["text_ids"] >= 0, local[np.maximum(r["text_ids"], 0)], -1)
        ts = r["ts"]
        s_frame.append(g0 + ts)
        s_ep.append(np.full(ts.size, e_idx, np.int32))
        s_t.append(ts.astype(np.int32))
        s_text.append(ids[ts])
        episodes.append({"episode_id": r["episode_id"], "path": r["path"], "video": r["video"], "source": r["source"],
                         "task": r["task"], "mirrored": r["mirrored"], "frame_start": g0, "n_frames": T,
                         "n_samples": int(ts.size), "stats": r["stats"],
                         "source_frame": None if r["source_frame"] is None else r["source_frame"].tolist()})
        g0 += T
    sample_frame = np.concatenate(s_frame) if s_frame else np.zeros(0, np.int64)
    out["sample_frame"] = sample_frame.astype(np.int64)
    out["sample_episode"] = np.concatenate(s_ep) if s_ep else np.zeros(0, np.int32)
    out["sample_t"] = np.concatenate(s_t) if s_t else np.zeros(0, np.int32)
    out["sample_text"] = np.concatenate(s_text) if s_text else np.zeros((0, 2), np.int32)

    t1 = time.time()
    out["phat"] = D.stage1_pose(out["frames_p"], sample_frame).astype(np.float32)
    w_tr, w_rot = [], []
    for c in range(0, sample_frame.size, 200_000):
        f = D.stage2_features(out["frames_wrist_pos"], out["frames_wrist_rot"], out["frames_p"], sample_frame[c:c + 200_000])
        w_tr.append(f["w_tr"])
        w_rot.append(f["w_rot"])
    out["w_tr"] = np.concatenate(w_tr) if w_tr else np.zeros((0, 2, D.N_WAVE), np.float32)
    out["w_rot"] = np.concatenate(w_rot) if w_rot else np.zeros((0, 2, D.N_WAVE), np.float32)
    t_feat = time.time() - t1

    t2 = time.time()
    texts = sorted(text_index, key=text_index.get)
    out["text_emb"] = np.asarray(encode(texts), np.float32).reshape(len(texts), -1)
    t_lang = time.time() - t2

    out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        np.save(out_dir / f"{k}.npy", v)
    (out_dir / "texts.json").write_text(json.dumps(texts, indent=0))
    (out_dir / "episodes.json").write_text(json.dumps(episodes))
    stats = pool_stats(eps, out, len(files), errors)
    stats["seconds"] = {"episodes": round(t_proc, 1), "features": round(t_feat, 1), "language": round(t_lang, 1)}
    meta = {"name": name, "config": asdict(cfg), "human": human, "n_files": len(files), "stats": stats,
            "encoder": encoder, "errors": errors[:100],
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def pool_stats(eps: list[dict], out: dict, n_files: int, errors: list) -> dict:
    n_samples = int(out["sample_frame"].size)
    per_source = {}
    for r in eps:
        s = per_source.setdefault(r["source"] or "?", {"episodes": 0, "episodes_with_samples": 0, "samples": 0})
        s["episodes"] += 1
        s["episodes_with_samples"] += int(r["ts"].size > 0)
        s["samples"] += int(r["ts"].size)
    frames = int(sum(r["stats"]["frames"] for r in eps))
    valid_both = int(sum(int((r["valid"][:, 0] & r["valid"][:, 1]).sum()) for r in eps))
    return {
        "files": n_files, "errors": len(errors), "episodes": len(eps),
        "episodes_with_samples": int(sum(r["ts"].size > 0 for r in eps)),
        "mirrored_episodes": int(sum(r["mirrored"] for r in eps)),
        "frames": frames, "hours": round(frames / TARGET_FPS / 3600, 3),
        "frames_both_hands_valid": valid_both,
        "frames_removed_by_speed": int(sum(r["stats"]["removed_by_speed"] for r in eps)),
        "samples": n_samples, "sample_hours": round(n_samples / TARGET_FPS / 3600, 3),
        "samples_per_episode_with_samples": round(n_samples / max(1, sum(r["ts"].size > 0 for r in eps)), 1),
        "distinct_texts": int(len(out.get("text_emb", [])) or 0),
        "per_source": per_source,
    }


# ---------------------------------------------------------------- load

def instruction_pairs(sample_text: np.ndarray, sample_episode: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The distinct rows of sample_text (instruction pairs, sorted), each sample's row among them and
    the samples per row: np.unique(sample_text, axis=0, return_inverse=True, return_counts=True). When
    the samples of each run of one episode share a row, as build_pool writes them, only one row per run
    is compared (np.unique over the 68 million samples of all of EgoDex takes a minute)."""
    n = sample_text.shape[0]
    start = np.flatnonzero(np.r_[True, sample_episode[1:] != sample_episode[:-1]]) if n else np.zeros(0, np.int64)
    length = np.diff(np.r_[start, n])
    first = sample_text[start]
    if n and np.array_equal(np.repeat(first, length, axis=0), sample_text):
        pairs, inv = np.unique(first, axis=0, return_inverse=True)
        idx = np.int32 if pairs.shape[0] < 2**31 else np.int64
        pair_of = np.repeat(inv.ravel().astype(idx), length)
        return pairs, pair_of, np.bincount(pair_of, minlength=pairs.shape[0])
    pairs, inv, counts = np.unique(sample_text, axis=0, return_inverse=True, return_counts=True)
    return pairs, inv.ravel(), counts


class Pool:
    """A built pool, memory-mapped. Provides what simdex.retrieval needs."""

    def __init__(self, path: str | Path, mmap: bool = True):
        self.path = Path(path)
        mode = "r" if mmap else None
        for k in ("frames_wrist_pos", "frames_wrist_rot", "frames_p", "frames_valid", "sample_frame",
                  "sample_episode", "sample_t", "sample_text", "phat", "w_tr", "w_rot", "text_emb"):
            # plain ndarray views of the mapped files: indexing them skips np.memmap's Python overhead
            setattr(self, k, np.load(self.path / f"{k}.npy", mmap_mode=mode).view(np.ndarray))
        self._lang_pairs, self._lang_pair_of, self._lang_pair_count = instruction_pairs(
            np.asarray(self.sample_text), np.asarray(self.sample_episode))
        self.texts = json.loads((self.path / "texts.json").read_text())
        self.episodes = json.loads((self.path / "episodes.json").read_text())
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.horizon = self.meta["config"]["horizon"]

    def __len__(self):
        return int(self.sample_frame.size)

    def sample_lang_sim(self, sim_text: np.ndarray) -> np.ndarray:
        """Per-sample language similarity: the best of the sample's instructions (D14)."""
        ids = np.asarray(self.sample_text)
        s = np.where(ids >= 0, sim_text[np.maximum(ids, 0)], -np.inf)
        return s.max(axis=1)

    def lang_pair_sims(self, sim_text: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per distinct instruction pair, the best similarity of its instructions (D14); with each
        sample's pair and the number of samples of each pair."""
        p = self._lang_pairs
        ps = np.where(p >= 0, sim_text[np.maximum(p, 0)], -np.inf).max(axis=1)
        return ps, self._lang_pair_of, self._lang_pair_count

    def lang_ranks(self, sim_text: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """sample_lang_sim and its competition rank (descending), computed once per distinct
        instruction pair instead of per sample."""
        from .retrieval import group_competition_rank

        ps, pair_of, counts = self.lang_pair_sims(sim_text)
        pr = group_competition_rank(ps, counts, descending=True)
        return ps[pair_of], pr[pair_of]

    def stage2_features(self, idx: np.ndarray) -> dict:
        """Stage II features of samples `idx`, cut from the frame arrays (only their own windows are read)."""
        idx = np.asarray(idx)
        g = np.asarray(self.sample_frame[idx])
        W = D.windows(g, self.horizon)                                  # (n, H+1) global frames
        wp = np.asarray(self.frames_wrist_pos[W.ravel()]).reshape(W.shape + (2, 3))
        R0 = np.asarray(self.frames_wrist_rot[g])                       # (n, 2, 3, 3)
        tr = np.matmul(np.swapaxes(wp[:, 1:] - wp[:, :1], 1, 2), R0)     # R0^T d per step: (n, 2, H, 3)
        F_ft = np.asarray(self.frames_p[W[:, 1:].ravel()]).reshape(W.shape[0], self.horizon, 2, 15)
        return {"F_wr": tr, "F_ft": np.moveaxis(F_ft, 2, 1), "w_tr": np.asarray(self.w_tr[idx]),
                "w_rot": np.asarray(self.w_rot[idx])}

    def windows(self, idx: np.ndarray) -> dict:
        """Frames t..t+H of samples `idx`, stacked: wrist_pos (n, H+1, 2, 3), wrist_rot, p, valid."""
        W = D.windows(np.asarray(self.sample_frame[np.asarray(idx)]), self.horizon)
        n, k = W.shape
        return {name: np.asarray(arr[W.ravel()]).reshape((n, k) + arr.shape[1:])
                for name, arr in (("wrist_pos", self.frames_wrist_pos), ("wrist_rot", self.frames_wrist_rot),
                                  ("p", self.frames_p), ("valid", self.frames_valid))}

    def shared_action(self, idx: np.ndarray) -> np.ndarray:
        """The 42-d shared action of samples `idx` for the next H steps, (n, H, 42) (Sec. 3.1)."""
        w = self.windows(idx)
        n, k = w["p"].shape[:2]
        flat = {key: w[key].reshape((n * k,) + w[key].shape[2:]) for key in ("wrist_pos", "wrist_rot", "p")}
        return D.shared_action(flat["wrist_pos"], flat["wrist_rot"], flat["p"], np.arange(n) * k, self.horizon)

    def anchor(self, i: int):
        """A pool sample used as a query, with the stored features as they are (human-to-human check)."""
        from .retrieval import Anchor

        f = self.stage2_features(np.array([i]))
        ids = np.asarray(self.sample_text[i])
        lang = np.asarray(self.text_emb[ids[ids >= 0][0]])
        return Anchor(phat=np.asarray(self.phat[i]), hands=np.array([True, True]), lang=lang,
                      F_wr=f["F_wr"][0], F_ft=f["F_ft"][0], w_tr=f["w_tr"][0], w_rot=f["w_rot"][0],
                      meta=self.sample_info(i))

    def sample_info(self, i: int) -> dict:
        e = self.episodes[int(self.sample_episode[i])]
        return {"episode_id": e["episode_id"], "t": int(self.sample_t[i]), "mirrored": e["mirrored"],
                "video": e["video"], "task": e["task"]}


def main(argv=None) -> int:
    """python -m simdex.pool --src DIR [--src DIR ...] --out DIR [--robot] [--workers 16]"""
    import argparse

    ap = argparse.ArgumentParser(description="Build a SiMDex pool from SiMDex-format files")
    ap.add_argument("--src", type=Path, action="append", required=True,
                    help="folder of *.simdex.npz (recursive); repeat for more folders, e.g. one per EgoDex part")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--robot", action="store_true", help="robot/anchor pool: no mirroring, hands as available")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="device for the sentence encoder, e.g. cuda (default: cpu)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-wrist-speed", type=float, default=PoolConfig.max_wrist_speed)
    ap.add_argument("--smooth-window", type=int, default=PoolConfig.smooth_window)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--mirror-seed", type=int, default=PoolConfig.mirror_seed)
    ap.add_argument("--paper", action="store_true",
                    help="mirror only the geometry, as the paper does (keep 'left'/'right' in mirrored instructions)")
    args = ap.parse_args(argv)
    files = sorted(f for s in args.src for f in s.rglob("*.simdex.npz"))
    if args.limit:
        files = files[: args.limit]
    cfg = PoolConfig(max_wrist_speed=args.max_wrist_speed, smooth_window=args.smooth_window,
                     mirror=not args.no_mirror, mirror_seed=args.mirror_seed, mirror_language=not args.paper)
    meta = build_pool(files, args.out, cfg, human=not args.robot, workers=args.workers, device=args.device,
                      name=args.out.name)
    print(json.dumps(meta["stats"], indent=1))
    if meta["errors"]:
        print("errors:", *meta["errors"][:10], sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
