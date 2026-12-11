"""SiMDex demo: pick a robot clip (or upload your own file) and see the most similar human clips.

    python -m simdex.app [--pool POOL] [--examples LIST.json] [--port 7860]

Opens on http://127.0.0.1:7860 (this machine only; no share link). Stage I and II run on CPU
in well under a second on the EgoDex test pool; Stage III (optical flow) is optional and needs
a video of the robot clip.

Uploads: a file in SiMDex format (`.simdex.npz`, see format/simdex_format_v0.1.md) and, if you
have one, the episode's video. The web server stores each upload in a temporary file; the app
reads it into memory and deletes that file at once, and decodes the video in memory. Result videos
(which show your clip) are temporary files, deleted after ten minutes. The page also shows the
prompt that helps you convert your data with your own AI assistant; the app calls no language model.
"""
from __future__ import annotations

import argparse
import atexit
import html
import io
import json
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import checker
from . import descriptor as D
from . import paths
from .anchors import AnchorConfig, episode_anchors, window_hands
from .pool import Pool, PoolConfig, load_simdex, process_episode
from .retrieval import RetrievalConfig
from .flow import stat_size
from .viz import FINGER_BGR, read_frames


HAND_BGR = ((200, 160, 40), (40, 90, 230))      # left, right
KEEP_OUTPUTS_S = 600
MAX_VIDEO_FRAMES = 5400                         # uploaded video frames kept (3 min at 30 fps)
MAX_VIDEO_SIDE = 480                            # and their size: enough for display and for Stage III
MAX_UPLOAD = "200mb"
COLUMNS = ["#", "human clip", "frame", "mirrored", "task", "fingertips", "wrist path", "speed", "turn speed",
           "how far", "language", "flow (Stage III)"]
COMPONENT_LABELS = {"ft": "fingertips", "wr": "wrist path", "tr": "speed", "rot": "turn speed", "amt": "how far",
                    "lang": "language"}
# The same parts of the motion in plain words, for the page's main table.
PLAIN_NAMES = {"ft": "finger motion", "wr": "wrist path", "tr": "speed", "rot": "wrist turning",
               "amt": "amount of motion", "lang": "task wording"}
PLAIN_COLUMNS = ["Rank", "Human clip", "What the person does", "Hand", "Time in the clip", "Most alike in"]
FPS = 30                                        # processed data (and EgoDex) run at 30 frames per second
CARD_SIZE = (480, 270)                          # result clips on the page
THUMB_SIZE = (320, 180)                         # example thumbnails


def plain_task(name: str) -> str:
    """'empty_dustpan_into_bin' -> 'Empty dustpan into bin'."""
    text = str(name).replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def plain_label(label: str) -> str:
    """An example label 'TASK / episode N' -> 'Task, episode N'; other labels unchanged."""
    if " / episode " in label:
        task, n = label.split(" / episode ", 1)
        return f"{plain_task(task)}, episode {n}"
    return label


def clock(frame: int, n: int = D.H + 1, fps: float = FPS) -> str:
    """'69.5-70.5 s': the time of frames frame..frame+n-1."""
    return f"{frame / fps:.1f}\u2013{(frame + n - 1) / fps:.1f} s"


def main_hands(row: dict, share: float = 0.7, floor: float = 0.005) -> str:
    """The robot hands that drive a match: 'L', 'R' or 'LR'. Of two used hands, one counts alone when its
    wrist path (plus `floor` m) is at least `share` of the two together; the other mostly rests."""
    used = row.get("anchor_hands") or "LR"
    if len(used) == 1:
        return used
    path = {h: float(row.get(f"anchor_path_{h}", 0.0)) + floor for h in used}
    total = sum(path.values())
    alone = [h for h in used if path[h] / total >= share]
    return alone[0] if alone else used


def hand_words(hands: str, mirrored: bool = False) -> str:
    """'left hand', 'right hand' or 'both hands'. A human clip matched as its mirror image did the motion
    with the other hand (the pool swapped its hands), so the side is swapped back here."""
    if len(hands) != 1:
        return "both hands"
    side = {"L": "R", "R": "L"}[hands] if mirrored else hands
    return {"L": "left hand", "R": "right hand"}[side]


def episode_words(episode_id: str) -> tuple[str, str]:
    """'sweep_dustpan/4' -> ('Sweep dustpan', '4'); 'part2/sweep_dustpan/4' (an EgoDex training part)
    -> ('Sweep dustpan', '4 (part2)')."""
    head, _, n = str(episode_id).rpartition("/")
    if not head:
        return str(episode_id), ""
    part, _, task = head.rpartition("/")
    return plain_task(task), (f"{n} ({part})" if part else n)


def prompt_text() -> str:
    """The part of prompts/convert_to_simdex.md that users paste into their assistant."""
    text = paths.bundled("prompts", "convert_to_simdex.md").read_text()
    return text.split("\n---\n", 1)[1].strip() if "\n---\n" in text else text


def view_axes(wr: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A viewing direction for drawing hands in any fixed frame: forward is the mean direction the
    fingers point (wrist +x), up the mean back of the hand (wrist -z)."""
    R = wr[valid] if valid.any() else np.eye(3)[None]
    fwd = R[:, :, 0].mean(0)
    fwd = fwd / np.linalg.norm(fwd) if np.linalg.norm(fwd) > 0.2 else np.array([1.0, 0.0, 0.0])
    up = -R[:, :, 2].mean(0)
    up = up - (up @ fwd) * fwd
    if np.linalg.norm(up) < 0.2:                            # e.g. palms facing each other
        up = np.eye(3)[np.argmin(np.abs(fwd))]
        up = up - (up @ fwd) * fwd
    return fwd, up / np.linalg.norm(up)


BODY_AXES = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))   # x forward, z up: EgoDex body frame (D2)


def skeleton_frames(wp: np.ndarray, ft: np.ndarray, valid: np.ndarray, t: int, size=(480, 270),
                    axes: tuple[np.ndarray, np.ndarray] | None = None, title: str = "drawn from the data",
                    tilt: float = 45.0) -> list[np.ndarray]:
    """Frames t..t+30 of both hands seen from behind and above (`tilt` degrees below the horizontal);
    `axes` = (forward, up) in the data's fixed frame (default: +x, +z). The camera is placed so the
    whole clip fits, below the tile's name and above this drawing's caption. The first frame also
    shows the next 30 steps of the fingertips."""
    W, H = size
    fwd, up = axes if axes is not None else BODY_AXES
    caption = f"{title} (left hand blue, right red)"
    idx = list(range(t, min(t + D.H + 1, wp.shape[0])))
    pts = [np.concatenate([wp[i][valid[i]], ft[i][valid[i]].reshape(-1, 3)]) for i in idx]
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    if pts.size == 0:
        return [_caption(np.full((H, W, 3), 24, np.uint8), caption) for _ in idx]
    a = np.radians(tilt)
    z = np.cos(a) * fwd - np.sin(a) * up                    # camera forward: ahead and down
    x = np.cross(z, up)
    x /= np.linalg.norm(x)                                  # camera right
    y = np.cross(z, x)                                      # camera down
    Rc = np.stack([x, y, z])
    q = (pts - pts.mean(0)) @ Rc.T
    mid = (q.min(0) + q.max(0)) / 2
    c = pts.mean(0) + Rc.T @ np.array([mid[0], mid[1], 0.0])  # middle of the clip as seen by the camera
    q = (pts - c) @ Rc.T
    top, bottom, side = 30, 26, 14                          # room for the tile's name and the caption
    cx, cy = W / 2, top + (H - top - bottom) / 2
    hx, hy = W / 2 - side, (H - top - bottom) / 2
    f = 0.9 * W
    d = 0.45                                                # closest camera distance (m)
    while d < 50:
        depth = q[:, 2] + d
        if depth.min() > 0.05 and (np.abs(f * q[:, 0] / depth) <= hx).all() and (np.abs(f * q[:, 1] / depth) <= hy).all():
            break
        d *= 1.1
    eye = c - d * z

    def proj(P):
        r = (P - eye) @ Rc.T
        return np.stack([f * r[..., 0] / r[..., 2] + cx, f * r[..., 1] / r[..., 2] + cy], -1)

    def pt(P):
        return tuple(int(round(v)) for v in proj(P))

    out = []
    for n, i in enumerate(idx):
        img = np.full((H, W, 3), 24, np.uint8)
        for h in range(2):
            if not valid[i, h]:
                continue
            if n == 0:
                for k in idx[1:]:
                    if valid[k, h]:
                        for fi in range(5):
                            cv2.circle(img, pt(ft[k, h, fi]), 1, FINGER_BGR[fi], -1)
            w = pt(wp[i, h])
            for fi in range(5):
                p = pt(ft[i, h, fi])
                cv2.line(img, w, p, HAND_BGR[h], 2, cv2.LINE_AA)
                cv2.circle(img, p, 4, FINGER_BGR[fi], -1)
            cv2.circle(img, w, 6, HAND_BGR[h], 2)
        out.append(_caption(img, caption))
    return out


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    cv2.putText(img, text, (8, img.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    return img


class MemoryVideo:
    """Video frames kept in memory as JPEG bytes; indexing decodes one frame (BGR)."""

    def __init__(self, jpegs: list[bytes], truncated: bool = False):
        self.jpegs, self.truncated = jpegs, truncated

    def __len__(self):
        return len(self.jpegs)

    def __getitem__(self, i: int) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.jpegs[i], np.uint8), cv2.IMREAD_COLOR)


def decode_video_bytes(data: bytes, max_frames: int = MAX_VIDEO_FRAMES, max_side: int = MAX_VIDEO_SIDE) -> MemoryVideo:
    """Decode a video from its bytes without writing it anywhere (PyAV reads from memory)."""
    import av

    jpegs, truncated = [], False
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for fr in container.decode(stream):
            if len(jpegs) >= max_frames:
                truncated = True
                break
            img = fr.to_ndarray(format="bgr24")
            s = max_side / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, (int(round(img.shape[1] * s)), int(round(img.shape[0] * s))),
                                 interpolation=cv2.INTER_AREA)
            jpegs.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    return MemoryVideo(jpegs, truncated)


@dataclass
class Query:
    """One robot episode to search with: an example file or an upload (kept in memory only)."""
    episode: dict                          # load_simdex result
    label: str
    frames: np.ndarray                     # anchor frames with at least one hand valid for 31 frames
    check: dict | None = None              # checker report (uploads)
    video: MemoryVideo | None = None       # uploaded video frames, if any
    processed: dict = field(default_factory=dict)


def motion_activity(r: dict, horizon: int = D.H) -> np.ndarray:
    """How much the hands move in the clip that starts at each frame (frames t..t+30), in metres summed
    over the hands that are valid for the whole clip: wrist path + 0.1 m per radian of wrist turn + twice
    the mean fingertip path in the wrist frame (finger motion counts double: it is the dexterous part).
    NaN where no hand is valid for the whole clip."""
    wp, wr, valid = r["wrist_pos"], r["wrist_rot"], r["valid"]
    T = wp.shape[0]
    out = np.full(T, np.nan)
    n = T - horizon                                          # clip starts 0..T-1-horizon
    if n <= 0:
        return out
    tips = r["p"].reshape(T, 2, 5, 3)
    rel = np.einsum("thji,thjk->thik", wr[:-1], wr[1:])     # R_t^T R_{t+1}
    turn = np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0))
    step = (np.linalg.norm(np.diff(wp, axis=0), axis=-1) + 0.1 * turn
            + 2.0 * np.linalg.norm(np.diff(tips, axis=0), axis=-1).mean(-1))
    step = np.where(valid[:-1] & valid[1:], step, 0.0)       # (T-1, 2)
    c = np.concatenate([np.zeros((1, 2)), np.cumsum(step, axis=0)])
    cv = np.concatenate([np.zeros((1, 2), int), np.cumsum(valid, axis=0)])
    moved = c[horizon:horizon + n] - c[:n]                   # steps t..t+horizon-1
    whole = (cv[horizon + 1:horizon + 1 + n] - cv[:n]) == horizon + 1
    act = np.where(whole, moved, 0.0).sum(-1)
    out[:n] = np.where(whole.any(-1), act, np.nan)
    return out


def smoothed_motion(q: Query, smooth: int = 15) -> np.ndarray:
    """motion_activity averaged over `smooth` frames; -inf where no hand is valid for the whole clip."""
    act = motion_activity(q.processed)
    k = np.ones(smooth) / smooth
    sm = np.convolve(np.nan_to_num(act, nan=0.0), k, mode="same") / np.maximum(
        np.convolve(np.isfinite(act).astype(float), k, mode="same"), 1e-9)
    return np.where(np.isfinite(act), sm, -np.inf)


def moving_frames(q: Query, n: int = 4, sep: int = 45, smooth: int = 15, edge: float = 0.10,
                  moving: float = 1.5) -> list[int]:
    """Up to n frames, in time order, where the hands clearly move: the clips with the most motion
    (smoothed_motion at least `moving` times the episode's median clip), outside the first and last
    `edge` of the episode, at least `sep` frames apart."""
    if q.frames.size == 0 or not q.processed:
        return []
    sm = smoothed_motion(q, smooth)
    fr = q.frames[np.isfinite(sm[q.frames])]
    if fr.size == 0:
        return []
    T = sm.size
    typical = float(np.median(sm[fr]))
    inner = fr[(fr >= int(edge * T)) & (fr + D.H < T - int(edge * T))]
    cand = inner[(sm[inner] >= moving * typical) & (sm[inner] > 0)]
    chosen: list[int] = []
    for c in cand[np.argsort(-sm[cand], kind="stable")]:
        if len(chosen) >= n:
            break
        if all(abs(int(c) - x) >= sep for x in chosen):
            chosen.append(int(c))
    return sorted(chosen)


def default_frame(q: Query, smooth: int = 15, edge: float = 0.15, moving: float = 1.5) -> int:
    """A frame to start from where the hands clearly move while working.

    Sub-tasks are tried from the longest down (the longest is usually the main manipulation). In each,
    the candidate clips lie inside it, away from its ends, and outside the first and last `edge` of the
    episode (the reach from rest and the return to rest). A clip clearly moves if its motion
    (motion_activity, averaged over `smooth` frames) is at least `moving` times the episode's median
    clip; the clearly moving candidate closest to the middle of the sub-task is taken. Without
    sub-tasks, or if none qualifies, the most moving clip outside the edges; then the middle anchor."""
    frames = q.frames
    if frames.size == 0:
        return 0
    if not q.processed:
        return int(frames[frames.size // 2])
    sm = smoothed_motion(q, smooth)
    T, H = sm.size, D.H
    if not np.isfinite(sm[frames]).any():
        return int(frames[frames.size // 2])
    typical = float(np.median(sm[frames][np.isfinite(sm[frames])]))
    inner = frames[(frames >= int(edge * T)) & (frames + H < T - int(edge * T))]
    segs = q.episode.get("meta", {}).get("segments") or []
    src = q.processed.get("source_frame")
    to_proc = (lambda i: int(np.searchsorted(src, i))) if src is not None else (lambda i: int(i))
    for sg in sorted(segs, key=lambda g: g["end"] - g["start"], reverse=True):
        a, b = to_proc(sg["start"]), to_proc(sg["end"])
        m = max(15, (b - a) // 10)
        cand = inner[(inner >= a + m) & (inner + H < b - m)]
        cand = cand[sm[cand] >= moving * typical] if typical > 0 else cand[sm[cand] > 0]
        if cand.size:
            mid = (a + b - H) / 2                               # clip centred in the sub-task
            return int(cand[int(np.argmin(np.abs(cand - mid)))])
    for cand in (inner, frames):
        if cand.size and np.isfinite(sm[cand]).any():
            return int(cand[int(np.argmax(sm[cand]))])
    return int(frames[frames.size // 2])


def local_video(e: dict) -> Path | None:
    """A pool episode's video on this machine, if there is one."""
    v = e.get("video")
    return Path(v) if v and Path(v).exists() else None


class Engine:
    """Search and views behind the demo page.

    human_view: how retrieved human clips are shown. "tracks": the video with the hand tracks drawn on
    it, when the converted file and its camera are at hand (EgoDex on your own machine), else as
    "video"; "video": the video itself; "drawn": the hands drawn from the pool's arrays (no video
    needed). A clip without a video is always drawn. flip_mirrored: show the video of a clip that was
    matched as its mirror image flipped (True) or as recorded (False). video_for(episode) gives the
    path of a pool episode's video, or None. featured: the example shown first, with its result
    (an example label, or text that one label contains). first: examples listed right after the
    featured one (the rest follow in order). start_frames: {label: frame} for examples that open at
    a given frame instead of default_frame. Both are read from the precomputed folder's index.json
    when not given. rcfg: the search settings; acfg: how robot clips are prepared, for the search and
    for the page (AnchorConfig.paper() for the paper's, D19)."""

    def __init__(self, pool_dir: str | Path, examples: str | Path | None = None, flow: bool = True,
                 rcfg: RetrievalConfig | None = None, encode=None, out_dir: str | Path | None = None,
                 featured: str | None = None, human_view: str = "tracks", flip_mirrored: bool = True,
                 video_for=None, precomputed: str | Path | None = None, first: list[str] | None = None,
                 start_frames: dict[str, int] | None = None, acfg: AnchorConfig | None = None):
        if human_view not in ("tracks", "video", "drawn"):
            raise ValueError(f"human_view must be tracks, video or drawn, not {human_view!r}")
        self.pool = Pool(pool_dir)
        self.pool_cfg = PoolConfig(**self.pool.meta["config"])
        self.rcfg = rcfg or RetrievalConfig()
        self.acfg = acfg or AnchorConfig()
        self.flow = None
        if flow and (Path(pool_dir) / "flow_stats.npy").exists():
            from .flow import FlowScorer

            self.flow = FlowScorer(self.pool)
        self.encode = encode
        self.human_view, self.flip_mirrored = human_view, flip_mirrored
        self.video_for = video_for or local_video
        self.examples: dict[str, Path] = {}
        if examples and Path(examples).exists():
            if Path(examples).is_dir():                     # a folder of SiMDex files
                files = sorted(Path(examples).rglob("*.simdex.npz"))
            else:                                            # a list from scripts/pick_display_episodes.py
                from .mine import display_files

                files = display_files(Path(examples))
            for f in files:
                if not f.exists() or len(self.examples) >= 100:
                    continue
                meta = load_simdex(f)["meta"]
                label = (f"{f.parent.parent.name} / episode {meta['sharpadex']['episode_index']}" if "sharpadex" in meta
                         else meta["episode_id"])
                self.examples[label] = f
        labels = sorted(self.examples)
        hits = [lab for lab in labels if featured and (lab == featured or featured in lab)]
        self.featured = hits[0] if hits else (labels[0] if labels else None)
        if out_dir is None:                          # a temporary folder, removed when the program ends
            self.out_dir = Path(tempfile.mkdtemp(prefix="simdex_app_"))
            atexit.register(shutil.rmtree, self.out_dir, ignore_errors=True)
        else:
            self.out_dir = Path(out_dir)
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self._geo = {}
        self._featured_result = None
        self._example_results: dict[str, tuple] = {}
        self.precomputed: dict[str, dict] = {}         # example label -> result read from precompute()
        self.precomputed_dir = None
        page = {}
        if precomputed and (Path(precomputed) / "index.json").exists():
            self.precomputed_dir = Path(precomputed)
            page = json.loads((self.precomputed_dir / "index.json").read_text())
            # Results made with other search settings (say, without --paper) are searched again instead.
            # Folders written before the settings were recorded were made with the defaults.
            defaults = search_settings(RetrievalConfig(), AnchorConfig())
            if page.get("search_settings", defaults) == search_settings(self.rcfg, self.acfg):
                self.precomputed = load_precomputed(self.precomputed_dir)
            else:
                print(f"{self.precomputed_dir}: made with other search settings; the examples are searched "
                      "when picked", file=sys.stderr)
        first = page.get("first", []) if first is None else first
        self.first = [lab for lab in first if lab in self.examples]
        start_frames = page.get("start_frames", {}) if start_frames is None else start_frames
        self.start_frames = {lab: int(t) for lab, t in start_frames.items() if lab in self.examples}

    def example_labels(self) -> list[str]:
        """Example labels for the menu: the featured one first, then those in `first`, then the rest in order."""
        head = [self.featured] if self.featured else []
        head += [lab for lab in self.first if lab not in head]
        return head + sorted(lab for lab in self.examples if lab not in head)

    def start_frame(self, q: Query) -> int:
        """The frame an example opens at: its frame in start_frames (the nearest frame it can start from),
        else default_frame."""
        t = self.start_frames.get(q.label)
        if t is None or q.frames.size == 0:
            return default_frame(q)
        return int(q.frames[np.argmin(np.abs(q.frames - t))])

    # ---------------------------------------------------------------- inputs

    def _query(self, ep: dict, label: str, check=None, video=None) -> Query:
        r = process_episode(ep, self.acfg.pool_config(), human=False)      # as the search sees the clip
        frames = np.nonzero(window_hands(r["valid"]).any(1))[0]
        return Query(ep, label, frames, check, video, r)

    def example(self, label: str) -> Query:
        return self._query(load_simdex(self.examples[label]), label)

    def load(self, path: str | Path) -> Query:
        """A file on this machine (command line): checked, and its video used when present."""
        rep = checker.module().check_episode(Path(path))
        if rep["status"] != "PASS":
            return Query({}, str(path), np.zeros(0, np.int64), rep)
        ep = load_simdex(path)
        return self._query(ep, ep["meta"]["episode_id"], rep)

    def upload(self, data: bytes, name: str = "upload.simdex.npz", video: MemoryVideo | None = None) -> Query:
        """Check and load an uploaded file from its bytes; nothing is written."""
        rep = checker.module().check_episode(data, name=name)
        if rep["status"] != "PASS":
            return Query({}, name, np.zeros(0, np.int64), rep)
        ep = load_simdex(data, name=name)
        ep["meta"].pop("video", None)              # paths inside an upload point to the user's machine
        return self._query(ep, name, rep, video)

    def with_video(self, q: Query, video: MemoryVideo | None) -> Query:
        return Query(q.episode, q.label, q.frames, q.check, video, q.processed)

    # ---------------------------------------------------------------- views

    def video_frames(self, q: Query, t: int, count: int = D.H + 1) -> list[np.ndarray]:
        """Uploaded-video frames for processed frames t..t+count-1 (data not at 30 fps is resampled;
        frame i of the video is frame i of the uploaded arrays)."""
        T = q.processed["valid"].shape[0]
        src = q.processed.get("source_frame")
        idx = [int(src[i]) if src is not None else i for i in range(t, min(t + count, T))]
        return [q.video[min(j, len(q.video) - 1)] for j in idx]

    def upload_flow_stats(self, q: Query, t: int) -> np.ndarray:
        """Flow statistics for the 30 steps after processed frame t, from the uploaded video. Data not at
        30 fps: the flow between video frames, mapped to the 30 fps steps as the pool's flow cache does
        (simdex.flow.build_cache). NaN rows where the video is too short."""
        from .flow import frames_stats

        cfg = self.flow.cfg
        src = q.processed.get("source_frame")
        rows = np.arange(t, t + D.H) if src is None else np.asarray(src[t:t + D.H], np.int64)
        out = np.full((D.H, stat_size(cfg)), np.nan, np.float32)
        j0, j1 = int(rows.min()), min(int(rows.max()) + 1, len(q.video) - 1)
        if j1 <= j0:
            return out
        S = frames_stats([q.video[j] for j in range(j0, j1 + 1)], cfg)      # row k: video j0+k -> j0+k+1
        ok = rows - j0 < len(S)
        out[: rows.size][ok] = S[(rows - j0)[ok]]
        return out

    def robot_frames(self, q: Query, t: int, count: int = D.H + 1) -> list[np.ndarray]:
        """Frames t..t+count-1 of the query: its video (SharpaDex with the hand tracks when the head
        camera's calibration is at hand), the uploaded video, or its hands drawn from the data."""
        meta = q.episode["meta"]
        T = q.processed["valid"].shape[0]
        video = meta.get("video")
        if video and Path(video).exists():
            idx = list(range(t, min(t + count, T)))
            if "sharpadex" in meta:
                from .sidebyside import RobotSeason, robot_clip

                season = Path(q.episode["path"]).parent
                if season not in self._geo:
                    self._geo[season] = RobotSeason(season) if RobotSeason.calib_dir(season) else None
                if self._geo[season] is not None:
                    return robot_clip(Path(q.episode["path"]), t, self._geo[season], idx)[0]
            src = q.processed.get("source_frame")
            idx = [int(src[i]) if src is not None else i for i in idx]
            imgs = read_frames(video, idx)
            return [imgs.get(i, imgs[max(imgs)]) for i in idx]
        if q.video:
            return self.video_frames(q, t, count)
        return _skeleton(q.processed, t, "your data, drawn")[:count]

    def human_frames(self, e: dict, t: int, mirrored: bool) -> list[np.ndarray]:
        return self.human_clip(e, t, mirrored)[0]

    def human_clip(self, e: dict, t: int, mirrored: bool) -> tuple[list[np.ndarray], str]:
        """Frames t..t+30 of a pool episode and how they are shown: "tracks" (video with the hand tracks,
        mirrored as in the pool), "flipped" (the video, flipped), "as recorded" (the video) or "drawn"
        (the hands from the pool's arrays, mirrored as in the pool). See the class docstring."""
        video = self.video_for(e) if self.human_view != "drawn" else None
        if video is None:
            return self.pool_skeleton(e, t), "drawn"
        if self.human_view == "tracks":
            path = Path(e["path"]) if e.get("path") else None
            if path is not None and path.exists():
                with np.load(path) as z:
                    has_camera = "camera_pose" in z.files and "camera_intrinsics" in z.files
                if has_camera:
                    from .sidebyside import human_clip

                    return human_clip(path, t, mirrored)[0], "tracks"
        src = e.get("source_frame")
        idx = [int(src[i]) if src is not None else i for i in range(t, min(t + D.H + 1, e["n_frames"]))]
        imgs = read_frames(video, idx)
        out = [imgs.get(i, imgs[max(imgs)]) for i in idx]
        if mirrored and self.flip_mirrored:
            return [cv2.flip(x, 1) for x in out], "flipped"
        return out, "as recorded"

    def pool_skeleton(self, e: dict, t: int) -> list[np.ndarray]:
        """Hands of a pool episode drawn from the pool's frame arrays (already mirrored if the episode is)."""
        sl = slice(e["frame_start"], e["frame_start"] + e["n_frames"])
        r = {k: np.asarray(getattr(self.pool, f"frames_{k}")[sl]) for k in ("wrist_pos", "wrist_rot", "p", "valid")}
        return _skeleton(r, t, "human clip, drawn", BODY_AXES if e.get("source") == "EgoDex" else None)

    def preview(self, q: Query, t: int) -> np.ndarray:
        return cv2.cvtColor(self.robot_frames(q, t, 1)[0], cv2.COLOR_BGR2RGB)

    # ---------------------------------------------------------------- search

    def search(self, q: Query, t: int, use_flow: bool = True, top: int = 3, video_path: str | Path | None = None,
               media: str = "grid", media_dir: str | Path | None = None) -> dict:
        """The `top` most similar human clips for the clip that starts at frame t. media="grid": one video
        with the robot clip and the human clips in a 2x2 grid (res["video"]); "cards": one short video and
        a poster image per clip, in media_dir (default: the output folder), described in res["cards"]."""
        from .mine import mine
        from .sidebyside import _write_video

        t0 = time.time()
        a = episode_anchors(q.episode, self.acfg, frames=[int(t)], encode=self.encode)
        if not a:
            raise ValueError(f"frame {t} has no hand valid for the next 30 frames")
        a = a[0]
        flow = None
        if use_flow and self.flow is not None:
            if q.video:
                a.meta["flow_stats"] = self.upload_flow_stats(q, int(t))
                flow = self.flow
            elif a.meta.get("video") and Path(a.meta["video"]).exists():
                flow = self.flow
        per_anchor, _, timings = mine(self.pool, [a], self.rcfg, flow=flow)
        best = per_anchor.sort_values("rank").head(top).to_dict("records")
        t_search = time.time() - t0
        clips, shown = [self.robot_frames(q, int(t))], []
        for b in best:
            e = self.pool.episodes[int(np.asarray(self.pool.sample_episode)[b["sample"]])]
            frames, how = self.human_clip(e, int(b["human_t"]), bool(b["mirrored"]))
            clips.append(frames)
            shown.append(how)
        self._clean_outputs()
        stamp = f"result_{int(time.time() * 1000)}"
        video, cards = None, []
        if media == "cards":
            folder = Path(media_dir) if media_dir else self.out_dir
            folder.mkdir(parents=True, exist_ok=True)
            files = [write_card_media(frames, folder / (f"{stamp}_{k}" if not media_dir else f"clip{k}"))
                     for k, frames in enumerate(clips)]
            cards = self.cards(q, int(t), a.meta, best, shown, files)
        else:
            video = Path(video_path) if video_path else self.out_dir / f"{stamp}.mp4"
            labels = ["query"] + [f"#{int(b['rank'])} {b['human_episode']}" + _mirror_note(b["mirrored"], how, short=True)
                                  for b, how in zip(best, shown)]
            _write_video(clips, video, fps=15, loops=2, labels=labels)
        n = int(timings.get("n_candidates", self.rcfg.k1))
        rows, lines = [], []
        for b, how in zip(best, shown):
            e = self.pool.episodes[int(np.asarray(self.pool.sample_episode)[b["sample"]])]
            ranks = {c: int(b[f"r_{c}"]) for c in COMPONENT_LABELS}
            flow_s = (f"{b['s_flow']:.2f} (#{int(b['r_flow'])})" if b.get("s_flow") == b.get("s_flow")
                      and b.get("s_flow") is not None else "-")
            rows.append([int(b["rank"]), b["human_episode"], int(b["human_t"]), "yes" if b["mirrored"] else "no",
                         e["task"]] + [ranks[c] if c in self.rcfg.components else "-"   # "-": not in the sum
                                      for c in ("ft", "wr", "tr", "rot", "amt", "lang")] + [flow_s])
            best_two = sorted((v, c) for c, v in ranks.items() if c in self.rcfg.components)[:2]
            lines.append(f"**#{int(b['rank'])}** {b['human_episode']}, frame {int(b['human_t'])}: closest in "
                         + " and ".join(f"{COMPONENT_LABELS[c]} (rank {v:,} of {n:,})" for v, c in best_two)
                         + f"; language similarity {b['sim_lang']:.2f}" + _mirror_note(b["mirrored"], how))
        stage = {k: timings[f"stage{k}_s"]["total"] for k in (1, 2, 3) if f"stage{k}_s" in timings}
        return {"video": str(video) if video else None, "rows": rows, "lines": lines, "anchor": a.meta,
                "stage_s": stage, "search_s": t_search, "total_s": time.time() - t0, "n_candidates": n,
                "best": best, "shown": shown, "frame": int(t), "cards": cards,
                "plain_rows": self.plain_rows(best, shown), "label": q.label}

    # ---------------------------------------------------------------- plain words

    def _episode(self, b: dict) -> dict:
        return self.pool.episodes[int(np.asarray(self.pool.sample_episode)[b["sample"]])]

    def _source_time(self, e: dict, t: int) -> int:
        src = e.get("source_frame")
        return int(src[t]) if src is not None and t < len(src) else int(t)

    def _alike(self, b: dict) -> str:
        """The two parts of the motion where this clip ranks best, in plain words."""
        ranks = sorted((int(b[f"r_{c}"]), c) for c in self.rcfg.components if f"r_{c}" in b)
        return " and ".join(PLAIN_NAMES[c] for _, c in ranks[:2])

    def plain_rows(self, best: list[dict], shown: list[str]) -> list[list]:
        """The page's main table: rank, clip, what the person does, hand, time, best parts."""
        rows = []
        for b, how in zip(best, shown):
            e = self._episode(b)
            task, n = episode_words(b["human_episode"])
            hand = hand_words(main_hands(b), bool(b["mirrored"]))
            if b["mirrored"] and how in ("flipped", "tracks", "drawn"):
                hand += " (shown mirrored)"
            rows.append([int(b["rank"]), f"{task}, episode {n}" if n else task, e.get("task", ""), hand,
                         clock(self._source_time(e, int(b["human_t"]))), self._alike(b)])
        return rows

    def cards(self, q: Query, t: int, anchor: dict, best: list[dict], shown: list[str], files: list) -> list[dict]:
        """Captions and media of the result tiles: the robot clip first, then the human clips."""
        robot_hand = hand_words(main_hands(best[0])) if best else ""
        out = [{"robot": True, "title": "Robot" + (f" \u00b7 {robot_hand}" if robot_hand else ""),
                "text": anchor.get("text", ""), "meta": f"{plain_label(q.label)} \u00b7 {clock(int(t))}",
                "video": str(files[0][0]), "poster": str(files[0][1])}]
        for b, how, (video, poster), row in zip(best, shown, files[1:], self.plain_rows(best, shown)):
            meta = f"{row[1]} \u00b7 {row[4]}"
            if b["mirrored"]:
                meta += " \u00b7 matched as its mirror image"
            meta += f" \u00b7 most alike in {row[5]}"
            out.append({"robot": False, "title": f"#{int(b['rank'])} \u00b7 {row[3]}", "text": row[2], "meta": meta,
                        "video": str(video), "poster": str(poster)})
        return out

    def featured_result(self) -> tuple[Query, dict] | None:
        """The featured example at its opening frame and its result, computed once and kept (the page
        opens with it)."""
        if self.featured is None:
            return None
        if self._featured_result is None:
            q = self.example(self.featured)
            res = self.search(q, self.start_frame(q), use_flow=self.flow is not None,
                              video_path=self.out_dir / "featured.mp4")
            self._featured_result = (q, res)
        return self._featured_result

    def example_result(self, label: str) -> tuple[Query, dict]:
        """An example at its opening frame and its result (result tiles), computed once and kept."""
        if label not in self._example_results:
            q = self.example(label)
            res = self.search(q, self.start_frame(q), use_flow=self.flow is not None, media="cards",
                              media_dir=self.out_dir / "examples" / _slug(label))
            self._example_results[label] = (q, res)
        return self._example_results[label]

    def _clean_outputs(self):
        now = time.time()
        for f in list(self.out_dir.glob("result_*.mp4")) + list(self.out_dir.glob("result_*.jpg")):
            if now - f.stat().st_mtime > KEEP_OUTPUTS_S:
                f.unlink(missing_ok=True)

    # ---------------------------------------------------------------- examples shown at once

    def thumbnail(self, label: str) -> Path:
        """A small picture of an example at its opening frame (precomputed, or made once)."""
        pre = self.precomputed.get(label)
        if pre is not None:
            return Path(pre["thumb"])
        path = self.out_dir / f"thumb_{_slug(label)}.jpg"
        if not path.exists():
            q = self.example(label)
            cv2.imwrite(str(path), _cover(self.robot_frames(q, self.start_frame(q), 1)[0]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return path

    def precompute(self, folder: str | Path, labels: list[str] | None = None, use_flow: bool | None = None,
                   header: list[tuple[str, str, str]] | None = None, log=print) -> dict:
        """Search every example at its opening frame (start_frame) and keep what the page shows: the result
        clips and posters, the captions and tables, the frame range, a preview and a thumbnail. The page
        then shows an example's result as soon as it is picked. header: the page's small animation
        (header.webp), as [(example label, robot caption, human caption), ...]: each example's robot clip
        next to the first human clip found for it, one after the other; an empty caption is made from
        the task names. Default: the featured example. index.json records the featured example, the
        examples listed first, the opening frames and the animation, which the page reads back."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        use_flow = self.flow is not None if use_flow is None else use_flow
        header = header if header is not None else ([(self.featured, "", "")] if self.featured else [])
        captions = {lab: (robot, human) for lab, robot, human in header}
        index, pairs = {}, {}
        for label in labels or self.example_labels():
            t0 = time.time()
            q = self.example(label)
            t = self.start_frame(q)
            sub = folder / _slug(label)
            res = self.search(q, t, use_flow=use_flow, media="cards", media_dir=sub)
            robot = self.robot_frames(q, t, 1)[0]
            cv2.imwrite(str(sub / "preview.jpg"), robot, [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(str(sub / "thumb.jpg"), _cover(robot), [cv2.IMWRITE_JPEG_QUALITY, 85])
            entry = {"label": label, "frame": int(t), "frames": [int(q.frames[0]), int(q.frames[-1])],
                     "info": example_info(q), "summary": result_summary(res, len(self.pool)),
                     "details": summary_markdown(res), "rows": res["plain_rows"], "detail_rows": res["rows"],
                     "cards": [{**c, "video": Path(c["video"]).name, "poster": Path(c["poster"]).name}
                               for c in res["cards"]],
                     "best": [[b["human_episode"], int(b["human_t"]), bool(b["mirrored"])] for b in res["best"]],
                     "use_flow": bool(use_flow), "seconds": round(time.time() - t0, 2)}
            (sub / "result.json").write_text(json.dumps(entry, indent=1))
            index[label] = _slug(label)
            if label in captions and len(res["cards"]) > 1:
                robot_text, human_text = captions[label]
                pairs[label] = (self.robot_frames(q, t), read_clip(Path(res["cards"][1]["video"])),
                                (robot_text or f"Robot: {plain_label(label).split(', episode')[0]}",
                                 human_text or f"Human: {episode_words(res['best'][0]['human_episode'])[0]}"))
            log(f"precomputed {label}: frame {t}, {[b['human_episode'] for b in res['best']]} ({entry['seconds']} s)")
        shown = [lab for lab, _, _ in header if lab in pairs]
        if shown:
            write_header([pairs[lab] for lab in shown], folder / "header.webp")
        page = {"featured": self.featured, "first": self.first, "start_frames": self.start_frames,
                "header": [[lab, *pairs[lab][2]] for lab in shown], "examples": index,
                "search_settings": search_settings(self.rcfg, self.acfg)}
        (folder / "index.json").write_text(json.dumps(page, indent=1))
        return index


def _mirror_note(mirrored: bool, how: str, short: bool = False) -> str:
    """How a clip matched as its mirror image is shown ('' for a clip matched as recorded)."""
    if not mirrored:
        return ""
    if how == "as recorded":
        return " (matched mirrored)" if short else " (matched as its mirror image; shown as recorded)"
    return " (mirrored)" if short else f" (matched as its mirror image; shown {'drawn, ' if how == 'drawn' else ''}mirrored)"


def _slug(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_") or "example"


def _fit(img: np.ndarray, size=CARD_SIZE, bg=(17, 17, 17)) -> np.ndarray:
    """img letterboxed into size (W, H), never cropped."""
    W, H = size
    s = min(W / img.shape[1], H / img.shape[0])
    r = cv2.resize(img, (max(1, int(round(img.shape[1] * s))), max(1, int(round(img.shape[0] * s)))),
                   interpolation=cv2.INTER_AREA)
    out = np.full((H, W, 3), bg, np.uint8)
    y, x = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def _cover(img: np.ndarray, size=THUMB_SIZE, center_y: float = 0.66) -> np.ndarray:
    """img cropped to the aspect of size (W, H) and resized; a crop in height keeps the band around
    `center_y` (head-camera views: the hands work in the lower part of the picture)."""
    W, H = size
    h, w = img.shape[:2]
    if w / h < W / H:                                        # too tall: keep a band of rows
        ch = int(round(w * H / W))
        y0 = min(max(0, int(center_y * h) - ch // 2), h - ch)
        img = img[y0:y0 + ch]
    else:                                                    # too wide: keep the middle columns
        cw = int(round(h * W / H))
        x0 = (w - cw) // 2
        img = img[:, x0:x0 + cw]
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def write_card_media(frames: list[np.ndarray], stem: Path, fps: int = 15) -> tuple[Path, Path]:
    """One result tile: the clip as H.264 at half speed, and its first frame as the poster."""
    from .viz import write_mp4

    tiles = [_fit(f) for f in frames]
    video, poster = stem.with_suffix(".mp4"), stem.with_suffix(".jpg")
    write_mp4(tiles, video, fps=fps)
    cv2.imwrite(str(poster), tiles[0], [cv2.IMWRITE_JPEG_QUALITY, 85])
    return video, poster


def read_clip(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        out.append(img)
    cap.release()
    return out


def caption_band(text: str, size: tuple[int, int], bg=(28, 28, 28, 235), fg=(245, 245, 245, 255)) -> np.ndarray:
    """A caption for the page's animation: the text centred in a dark rounded band (RGBA, W x H), in the
    largest size up to 60% of the band's height that fits its width (cut with an ellipsis if none does)."""
    from PIL import Image, ImageDraw, ImageFont

    W, H = size
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not text:
        return np.asarray(img)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0, 0, W - 1, H - 1), radius=min(8, H // 3), fill=bg)

    def font(px):
        try:
            return ImageFont.load_default(size=px)          # Pillow >= 10.1: a scalable font
        except TypeError:
            return ImageFont.load_default()
    room = W - 2 * max(6, H // 4)
    for px in range(max(10, int(H * 0.6)), 9, -1):
        f = font(px)
        if draw.textlength(text, font=f) <= room:
            break
    while draw.textlength(text, font=f) > room and len(text) > 1:
        text = text[:-2].rstrip() + "\u2026"
    draw.text((W / 2, H / 2), text, font=f, fill=fg, anchor="mm")
    return np.asarray(img)


def shown_frames(n: int, fps: float = 15, speed: float = 0.5, source_fps: float = FPS) -> list[int]:
    """The frames an animation shows of an n-frame clip played at `speed` times real time with `fps`
    frames a second on screen: all of them when fps = source_fps * speed, evenly fewer when lower."""
    step = source_fps * speed / fps
    return sorted({min(n - 1, int(j * step + 0.5)) for j in range(int(np.ceil(n / step)))})


def write_header(pairs: list[tuple[list[np.ndarray], list[np.ndarray], tuple[str, str]]], out: Path,
                 tile=(320, 180), gap: int = 48, band: int = 40, fps: float = 15, speed: float = 0.5,
                 pause_ms: int = 600, quality: int = 60):
    """The page's small animation (animated WebP, looping): one pair after the other, each a robot clip,
    an arrow and the human clip found for it, side by side on a transparent background, with each clip's
    caption in a dark band under it. The clips play at half speed, 15 frames a second on screen (every
    frame; fps=10 shows two of every three, a smaller file), and the last frame of a pair is held for pause_ms.
    Nothing is drawn on the clips themselves. pairs: [(robot frames, human frames, (robot caption, human
    caption)), ...]"""
    from PIL import Image

    W, H = tile
    frames, durations = [], []
    for robot, human, texts in pairs:
        bands = [caption_band(text, (W, band)) for text in texts] if band else []
        for k in shown_frames(max(len(robot), len(human)), fps, speed):
            canvas = np.zeros((H + (4 + band if band else 0), 2 * W + gap, 4), np.uint8)
            for j, clip in enumerate((robot, human)):
                frame = clip[min(k, len(clip) - 1)]
                # the robot's head camera is square: keep the band where the hands work; the human clip
                # (EgoDex) is already 16:9 and is only resized
                img = cv2.cvtColor(_cover(frame, tile, center_y=0.55) if j == 0 else _fit(frame, tile), cv2.COLOR_BGR2RGBA)
                x = j * (W + gap)
                canvas[:H, x:x + W] = img
                if band:
                    canvas[H + 4:, x:x + W] = bands[j]
            y = H // 2
            cv2.arrowedLine(canvas, (W + 8, y), (W + gap - 8, y), (150, 150, 150, 255), 3, cv2.LINE_AA, tipLength=0.35)
            frames.append(Image.fromarray(canvas, "RGBA"))
            durations.append(int(round(1000 / fps)))
        durations[-1] += pause_ms
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, quality=quality,
                   method=6, minimize_size=True)


def search_settings(rcfg: RetrievalConfig, acfg: AnchorConfig | None = None) -> dict:
    """The settings a result depends on, as JSON keeps them: all of RetrievalConfig but the thread count,
    and how robot clips are prepared (all of AnchorConfig but the stride)."""
    d = {k: v for k, v in vars(rcfg).items() if k != "threads"}
    d["robot_clips"] = {k: v for k, v in vars(acfg or AnchorConfig()).items() if k != "stride"}
    return json.loads(json.dumps(d))


def load_precomputed(folder: Path) -> dict[str, dict]:
    """Results written by Engine.precompute, with absolute paths."""
    index = json.loads((folder / "index.json").read_text())
    out = {}
    for label, slug in index["examples"].items():
        sub = folder / slug
        entry = json.loads((sub / "result.json").read_text())
        for c in entry["cards"]:
            c["video"], c["poster"] = str(sub / c["video"]), str(sub / c["poster"])
        entry["preview"], entry["thumb"] = str(sub / "preview.jpg"), str(sub / "thumb.jpg")
        out[label] = entry
    return out


def example_info(q: Query) -> str:
    return f"**{plain_label(q.label)}**: {q.episode['meta'].get('task', '')}"


def result_summary(res: dict, n_pool: int) -> str:
    return (f"**The robot, {clock(res['frame'])}:** {res['anchor'].get('text', '')}  \n"
            f"Out of {n_pool:,} one-second clips of human hands, these three move most like it.")


def file_url(path: str | Path) -> str:
    """Where the page fetches a file that is in one of the app's static folders."""
    from urllib.parse import quote

    return "/gradio_api/file=" + quote(str(path), safe="/")


def cards_html(cards: list[dict], cls: str = "") -> str:
    """The result tiles: robot clip and human clips, each looping, with its caption below (the captions
    are never drawn on the clips). cls: sx-one (one tile a row) or sx-three (three a row)."""
    if not cards:
        return ""
    items = []
    for c in cards:
        e = html.escape
        items.append(
            f'<figure class="sx-card{" sx-robot" if c["robot"] else ""}">'
            f'<video src="{file_url(c["video"])}" poster="{file_url(c["poster"])}" autoplay muted loop playsinline '
            f'preload="auto"></video><figcaption><div class="sx-title">{e(c["title"])}</div>'
            f'<div class="sx-text">{e(c["text"])}</div><div class="sx-meta">{e(c["meta"])}</div></figcaption></figure>')
    return f'<div class="sx-cards{" " + cls if cls else ""}">' + "".join(items) + "</div>"


def summary_markdown(res: dict) -> str:
    st = ", ".join(f"Stage {'I' * k} {v:.2f} s" for k, v in res["stage_s"].items())
    head = (f"**Frame {res['frame']}**: {res['anchor']['text']}  \nCPU time: {st}; {res['total_s']:.1f} s with the videos. "
            f"Ranks are among the {res['n_candidates']:,} Stage I candidates (1 = most similar); "
            "flow is the Stage III similarity and its rank within the top 100.")
    return head + "\n\n" + "\n\n".join(res["lines"])


def _skeleton(r: dict, t: int, title: str, axes=None) -> list[np.ndarray]:
    """Drawn frames t..t+30 of a processed episode (simdex.pool.process_episode output); without
    `axes`, the view follows the hands (view_axes)."""
    ft = r["wrist_pos"][:, :, None] + np.einsum("thij,thfj->thfi", r["wrist_rot"], r["p"].reshape(r["p"].shape[:2] + (5, 3)))
    axes = axes if axes is not None else view_axes(r["wrist_rot"], r["valid"])
    return skeleton_frames(r["wrist_pos"], ft, r["valid"], t, axes=axes, title=title)


def _read_and_delete(path: str | None) -> bytes | None:
    if not path:
        return None
    try:
        return Path(path).read_bytes()
    finally:
        Path(path).unlink(missing_ok=True)


def check_markdown(rep: dict | None) -> str:
    if rep is None:
        return ""
    out = [f"**Format check: {rep['status']}**"]
    out += [f"- error: {e}" for e in rep["errors"]]
    out += [f"- warning: {w}" for w in rep["warnings"]]
    out += [f"- note: {n}" for n in rep["notes"]]
    return "\n".join(out)


CREDITS = ("**Data.** Robot clips: [SharpaDex v1.0](https://huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0) "
           "by Sharpa Robotics, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); cut into short "
           "clips and shown at a lower resolution, with the hand tracks drawn on when the camera calibration "
           "is at hand. "
           "Human clips: [EgoDex](https://machinelearning.apple.com/research/egodex-learning-dexterous-manipulation) "
           "by Apple ([data](https://github.com/apple-aiml-research/ml-egodex)), available under "
           "[CC BY-NC-ND](https://github.com/apple-aiml-research/ml-egodex#license) terms. For non-commercial use.")

CITATION = """@misc{lin2026simdex,
  title         = {SiMDex: Mining Similar Egocentric Videos for Cross-Embodiment Dexterous Manipulation},
  author        = {Nie Lin and Takehiko Ohkawa and Sijin Chen and Ruoshi Wen and Zhuohang Li and Liqun Huang and Zhengming Zhu and Yiming Bao and Yunfei Li and Minjie Cai and Xiao Ma and Wei Xu and Yoichi Sato},
  year          = {2026},
  eprint        = {2608.04196},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2608.04196},
}"""                                                # as in the README

LINKS = {"Project page": "https://lin-nie.github.io/SiMDex/", "Paper": "https://arxiv.org/abs/2608.04196",
         "Code": "https://github.com/lin-nie/SiMDex"}


def hero_html(n: int, links: dict | None = None, repo_url: str | None = None) -> str:
    """The top of the page: what the demo does, in two sentences, and the links."""
    links = LINKS if links is None else links
    dev = (f'<a href="{repo_url.rstrip("/")}/blob/main/DEVIATIONS.md" target="_blank">DEVIATIONS.md</a>'
           if repo_url else "DEVIATIONS.md")
    nav = " &middot; ".join(f'<a href="{u}" target="_blank">{html.escape(k)}</a>' for k, u in links.items())
    return (f'<div class="sx-hero"><h1>SiMDex</h1><p class="sx-lead">Find human hand motions that match a robot\'s.</p>'
            f'<p>Pick a robot clip below. SiMDex compares how the robot\'s wrists and fingertips move over the next '
            f'second with {n:,} one-second clips of people\'s hands from EgoDex, and shows the three that move most '
            f'alike.</p>' + (f'<p class="sx-links">{nav}</p>' if nav else "")
            + f'<p class="sx-small">An independent implementation based on Sec. 3 and App. A&ndash;B of the SiMDex '
            f'paper; differences are listed in {dev}.</p></div>')


def animation_html(path: Path | None) -> str:
    if path is None or not Path(path).exists():
        return ""
    return (f'<figure class="sx-anim"><img src="{file_url(path)}" alt="Robot clips, each next to the human clip found for it">'
            '<figcaption>Left: a robot clip. Right: the closest human clip SiMDex finds in EgoDex.</figcaption></figure>')


UPLOAD_HELP = ("Upload an episode in SiMDex format (`.simdex.npz`). A video of the episode is optional: it is "
               "shown next to the human clips and used by Stage III. Frame i of the video must be frame i of "
               "the file. Files are checked first; nothing is kept after you leave.")

CSS = """
.sx-hero h1 {font-size: 2.2rem; margin: 0 0 .15rem; line-height: 1.15;}
.sx-hero .sx-lead {font-size: 1.25rem; font-weight: 600; margin: 0 0 .55rem;}
.sx-hero p {margin: .35rem 0; font-size: 1rem; line-height: 1.5;}
.sx-hero .sx-links a {font-weight: 600; text-decoration: none;}
.sx-hero .sx-small, .sx-anim figcaption {font-size: .85rem; color: var(--body-text-color-subdued);}
.sx-anim {margin: 0;}
.sx-anim img {display: block; width: 100%; height: auto;}
.sx-anim figcaption {margin-top: .25rem; text-align: center;}
.sx-cards {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px;}
.sx-cards.sx-one {grid-template-columns: minmax(0, 1fr);}
.sx-cards.sx-three {grid-template-columns: repeat(3, minmax(0, 1fr));}
@media (max-width: 1100px) {.sx-cards {grid-template-columns: repeat(2, minmax(0, 1fr));}}
@media (max-width: 640px) {.sx-cards, .sx-cards.sx-three {grid-template-columns: 1fr;} .sx-hero h1 {font-size: 1.8rem;}
                           .sx-table {display: none !important;}}
.sx-card {margin: 0; border: 1px solid var(--border-color-primary); border-radius: 10px; overflow: hidden;
          background: var(--block-background-fill);}
.sx-card.sx-robot {border: 2px solid var(--color-accent);}
.sx-card video {display: block; width: 100%; aspect-ratio: 16 / 9; background: #111; object-fit: contain;}
.sx-card figcaption {padding: 8px 10px 10px;}
.sx-title {font-weight: 700; font-size: 1rem;}
.sx-text {font-size: .92rem; margin-top: 2px; line-height: 1.35;}
.sx-meta {font-size: .8rem; color: var(--body-text-color-subdued); margin-top: 4px; line-height: 1.35;}
.sx-gallery, .sx-gallery .grid-wrap {height: auto !important; min-height: 0 !important; max-height: none !important;
                                     overflow: visible !important;}
.sx-gallery .grid-container {grid-template-columns: repeat(auto-fill, minmax(100px, 1fr)) !important;
                             gap: 8px !important;}
@media (max-width: 640px) {.sx-gallery .grid-container {grid-template-columns: repeat(3, minmax(0, 1fr)) !important;}}
.sx-gallery .gallery-item {height: auto !important;}
.sx-gallery .thumbnail-item {aspect-ratio: auto !important; height: auto !important; overflow: visible !important;
                             display: flex !important; flex-direction: column; background: none !important;
                             box-shadow: none !important; border: none !important;}
.sx-gallery .thumbnail-item img {aspect-ratio: 16 / 9; width: 100%; height: auto !important; object-fit: cover;
                                 border-radius: 6px;}
.sx-gallery .thumbnail-item.selected img {outline: 2px solid var(--color-accent); outline-offset: 2px;}
.sx-gallery .caption-label {position: static !important; transform: none !important; max-width: 100% !important;
                            background: none !important; border: none !important; box-shadow: none !important;
                            padding: 3px 1px 0 !important; text-align: left; white-space: normal !important;
                            font-size: .72rem; line-height: 1.2; color: var(--body-text-color);}
.sx-hero .sx-small a {padding: 0 !important;}
.sx-table, .sx-table * {font-family: var(--font) !important;}
"""


def scroll_js(after: str) -> str:
    """Page script run after a pick (after="pick") or a search ("search"): when the result clips are not
    all in view, scroll to the result row; after a search on a narrow screen, where the human clips come
    below the robot's controls, scroll to the human clips."""
    return """() => { setTimeout(() => {
  const block = document.getElementById('sx-result');
  if (!block) return;
  const h = window.innerHeight;
  const vids = [...block.querySelectorAll('.sx-card video')];
  if (vids.length && vids.every(v => { const r = v.getBoundingClientRect(); return r.top >= 0 && r.bottom <= h; })) return;
  const robot = document.getElementById('sx-robot'), humans = document.getElementById('sx-humans');
  const stacked = robot && humans && humans.getBoundingClientRect().top >= robot.getBoundingClientRect().bottom - 1;
  const to = ('%s' === 'search' && stacked) ? humans : block;
  window.scrollTo({top: window.scrollY + to.getBoundingClientRect().top - 12, behavior: 'smooth'});
}, 80); }""" % after


def theme():
    import gradio as gr

    system = ["system-ui", "-apple-system", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"]
    return gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", font=system,
                          font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"])


def launch(demo, **kw):
    """demo.launch with the page's style and upload limit."""
    kw.setdefault("max_file_size", MAX_UPLOAD)
    return demo.launch(css=CSS, theme=theme(), **kw)


def build_ui(engine: Engine, intro: str | None = None, credits: str = CREDITS, links: dict | None = None,
             repo_url: str | None = None, citation: str | None = CITATION):
    """The demo page, top to bottom: the introduction and the animation; the example thumbnails, with the
    upload in a closed section; the result row: on the left the robot clip and, under it, the controls
    to search from another moment, on the right the three human clips side by side and a short table
    (on a phone: one under the other); then the detailed ranks, the conversion prompt, the data credits
    and the citation. Picking an example thumbnail shows its result at once when it was precomputed
    (Engine.precompute); otherwise the search runs then. After a pick or a search the page scrolls to the
    result row when its clips are not all in view."""
    import gradio as gr

    static = [engine.out_dir] + ([engine.precomputed_dir] if engine.precomputed_dir else [])
    gr.set_static_paths(static)
    labels = engine.example_labels()
    gallery_items = [(str(engine.thumbnail(lab)), plain_label(lab).split(", episode")[0]) for lab in labels]
    header = engine.precomputed_dir / "header.webp" if engine.precomputed_dir else None

    def outputs_for(q: Query | None, res: dict | None, pre: dict | None):
        """summary, robot tile, human tiles, table, slider, preview, info, details, detail table."""
        tiles = pre["cards"] if pre is not None else res["cards"]
        robot = cards_html([c for c in tiles if c["robot"]], "sx-one")
        humans = cards_html([c for c in tiles if not c["robot"]], "sx-three")
        if pre is not None:
            return (pre["summary"], robot, humans, pre["rows"],
                    gr.update(minimum=pre["frames"][0], maximum=pre["frames"][1], value=pre["frame"]),
                    pre["preview"], pre["info"], pre["details"], pre["detail_rows"])
        return (result_summary(res, len(engine.pool)), robot, humans, res["plain_rows"],
                gr.update(minimum=int(q.frames[0]), maximum=int(q.frames[-1]), value=res["frame"]),
                engine.preview(q, res["frame"]), example_info(q), summary_markdown(res), res["rows"])

    def show(label: str):
        """An example and its result at its opening frame: [query or None, label] + outputs."""
        pre = engine.precomputed.get(label)
        if pre is not None:
            return [None, label, *outputs_for(None, None, pre)]
        q, res = engine.example_result(label)
        return [q, label, *outputs_for(q, res, None)]

    def on_pick(evt):
        return show(labels[evt.index])

    on_pick.__annotations__ = {"evt": gr.SelectData}     # a real type, so that Gradio passes the event

    def ensure_query(q, label):
        """Load the example in the background after its precomputed result is on the page."""
        if (q is None or q.label != label) and label in engine.examples:
            return engine.example(label)
        return q

    def on_open():
        if not labels:
            return [None, None, "", "", "", None, gr.update(), None, UPLOAD_HELP, "", None]
        return show(engine.featured or labels[0])

    def query_for(q, label):
        if q is None and label in engine.examples:
            q = engine.example(label)
        if q is None:
            raise gr.Error("Pick an example or upload a file first.")
        return q

    def unmark_examples(label):
        """After a search of an uploaded episode no example is shown: no thumbnail stays marked."""
        return gr.skip() if label else gr.Gallery(selected_index=None)    # a component: None is sent

    def on_frame(q, label, t):
        q = query_for(q, label)
        t = int(q.frames[np.argmin(np.abs(q.frames - int(t)))])
        return q, engine.preview(q, t)

    def on_search(q, label, t, use_flow):
        q = query_for(q, label)
        t = int(q.frames[np.argmin(np.abs(q.frames - int(t)))])
        res = engine.search(q, t, use_flow=use_flow, media="cards")
        out = outputs_for(q, res, None)
        return [q, out[0], out[1], out[2], out[3], out[5], out[7], out[8]]

    def loaded(q: Query):
        """State, slider, preview and message for an uploaded file."""
        if q.frames.size == 0:
            msg = check_markdown(q.check)
            if q.check is None or q.check["status"] == "PASS":
                msg += "\n\nNo frame has a hand valid for the next 30 frames."
            return None, None, gr.update(), None, msg
        t = default_frame(q)
        msg = check_markdown(q.check) + "\n\n" + f"**{q.label}**: {q.episode['meta'].get('task', '')} " \
              f"({len(q.frames)} frames to start from). Pick a frame and press the search button."
        if q.video is not None:
            n_data = q.episode["wrist_pos"].shape[0]
            msg += f"\n\nVideo: {len(q.video)} frames" + (" (only the first ones are kept)" if q.video.truncated else "")
            if abs(len(q.video) - n_data) > 1:
                msg += f"; the file has {n_data} frames. Frame i of the video should be frame i of the file."
        return (q, None, gr.update(minimum=int(q.frames[0]), maximum=int(q.frames[-1]), value=t),
                engine.preview(q, t), msg)

    def on_npz(path, video):
        data = _read_and_delete(path)
        if data is None:
            return None, None, gr.update(), None, UPLOAD_HELP
        return loaded(engine.upload(data, name=Path(path).name, video=video))

    def on_video(path, q):
        data = _read_and_delete(path)
        if data is None:
            return None, q, gr.update(), gr.update(), gr.update(), gr.update()
        try:
            video = decode_video_bytes(data)
        except Exception as err:                       # not a video PyAV can read
            raise gr.Error(f"Could not read the video: {err}")
        if not len(video):
            raise gr.Error("The video has no frames.")
        if q is not None and q.check is not None:      # a file is loaded: attach the video to it
            return (video,) + loaded(engine.with_video(q, video))
        return (video, q, gr.update(), gr.update(), gr.update(),
                f"Video read ({len(video)} frames). Now upload the episode's .simdex.npz file.")

    def on_video_clear(q):
        if q is not None and q.check is not None:
            return (None,) + loaded(engine.with_video(q, None))
        return None, q, gr.update(), gr.update(), gr.update(), gr.update()

    with gr.Blocks(title="SiMDex: human hand motions for robot clips",
                   delete_cache=(KEEP_OUTPUTS_S, KEEP_OUTPUTS_S)) as demo:
        state = gr.State(None)                  # the loaded Query (examples load after their result shows)
        current = gr.State(None)                # the example label, or None for an upload
        pending_video = gr.State(None)
        with gr.Row(equal_height=False):
            with gr.Column(scale=3, min_width=300):
                gr.HTML(intro if intro is not None else hero_html(len(engine.pool), links, repo_url))
            if header is not None and header.exists():
                with gr.Column(scale=2, min_width=280):
                    gr.HTML(animation_html(header))
        gr.Markdown("### Pick a robot clip")
        gallery = gr.Gallery(gallery_items, columns=6, height="auto", allow_preview=False, show_label=False,
                             selected_index=0 if engine.featured and labels else None,    # the example shown first
                             object_fit="cover", elem_classes="sx-gallery", buttons=[])
        with gr.Accordion("Or upload your own robot episode (SiMDex format)", open=False):
            with gr.Row():
                up = gr.File(label="SiMDex file (.simdex.npz)", file_types=[".npz"], type="filepath")
                up_video = gr.File(label="Its video (optional)", file_types=["video"], type="filepath")
            gr.Markdown(UPLOAD_HELP)
        with gr.Column(elem_id="sx-result"):
            summary = gr.Markdown()
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=300, elem_id="sx-robot"):
                    robot_card = gr.HTML()
                    gr.Markdown("### Try another moment")
                    preview = gr.Image(label="Robot frame", height=150, interactive=False, buttons=[])
                    frame = gr.Slider(0, 1, step=1, label="Frame (the clip is this frame and the next 30)")
                    use_flow = gr.Checkbox(value=engine.flow is not None, label="Also compare the motion in the "
                                           "videos (optical flow, Stage III)", interactive=engine.flow is not None)
                    go = gr.Button("Find similar human motions", variant="primary")
                    info = gr.Markdown()           # the episode's task, or the check of an uploaded file
                with gr.Column(scale=2, min_width=480, elem_id="sx-humans"):
                    human_cards = gr.HTML()
                    table = gr.Dataframe(headers=PLAIN_COLUMNS, label="The closest human clips", interactive=False,
                                         wrap=True, column_widths=["7%", "17%", "34%", "12%", "13%", "17%"],
                                         elem_classes="sx-table")
        with gr.Accordion("Details: how each clip ranks on each part of the motion", open=False):
            details = gr.Markdown()
            detail_table = gr.Dataframe(headers=COLUMNS, label="Ranks per part of the motion (1 = most similar)",
                                        interactive=False, wrap=True)
        with gr.Accordion("Convert your own data", open=False):
            gr.Markdown("Paste this prompt into your AI coding assistant together with your data, your robot "
                        "description (URDF or MJCF) and `tools/simdex_check.py` (in the repository). The format is "
                        "described in `format/simdex_format_v0.1.md`. A LeRobot dataset with a URDF converts with "
                        "one command: install the tools with `pip install pysimdex`, then run "
                        "`simdex convert lerobot` (see the README). `simdex search` then searches a human pool on "
                        "your machine.")
            gr.Code(prompt_text(), language="markdown", label="Prompt", buttons=["copy"], interactive=False)
        if credits:
            gr.Markdown(credits)
        if citation:
            with gr.Accordion("Citation", open=False):
                gr.Code(citation, language=None, label="BibTeX", buttons=["copy"], interactive=False)

        shown = [summary, robot_card, human_cards, table, frame, preview, info, details, detail_table]
        picked = gallery.select(on_pick, None, [state, current] + shown)
        picked.then(ensure_query, [state, current], state)
        picked.then(None, None, None, js=scroll_js("pick"))
        demo.load(on_open, None, [state, current] + shown).then(ensure_query, [state, current], state)
        frame.release(on_frame, [state, current, frame], [state, preview])
        searched = go.click(on_search, [state, current, frame, use_flow],
                            [state, summary, robot_card, human_cards, table, preview, details, detail_table])
        searched.success(unmark_examples, current, gallery, show_progress="hidden")
        searched.success(None, None, None, js=scroll_js("search"))
        up.upload(on_npz, [up, pending_video], [state, current, frame, preview, info])
        up.clear(lambda: (None, None, gr.update(), None, UPLOAD_HELP), None, [state, current, frame, preview, info])
        up_video.upload(on_video, [up_video, state], [pending_video, state, current, frame, preview, info])
        up_video.clear(on_video_clear, state, [pending_video, state, current, frame, preview, info])
    return demo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SiMDex demo page (Gradio) on this machine")
    ap.add_argument("--pool", type=Path, required=True,
                    help="human pool (simdex demo and simdex quickstart build one in OUT/pool)")
    ap.add_argument("--examples", type=Path, default=None,
                    help="robot examples: a folder of .simdex.npz files, or a list from scripts/pick_display_episodes.py")
    ap.add_argument("--featured", default=None,
                    help="the example the page opens with, with its result: its label or text in it, e.g. a task name")
    ap.add_argument("--human-view", choices=("tracks", "video", "drawn"), default="tracks",
                    help="human clips: video with the hand tracks (default), video alone, or hands drawn from the pool")
    ap.add_argument("--no-flip", action="store_true", help="show clips matched as their mirror image as recorded")
    ap.add_argument("--paper", action="store_true",
                    help="the paper's settings: Stage II's four components with equal hand weights, "
                         "10,000 Stage I candidates, robot clips neither speed-filtered nor smoothed")
    ap.add_argument("--no-flow", action="store_true", help="never run Stage III")
    ap.add_argument("--precomputed", type=Path, default=None,
                    help="results of the examples written by Engine.precompute (shown at once)")
    ap.add_argument("--host", default="127.0.0.1", help="default: this machine only")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args(argv)
    if not (args.pool / "meta.json").exists():
        ap.error(f"{args.pool} is not a human pool (no meta.json); simdex demo builds one")
    serve(args.pool, args.examples, featured=args.featured, human_view=args.human_view, flip_mirrored=not args.no_flip,
          paper=args.paper, flow=not args.no_flow, host=args.host, port=args.port, precomputed=args.precomputed)
    return 0


def serve(pool: Path, examples: Path | None = None, featured: str | None = None, human_view: str = "tracks",
          flip_mirrored: bool = True, paper: bool = False, flow: bool = True, host: str = "127.0.0.1",
          port: int = 7860, precomputed: Path | None = None, log=print):
    """Load everything, compute the featured result, and serve the page (blocks)."""
    from . import language

    t0 = time.time()
    rcfg = RetrievalConfig.paper() if paper else RetrievalConfig()
    acfg = AnchorConfig.paper() if paper else AnchorConfig()
    engine = Engine(pool, examples, flow=flow, rcfg=rcfg, acfg=acfg, featured=featured, human_view=human_view,
                    flip_mirrored=flip_mirrored, precomputed=precomputed)
    language.encode(["warm up"], device="cpu")
    if engine.featured and engine.featured not in engine.precomputed:
        engine.example_result(engine.featured)
    log(f"loaded {len(engine.pool):,} human clips and {len(engine.examples)} robot examples in {time.time() - t0:.1f} s")
    launch(build_ui(engine), server_name=host, server_port=port, share=False)


def space_engine(root: str | Path, featured: str | None, video_for=None, precomputed: bool = True,
                 first: list[str] | None = None, start_frames: dict[str, int] | None = None) -> Engine:
    """The engine of the Hugging Face Space (scripts/build_space.py) on a data folder with pool/, examples/,
    clips/ and precomputed/: human clips are shown as recorded, with nothing drawn on them."""
    root = Path(root)

    def local(e):
        rel = e.get("video")
        return root / rel if rel and (root / rel).exists() else None

    return Engine(root / "pool", root / "examples", flow=(root / "pool" / "flow_stats.npy").exists(),
                  featured=featured, human_view="video", flip_mirrored=False, video_for=video_for or local,
                  precomputed=(root / "precomputed") if precomputed else None, first=first, start_frames=start_frames)


if __name__ == "__main__":
    raise SystemExit(main())
