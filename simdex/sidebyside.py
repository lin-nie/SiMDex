"""Side-by-side figures: a robot anchor and the human samples retrieved for it.

For each task of a display list (scripts/pick_display_episodes.py), one episode and one anchor
frame are drawn at random (fixed seed), never chosen by hand. The anchor goes through Stage I
and II (and Stage III if a flow cache is given); the figure shows the robot clip and the top
human clips at t, t+15 and t+30, the first frame with both hands' next 30 steps drawn in.
A short video plays the same clips together.

Human samples that the pool mirrored (D5) are shown with their video flipped left-right, so
that what is seen matches what was matched.

    python -m simdex.figures side-by-side --pool POOL --display LIST.json --out DIR [--seed 0 --top 3 --video]
"""
from __future__ import annotations

import json
import textwrap
import time
from pathlib import Path

import cv2
import numpy as np

from . import descriptor as D
from .anchors import AnchorConfig, episode_anchors, window_hands
from .figures import _load, egodex_track_image, sharpadex_track_image
from .pool import PoolConfig, process_episode
from .retrieval import RetrievalConfig
from .viz import read_frames

OFFSETS = (0, 15, 30)
TILE_H = 270
PANEL_W = 380
BG = (24, 24, 24)


def _fit(img: np.ndarray, h: int = TILE_H) -> np.ndarray:
    return cv2.resize(img, (int(round(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def _tag(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    out[0:h + 10, 0:w + 10] = (out[0:h + 10, 0:w + 10] * 0.35).astype(out.dtype)
    cv2.putText(out, text, (5, h + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _panel(lines: list[tuple[str, float]], h: int = TILE_H, w: int = PANEL_W) -> np.ndarray:
    """Text panel; each entry is (text, font scale); long text wraps."""
    img = np.full((h, w, 3), BG, np.uint8)
    y = 8
    for text, scale in lines:
        width = max(10, int(w / (16.5 * scale)) - 2)
        for part in textwrap.wrap(text, width) or [""]:
            (_, th), _ = cv2.getTextSize(part, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            y += th + 7
            if y > h - 4:
                return img
            cv2.putText(img, part, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), 1, cv2.LINE_AA)
        y += 4
    return img


class RobotSeason:
    """Head-camera geometry of one SharpaDex season, computed once."""

    def __init__(self, conv_dir: Path):
        from .sources import sharpadex as SD

        calib = self.calib_dir(conv_dir)
        if calib is None:
            raise FileNotFoundError(f"no head-camera calibration for {conv_dir}")
        self.K, self.R, self.t = SD.head_camera(calib, conv_dir)

    @staticmethod
    def calib_dir(conv_dir: Path) -> Path | None:
        """SIMDEX_WORK/data/sharpadex_calib/TASK/SEASON for a season converted into
        SIMDEX_WORK/cache/sharpadex_simdex/TASK/SEASON (scripts/fetch_sharpadex_calibration.py), if present."""
        from . import paths

        root = paths.maybe("SIMDEX_WORK")
        if root is None:
            return None
        try:
            season = Path(conv_dir).resolve().relative_to((root / "cache" / "sharpadex_simdex").resolve())
        except ValueError:
            return None
        d = root / "data" / "sharpadex_calib" / season
        return d if d.is_dir() else None


def robot_clip(path: Path, t: int, geo: RobotSeason, frames=None) -> tuple[list[np.ndarray], dict]:
    """Frames t..t+30 of the robot's head camera (BGR), the first one with the hand tracks."""
    ep = _load(path)
    idx = list(range(t, min(t + D.H + 1, ep["wrist_pos"].shape[0]))) if frames is None else list(frames)
    imgs = read_frames(ep["meta"]["video"], idx)
    out = [imgs[i] for i in idx]
    out[0] = sharpadex_track_image(ep, t, geo.K, geo.R, geo.t, width=out[0].shape[1], img=out[0])
    return out, ep["meta"]


def human_clip(path: Path, t: int, mirrored: bool, frames=None) -> tuple[list[np.ndarray], dict]:
    """Frames t..t+30 of an EgoDex episode (BGR), the first one with the hand tracks; flipped if mirrored."""
    ep = _load(path)
    T = ep["wrist_pos"].shape[0]
    idx = list(range(t, min(t + D.H + 1, T))) if frames is None else [min(i, T - 1) for i in frames]
    imgs = read_frames(ep["meta"]["video"], sorted(set(idx)))
    out = [imgs[i] for i in idx]
    out[0] = egodex_track_image(ep, t, img=out[0])
    if mirrored:
        out = [cv2.flip(x, 1) for x in out]
    return out, ep["meta"]


def _row(tiles: list[np.ndarray], panel: np.ndarray, width: int) -> np.ndarray:
    row = np.concatenate([panel] + [_fit(x) for x in tiles], axis=1)
    if row.shape[1] < width:
        row = np.concatenate([row, np.full((TILE_H, width - row.shape[1], 3), BG, np.uint8)], axis=1)
    return row


def pick_anchors(display_json: Path, seed: int) -> list[dict]:
    """One random episode per task and one random anchor frame in it."""
    from .mine import display_files

    files = display_files(display_json)
    by_task: dict[str, list[Path]] = {}
    for f in files:
        by_task.setdefault(f.parent.parent.name, []).append(f)
    rng = np.random.default_rng(seed)
    out = []
    for task in sorted(by_task):
        f = by_task[task][int(rng.integers(len(by_task[task])))]
        r = process_episode(f, PoolConfig(mirror=False, require_both_hands=False), human=False)
        ok = np.nonzero(window_hands(r["valid"]).any(1))[0]
        out.append({"task": task, "path": f, "t": int(rng.choice(ok))})
    return out


NAMES = {"wr": "wrist path", "ft": "fingertips", "tr": "speed", "rot": "turn speed", "amt": "how far", "lang": "language"}


def _ranks_text(row, components) -> str:
    return f"ranks (of {row['n_cand']:,}): " + ", ".join(f"{NAMES[c]} {row['r_' + c]}" for c in components)


def _moves_text(row) -> str:
    def cm(k):
        v = row.get(k)
        return "-" if v is None or v != v else f"{100 * v:.0f}"
    return (f"wrist moves L {cm('path_L')} / R {cm('path_R')} cm in 1 s "
            f"(robot L {cm('anchor_path_L')} / R {cm('anchor_path_R')})")


STRIP = 24     # height of the name strip above each tile of a result video


def _write_video(clips: list[list[np.ndarray]], out: Path, fps: int = 15, loops: int = 2,
                 labels: list[str] | None = None):
    """2x2 grid (robot first), each clip letterboxed into 480x270 under a strip with its label (the
    label is never drawn on the picture itself), written as H.264."""
    from .viz import write_mp4

    W, H = 480, 270

    def box(img):
        s = min(W / img.shape[1], H / img.shape[0])
        r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        canvas = np.full((H, W, 3), BG, np.uint8)
        y0, x0 = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
        canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
        return canvas

    def strip(text):
        img = np.full((STRIP, W, 3), (12, 12, 12), np.uint8)
        if text:
            cv2.putText(img, text, (6, STRIP - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        return img

    n = max(len(c) for c in clips)
    clips = (clips + [[np.full((H, W, 3), BG, np.uint8)]] * 4)[:4]
    heads = [strip(t) for t in ((labels or []) + [""] * 4)[:4]]
    frames = []
    for k in range(n):
        tiles = [np.concatenate([hd, box(c[min(k, len(c) - 1)])], 0) for c, hd in zip(clips, heads)]
        frames.append(np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0))
    write_mp4([f for _ in range(loops) for f in frames], out, fps=fps)


def side_by_side(pool, display_json: Path, out_dir: Path, seed: int = 0, top: int = 3, video: bool = False,
                 rcfg=None, flow=None) -> list[dict]:
    from .mine import mine

    out_dir.mkdir(parents=True, exist_ok=True)
    picks = pick_anchors(display_json, seed)
    geos: dict[Path, RobotSeason] = {}
    summary, overview = [], []
    for n, pk in enumerate(picks):
        a = episode_anchors(pk["path"], AnchorConfig(), frames=[pk["t"]])[0]
        per_anchor, _, timings = mine(pool, [a], rcfg, flow=flow)
        stage_s = {k: timings[f"stage{k}_s"]["total"] for k in (1, 2, 3) if f"stage{k}_s" in timings}
        best = per_anchor.sort_values("rank").head(top).to_dict("records")
        season = pk["path"].parent
        geos.setdefault(season, RobotSeason(season))
        width = PANEL_W + len(OFFSETS) * int(TILE_H * 16 / 9)
        frames = [pk["t"] + o for o in OFFSETS]
        rimgs, rmeta = robot_clip(pk["path"], pk["t"], geos[season], frames)
        rows = [_row([_tag(x, f"t+{o}") for x, o in zip(rimgs, OFFSETS)], _panel([
            (f"ROBOT  {pk['task']}", 0.5),
            (f"episode {rmeta['sharpadex']['episode_index']}, frame {pk['t']}, hands {''.join('LR'[h] for h in range(2) if a.hands[h])}", 0.45),
            (a.meta["text"], 0.45),
            ("CPU time: " + ", ".join(f"Stage {'I' * k} {v:.2f} s" for k, v in stage_s.items()), 0.4)]), width)]
        hum_clips = []
        over_h = []
        for b in best:
            e = pool.episodes[int(np.asarray(pool.sample_episode)[b["sample"]])]
            himgs, hmeta = human_clip(Path(e["path"]), b["human_t"], b["mirrored"], [b["human_t"] + o for o in OFFSETS])
            lines = [(f"#{b['rank']}  {b['human_episode']}, frame {b['human_t']}" + ("  (mirrored: video flipped)" if b["mirrored"] else ""), 0.45),
                     (_ranks_text({**b, "n_cand": timings.get("n_candidates", 0)}, (rcfg or RetrievalConfig()).components), 0.4),
                     (_moves_text(b), 0.4),
                     (f"recall: pose rank {b['r1_pose']:,}, language rank {b['r1_lang']:,} of all (cos {b['sim_lang']:.2f})", 0.4)]
            if "s_flow" in b and b["s_flow"] == b["s_flow"]:
                lines.append((f"Stage III flow similarity {b['s_flow']:.2f} (rank {b['r_flow']} of top {len(per_anchor)})", 0.4))
            lines.append((hmeta["task"], 0.4))
            rows.append(_row([_tag(x, f"t+{o}") for x, o in zip(himgs, OFFSETS)], _panel(lines), width))
            hum_clips.append((Path(e["path"]), b["human_t"], b["mirrored"]))
            over_h.append(_tag(_fit(himgs[0], 180), f"#{b['rank']} {b['human_episode']}"))
        stem = f"{n:02d}_{pk['task']}"
        over = np.concatenate([_tag(_fit(rimgs[0], 180), pk["task"][:26])] + over_h, axis=1)
        overview.append(over)
        cv2.imwrite(str(out_dir / f"{stem}.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
        if video:
            clips = [robot_clip(pk["path"], pk["t"], geos[season])[0]]
            clips += [human_clip(p, t, m)[0] for p, t, m in hum_clips]
            _write_video(clips, out_dir / f"{stem}.mp4")
        summary.append({"task": pk["task"], "anchor_id": a.meta["anchor_id"], "anchor_text": a.meta["text"],
                        "figure": f"{stem}.jpg", "stage_s": {f"stage{k}": round(v, 3) for k, v in stage_s.items()},
                        "top": [{k: (v if not isinstance(v, (np.integer, np.floating)) else v.item()) for k, v in b.items()
                                 if k in ("rank", "human_episode", "human_t", "mirrored", "r_wr", "r_ft", "r_tr", "r_rot",
                                          "r_amt", "r_lang", "r1_pose", "r1_lang", "sim_lang", "s_flow", "r_flow", "path_L", "path_R")}
                                for b in best]})
    from dataclasses import asdict

    if overview:
        w = max(o.shape[1] for o in overview)
        pad = [np.concatenate([o, np.full((o.shape[0], w - o.shape[1], 3), BG, np.uint8)], 1) if o.shape[1] < w else o
               for o in overview]
        cv2.imwrite(str(out_dir / "overview.jpg"), np.concatenate(pad, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])

    (out_dir / "side_by_side.json").write_text(json.dumps({"seed": seed, "display": str(display_json), "pool": str(pool.path),
                                                          "retrieval_config": asdict(rcfg or RetrievalConfig()),
                                                          "anchors": summary}, indent=1))
    return summary
