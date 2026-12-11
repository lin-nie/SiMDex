"""SharpaDex v1.0 -> SiMDex format v0.1, one file per episode.

Reads the numbers of the LeRobot v3.0 export of a season; no video is decoded.

- Wrist: `observation.state.tcp_pose`, the pose of `{left,right}_hand_base_link` in the robot
  base `root_link` (+X forward, +Y left, +Z up) as [x, y, z, rotation vector]; left 0:6, right
  6:12. Its local axes are +Z wrist -> fingers, +X palm side, +Y little-finger side (left) or
  thumb side (right), so the canonical wrist frame (+x to the middle knuckle, +z out of the
  palm, +y = z x x) is x = TCP Z, y = -TCP Y, z = TCP X for both hands (D1).
- Fingertips: forward kinematics of the public Sharpa Wave hand URDF (22 joints per hand,
  `observation.state[7:29]` left and `[36:58]` right, radians) from the hand's root link
  `*_hand_C_MC`, which is `hand_base_link` (D9: the fingertips drawn into the head and wrist
  cameras with the published calibration land on the fingers; with the flange, 29.5 mm
  behind, they overshoot).
- Language: per frame, the sub-task text without its "| Skill: ..." tag; frames outside a
  sub-task get the Instruction part of the task text (D10).

The URDF is downloaded once from a fixed commit and checked against its SHA-256.

    python -m simdex.sources.sharpadex [--src SHARPADEX_DIR] [--out DIR] [--workers 16] [--season TASK/SEASON ...]
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .. import paths
from ..urdf import URDF

FINGERS_URDF = ("thumb", "index", "middle", "ring", "pinky")           # dataset "little" = URDF "pinky"
HAND_JOINT_SUFFIXES = (
    "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
    "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
    "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
    "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
)
HAND_SLICES = {"left": slice(7, 29), "right": slice(36, 58)}
TCP_SLICES = {"left": slice(0, 6), "right": slice(6, 12)}
HANDS = ("left", "right")

# D1. Columns: the canonical wrist x, y, z axes in TCP (hand_base_link) coordinates.
C_TCP = np.array([[0.0, 0.0, 1.0],
                  [0.0, -1.0, 0.0],
                  [1.0, 0.0, 0.0]])

WAVE_URDF_REPO = "sharpa-robotics/sharpa-urdf-usd-xml"
WAVE_URDF_COMMIT = "0d19cac602f46456b819e4b6a2c09a74982c9a3e"     # the version the dataset card names
WAVE_URDF_SHA256 = {
    "left": "4cf9fcf07a4545b538995c6c17aaf1a5768e61541b11b1cc385026da3626bad8",
    "right": "7a9ab7f824482d23765b2da40b7e96fc605e7e70eda4615a5ca51fea88afb845",
}
DATASET = "Sharpa-Robotics/SharpaDex-v1.0"
LICENSE = "CC BY-NC 4.0; SharpaDex v1.0 by Sharpa Robotics (huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0)"
COLUMNS = ["episode_index", "frame_index", "timestamp", "observation.state", "observation.state.tcp_pose",
           "subtask_index", "task_index"]

_SKILL = re.compile(r"\s*\|\s*Skill:.*$", flags=re.IGNORECASE)
_INSTRUCTION = re.compile(r"Instruction:\s*(.*?)\s*(?:\|\s*(?:Scene|Success|Task):|$)", flags=re.IGNORECASE | re.DOTALL)


def wave_urdf(side: str) -> Path:
    """Local copy of `{side}_sharpa_wave.urdf` at the fixed commit (downloaded once, SHA-256 checked)."""
    d = paths.maybe("SIMDEX_WORK")
    d = (d / "cache" if d else Path.home() / ".cache" / "simdex") / "wave_urdf" / WAVE_URDF_COMMIT[:12]
    f = d / f"{side}_sharpa_wave.urdf"
    if not f.exists():
        import requests

        url = (f"https://raw.githubusercontent.com/{WAVE_URDF_REPO}/{WAVE_URDF_COMMIT}/wave_01/"
               f"{side}_sharpa_wave/{side}_sharpa_wave.urdf")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        digest = hashlib.sha256(r.content).hexdigest()
        if digest != WAVE_URDF_SHA256[side]:
            raise IOError(f"{url}: SHA-256 {digest} differs from the pinned {WAVE_URDF_SHA256[side]}")
        d.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    return f


class WaveHands:
    """Fingertips of both Wave hands in their hand_base_link frames."""

    def __init__(self):
        self.urdf = {s: URDF.load(wave_urdf(s)) for s in HANDS}
        for s in HANDS:
            if self.urdf[s].root != f"{s}_hand_C_MC":
                raise ValueError(f"unexpected root link {self.urdf[s].root}")

    def fingertips(self, side: str, q: np.ndarray) -> np.ndarray:
        """q (N, 22) in dataset order -> fingertip positions (N, 5, 3) in hand_base_link."""
        names = [f"{side}_{s}" for s in HAND_JOINT_SUFFIXES]
        links = [f"{side}_{f}_fingertip" for f in FINGERS_URDF]
        return self.urdf[side].fk(q, names, links)[:, :, :3, 3]


def instruction(task: str) -> str:
    """The Instruction part of 'Task: ... | Instruction: ... | Scene: ... | Success: ...' (else the text)."""
    m = _INSTRUCTION.search(task)
    return " ".join((m.group(1) if m and m.group(1).strip() else task).split())


def clean_subtask(text: str) -> str:
    return " ".join(_SKILL.sub("", text).split())


def segments_from_labels(labels: np.ndarray, texts: dict[int, str], task_text_ids: set[int]) -> list[dict]:
    """Maximal runs of one sub-task label -> [{start, end (exclusive), text}], skipping task-level labels."""
    out = []
    if labels.size == 0:
        return out
    change = np.nonzero(np.diff(labels))[0] + 1
    starts = np.r_[0, change]
    ends = np.r_[change, labels.size]
    for s, e in zip(starts, ends):
        k = int(labels[s])
        if k in task_text_ids or k not in texts:
            continue
        out.append({"start": int(s), "end": int(e), "text": clean_subtask(texts[k])})
    return out


@dataclass
class Season:
    root: Path              # <SHARPADEX_DIR>/<task>/<season>
    export: str = "lerobot_v3.0"

    @property
    def task_dir(self) -> str:
        return self.root.parent.name

    @property
    def name(self) -> str:
        return self.root.name

    def meta_dir(self) -> Path:
        return self.root / self.export / "meta"

    def episodes(self):
        import pandas as pd

        files = sorted((self.meta_dir() / "episodes").rglob("*.parquet"))
        cols = ["episode_index", "length", "data/chunk_index", "data/file_index", "dataset_from_index",
                "dataset_to_index"]
        return pd.concat([pd.read_parquet(f, columns=cols) for f in files]).sort_values("episode_index")

    def texts(self) -> tuple[dict[int, str], dict[int, str]]:
        import pandas as pd

        tasks = pd.read_parquet(self.meta_dir() / "tasks.parquet")
        if "task_index" not in tasks.columns:
            tasks = tasks.reset_index()
        subtasks = pd.read_parquet(self.meta_dir() / "subtasks.parquet")
        if "subtask_index" not in subtasks.columns:
            subtasks = subtasks.reset_index()
        return (dict(zip(tasks["task_index"].astype(int), tasks["task"].astype(str))),
                dict(zip(subtasks["subtask_index"].astype(int), subtasks["subtask"].astype(str))))

    def video(self, episode_index: int, camera: str = "head_left") -> Path:
        """Per-episode video of the LeRobot v2.1 export (downloaded only for the episodes we show)."""
        return (self.root / "lerobot_v2.1" / "videos" / f"chunk-{episode_index // 1000:03d}" /
                f"observation.images.{camera}" / f"episode_{episode_index:06d}.mp4")


def convert_season(season_dir: Path, out_dir: Path, hands: WaveHands | None = None) -> dict:
    """Convert every episode of one season; returns a small report."""
    import pyarrow.parquet as pq

    season = Season(Path(season_dir))
    hands = hands or WaveHands()
    eps = season.episodes()
    tasks, subtasks = season.texts()
    task_texts = set(tasks.values())
    task_text_ids = {k for k, v in subtasks.items() if v in task_texts}
    info = json.loads((season.meta_dir() / "info.json").read_text())
    fps = float(info["fps"])
    report = {"season": f"{season.task_dir}/{season.name}", "episodes": 0, "frames": 0, "written": 0,
              "issues": []}
    data_files = {}
    for (chunk, file), _ in eps.groupby(["data/chunk_index", "data/file_index"]):
        rel = info["data_path"].format(chunk_index=int(chunk), file_index=int(file))
        data_files[(int(chunk), int(file))] = season.root / season.export / rel
    for key, path in data_files.items():
        table = pq.read_table(path, columns=COLUMNS).to_pandas()
        for ep_index, df in table.groupby("episode_index", sort=True):
            row = eps[eps["episode_index"] == ep_index]
            if row.empty:
                report["issues"].append(f"episode {ep_index}: not in meta/episodes")
                continue
            df = df.sort_values("frame_index")
            T = len(df)
            report["episodes"] += 1
            report["frames"] += T
            if T != int(row["length"].iloc[0]) or not (np.diff(df["frame_index"].to_numpy()) == 1).all():
                report["issues"].append(f"episode {ep_index}: {T} rows vs length {int(row['length'].iloc[0])} "
                                        "or frame_index not consecutive")
            state = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
            tcp = np.stack(df["observation.state.tcp_pose"].to_numpy()).astype(np.float64)
            wrist_pos = np.zeros((T, 2, 3))
            wrist_rot = np.zeros((T, 2, 3, 3))
            tips = np.zeros((T, 2, 5, 3))
            valid = np.zeros((T, 2), bool)
            for h, side in enumerate(HANDS):
                pose = tcp[:, TCP_SLICES[side]]
                q = state[:, HAND_SLICES[side]]
                ok = np.isfinite(pose).all(1) & np.isfinite(q).all(1)
                valid[:, h] = ok
                pose = np.where(ok[:, None], pose, 0.0)
                q = np.where(ok[:, None], q, 0.0)
                R_tcp = Rotation.from_rotvec(pose[:, 3:]).as_matrix()
                wrist_pos[:, h] = pose[:, :3]
                wrist_rot[:, h] = R_tcp @ C_TCP
                tips[:, h] = pose[:, None, :3] + np.einsum("tij,tfj->tfi", R_tcp, hands.fingertips(side, q))
            task_index = int(df["task_index"].iloc[0])
            task_full = tasks.get(task_index, "")
            labels = df["subtask_index"].to_numpy().astype(int)
            meta = {
                "format": "simdex-format/0.1",
                "episode_id": f"{season.task_dir}/{season.name}/{int(ep_index):06d}",
                "task": instruction(task_full),
                "fps": fps,
                "source": "SharpaDex v1.0",
                "embodiment": "Sharpa Wave hands on two 7-DoF arms",
                "segments": segments_from_labels(labels, subtasks, task_text_ids),
                "video": str(season.video(int(ep_index)).resolve()),   # a relative path would be read from the file's folder
                "license": LICENSE,
                "sharpadex": {"task_dir": season.task_dir, "season": season.name, "episode_index": int(ep_index),
                              "task_text": task_full, "export": season.export, "dataset": DATASET},
            }
            out = Path(out_dir) / season.task_dir / season.name / f"episode_{int(ep_index):06d}.simdex.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, wrist_pos=wrist_pos.astype(np.float32), wrist_rot=wrist_rot.astype(np.float32),
                                fingertips=tips.astype(np.float32), valid=valid,
                                meta_json=np.array(json.dumps(meta)))
            report["written"] += 1
    return report


def head_camera(calib_season: Path, converted_season: Path, camera: str = "head_left", max_episodes: int = 5):
    """Intrinsics K and the fixed root -> camera pose (R, t) of a head camera.

    From the published camera-frame TCP poses (calibration supplement, `camera_tcp/`) and the
    root-frame TCP poses of our converted files: R = R_cam_tcp R_root_tcp^T, t = o_cam - R o_root,
    rotation-averaged and median over frames. Both hands give the same pose to 0.02 deg and it
    does not move within a season (the head is fixed), so one pose per season is enough.
    """
    calib = json.loads((Path(calib_season) / "lerobot_v3.0" / "meta" / "camera_calibration.json").read_text())
    K = np.array(calib["calibrations"][0]["cameras"][camera]["camera_matrix"], dtype=np.float64)
    Rs, ts = [], []
    for f in sorted(Path(converted_season).glob("episode_*.simdex.npz"))[:max_episodes]:
        ep = int(f.name.split("_")[1].split(".")[0])
        c = np.load(Path(calib_season) / "camera_tcp" / f"episode_{ep:06d}.npz")
        z = np.load(f)
        ok = c[f"{camera}_valid"] & z["valid"][:, 0]
        if not ok.any():
            continue
        R_rt = z["wrist_rot"][ok, 0].astype(np.float64) @ C_TCP.T
        pc = c[f"left_arm_tcp_in_{camera}_camera"][ok].astype(np.float64)
        R = Rotation.from_rotvec(pc[:, 3:]).as_matrix() @ np.transpose(R_rt, (0, 2, 1))
        Rs.append(R)
        ts.append(pc[:, :3] - np.einsum("tij,tj->ti", R, z["wrist_pos"][ok, 0].astype(np.float64)))
    if not Rs:
        raise ValueError(f"no valid camera-frame TCP poses in {calib_season}")
    R = Rotation.from_matrix(np.concatenate(Rs)).mean().as_matrix()
    return K, R, np.median(np.concatenate(ts), axis=0)


def _convert(args):
    season_dir, out_dir = args
    try:
        return convert_season(season_dir, out_dir)
    except Exception as exc:  # noqa: BLE001 - report and continue
        return {"season": str(season_dir), "error": repr(exc)}


def find_seasons(src: Path, export: str = "lerobot_v3.0") -> list[Path]:
    return sorted(p.parents[2] for p in src.glob(f"*/*/{export}/meta/info.json"))   # <task>/<season>


def main(argv=None) -> int:
    import argparse
    from ..workers import process_pool

    ap = argparse.ArgumentParser(description="SharpaDex v1.0 -> SiMDex format v0.1")
    ap.add_argument("--src", type=Path, default=None, help="default: SHARPADEX_DIR")
    ap.add_argument("--out", type=Path, default=None, help="default: SIMDEX_WORK/cache/sharpadex_simdex")
    ap.add_argument("--season", nargs="*", default=None, metavar="TASK/SEASON", help="default: all seasons found")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    src = Path(args.src or paths.get("SHARPADEX_DIR"))
    out = Path(args.out or paths.work("cache", "sharpadex_simdex"))
    seasons = [src / s for s in args.season] if args.season else find_seasons(src)
    for s in HANDS:
        wave_urdf(s)                        # download once, before the workers start
    t0 = time.time()
    with process_pool(args.workers) as ex:
        reports = list(ex.map(_convert, [(s, out) for s in seasons]))
    summary = {
        "source": str(src), "out": str(out), "seconds": round(time.time() - t0, 1), "seasons": len(seasons),
        "episodes": sum(r.get("episodes", 0) for r in reports), "frames": sum(r.get("frames", 0) for r in reports),
        "written": sum(r.get("written", 0) for r in reports),
        "errors": [r for r in reports if "error" in r],
        "issues": [f"{r['season']}: {i}" for r in reports for i in r.get("issues", [])],
        "urdf": {"repo": WAVE_URDF_REPO, "commit": WAVE_URDF_COMMIT},
    }
    out.mkdir(parents=True, exist_ok=True)
    name = "conversion_report.json" if not args.season else f"conversion_report_{int(time.time())}.json"
    (out / name).write_text(json.dumps(summary, indent=1))
    print(f"wrote {summary['written']} episodes ({summary['frames']:,} frames) of {len(seasons)} seasons into {out} "
          f"in {summary['seconds']} s; {len(summary['errors'])} season errors, {len(summary['issues'])} issues")
    for e in summary["errors"][:10]:
        print("  error:", e)
    for i in summary["issues"][:10]:
        print("  issue:", i)
    return 0 if not summary["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
