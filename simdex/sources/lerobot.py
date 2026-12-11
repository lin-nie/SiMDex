"""LeRobot dataset + URDF -> SiMDex format v0.1, one file per episode (the generic converter).

A small JSON spec says how the dataset's columns map to the robot description:

    {
      "name": "my_robot",                     # episode ids are "<name>/episode_000123"
      "source": "My dataset", "embodiment": "My arms and hands", "license": "...",
      "episode_filter": {"robot_type": "h1"}, # optional: keep episodes whose meta record matches
      "text": {"task_field": "description"},  # optional: the episode's text from this field of its task
                                              #   record ({"episode_field": ...} for the episode record);
                                              #   default and fallback: the LeRobot task text
      "video_key": "observation.images.top",  # optional: per-episode video (LeRobot v2.x layout)
      "urdf": {"body": "robot.urdf",          # paths relative to the spec file, or
               "left_hand": {"url": "https://...", "sha256": "..."}},   # downloaded once and checked
      "base_link": "pelvis",                  # fixed frame for wrists from forward kinematics
                                              #   (default: the root of urdf "body")
      "joints": [                             # data column -> URDF joints, element by element
        {"column": "observation.state", "names": ["l_shoulder", null, ...],   # null = not used
         "scale": 1.0, "offset": 0.0}         # joint = scale * value + offset (numbers or lists)
      ],
      "hands": {
        "left": {
          "wrist": {"urdf": "body", "link": "l_hand_base"},          # forward kinematics, or
          #        {"column": "observation.tcp", "start": 0, "rotation": "rotvec"}  (a pose column:
          #        x, y, z then rotvec (3) | quat_xyzw | quat_wxyz (4) | matrix (9, row-major))
          "fingers": {"urdf": "left_hand", "wrist_link": "l_hand_base",
                      "tips": ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "little_tip"]},
          "axes": "auto"                       # or a 3x3 matrix whose columns are the canonical
        },                                     #   wrist x, y, z axes in wrist-link coordinates
        "right": {...}
      }
    }

"auto" axes come from `simdex.urdf.estimate_wrist_axes` (all joints at 0 must be an open hand);
`--suggest-axes` prints them with a palm-side check. A hand is valid in a frame when every value it
uses is finite. The report counts, per hand, the frames with a joint outside its URDF limits (by more
than 0.05), which flags a wrong scale, offset or hand order.

One command downloads what is needed, converts and checks (`simdex convert lerobot` runs this module):

    simdex convert lerobot --dataset OWNER/NAME --spec SPEC --list          # the episodes, by task
    simdex convert lerobot --dataset OWNER/NAME --spec SPEC --out DIR --episodes 3 7 ...
    simdex convert lerobot --spec SPEC --suggest-axes

--dataset: a local dataset folder, a dataset on the Hugging Face Hub (OWNER/NAME), or a folder inside
one (OWNER/NAME/SUBFOLDER); from the Hub, only meta/ and the files of the episodes to convert are
downloaded, and the episodes must be named (--episodes; --all for every one). --spec: a spec file, or the name of one shipped with simdex (configs/lerobot/:
sharpadex_wave, humanoid_everyday_h1, unitree_g1_wbt_inspire, unitree_g1_wbt_brainco). Every file written is then
checked as tools/simdex_check.py does.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .. import paths
from ..urdf import URDF, estimate_wrist_axes

HANDS = ("left", "right")
LIMIT_SLACK = 0.05


# ---------------------------------------------------------------- spec and URDFs

def fetch(entry, spec_dir: Path) -> Path:
    """A URDF given as a path (relative to the spec) or as {"url", "sha256"} (downloaded once)."""
    if isinstance(entry, str):
        p = Path(entry)
        return p if p.is_absolute() else (spec_dir / p)
    url, sha = entry["url"], entry["sha256"]
    root = paths.maybe("SIMDEX_WORK")
    d = (root / "cache" if root else Path.home() / ".cache" / "simdex") / "urdf" / sha[:16]
    f = d / url.rsplit("/", 1)[-1]
    if not f.exists():
        import requests

        r = requests.get(url, timeout=60)
        r.raise_for_status()
        digest = hashlib.sha256(r.content).hexdigest()
        if digest != sha:
            raise IOError(f"{url}: SHA-256 {digest} differs from the spec's {sha}")
        d.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    return f


@dataclass
class Spec:
    raw: dict
    dir: Path

    @classmethod
    def load(cls, path: str | Path) -> "Spec":
        """A spec file, or the name of a spec shipped with simdex (bundled_specs())."""
        p = Path(path)
        if not p.exists() and p.suffix != ".json" and len(p.parts) == 1:
            try:
                p = paths.bundled("configs", f"lerobot/{p.name}.json")
            except FileNotFoundError:
                raise FileNotFoundError(f"{path}: no such spec file, nor a bundled spec "
                                        f"({', '.join(bundled_specs())})") from None
        return cls(json.loads(p.read_text()), p.parent)

    def __getitem__(self, k):
        return self.raw[k]

    def get(self, k, default=None):
        return self.raw.get(k, default)

    def urdfs(self) -> dict[str, URDF]:
        return {k: URDF.load(fetch(v, self.dir)) for k, v in self.raw.get("urdf", {}).items()}

    def columns(self) -> list[str]:
        cols = {j["column"] for j in self.raw.get("joints", [])}
        for h in self.raw["hands"].values():
            if "column" in h["wrist"]:
                cols.add(h["wrist"]["column"])
        return sorted(cols)


def joint_values(spec: Spec, cols: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """URDF joint name -> values (T,) from the data columns."""
    out = {}
    for j in spec.get("joints", []):
        X = cols[j["column"]]
        names = j["names"]
        if X.shape[1] < len(names):
            raise ValueError(f"column {j['column']} has {X.shape[1]} values, the spec names {len(names)}")
        scale = np.broadcast_to(np.asarray(j.get("scale", 1.0), float), (len(names),))
        offset = np.broadcast_to(np.asarray(j.get("offset", 0.0), float), (len(names),))
        for i, n in enumerate(names):
            if n is not None:
                out[n] = scale[i] * X[:, i] + offset[i]
    return out


def pose_from_column(X: np.ndarray, start: int, rotation: str) -> tuple[np.ndarray, np.ndarray]:
    """(T, 3) positions and (T, 3, 3) rotations from a pose column."""
    n = {"rotvec": 3, "quat_xyzw": 4, "quat_wxyz": 4, "matrix": 9}[rotation]
    P = X[:, start:start + 3]
    r = X[:, start + 3:start + 3 + n]
    ok = np.isfinite(r).all(1)
    r = np.where(ok[:, None], r, {"rotvec": 0.0, "matrix": 0.0}.get(rotation, 1.0))
    if rotation == "rotvec":
        R = Rotation.from_rotvec(r).as_matrix()
    elif rotation == "quat_xyzw":
        R = Rotation.from_quat(r).as_matrix()
    elif rotation == "quat_wxyz":
        R = Rotation.from_quat(r[:, [1, 2, 3, 0]]).as_matrix()
    else:
        R = np.where(ok[:, None, None], r.reshape(-1, 3, 3), np.eye(3))
    R[~ok] = np.nan
    return P, R


class Converter:
    def __init__(self, spec: Spec):
        self.spec = spec
        self.urdf = spec.urdfs()
        self.axes, self.axes_report = {}, {}
        for side in HANDS:
            h = spec["hands"].get(side)
            if h is None:
                continue
            fu = self.urdf[h["fingers"]["urdf"]]
            if len(h["fingers"]["tips"]) != 5:
                raise ValueError(f"{side}: need five fingertip links (thumb, index, middle, ring, little)")
            if h.get("axes", "auto") == "auto":
                C, rep = estimate_wrist_axes(fu, h["fingers"]["wrist_link"], h["fingers"]["tips"], side)
                self.axes[side], self.axes_report[side] = C, rep
            else:
                C = np.asarray(h["axes"], float)
                if C.shape != (3, 3) or not np.allclose(C.T @ C, np.eye(3), atol=1e-6) or np.linalg.det(C) < 0:
                    raise ValueError(f"{side}: axes must be a 3x3 rotation matrix")
                self.axes[side] = C

    def hand(self, side: str, q: dict[str, np.ndarray], cols: dict[str, np.ndarray], T: int):
        """Wrist position (T, 3), canonical rotation (T, 3, 3), fingertips (T, 5, 3), valid (T,), out-of-limit (T,)."""
        h = self.spec["hands"][side]
        w = h["wrist"]
        used = []
        if "column" in w:
            P, R = pose_from_column(cols[w["column"]], int(w.get("start", 0)), w.get("rotation", "rotvec"))
        else:
            u = self.urdf[w["urdf"]]
            names = [n for n in q if n in u.by_name]
            used += [(u, n) for n in names]
            base = self.spec.get("base_link") or u.root
            M = u.relative(np.stack([q[n] for n in names], 1) if names else np.zeros((T, 0)), names, base, [w["link"]])
            P, R = M[:, 0, :3, 3], M[:, 0, :3, :3]
        f = h["fingers"]
        u = self.urdf[f["urdf"]]
        names = [n for n in q if n in u.by_name]
        used += [(u, n) for n in names]
        Q = np.stack([q[n] for n in names], 1) if names else np.zeros((T, 0))
        tips = u.relative(Q, names, f["wrist_link"], f["tips"])[:, :, :3, 3]          # (T, 5, 3) in the wrist link
        tips_world = P[:, None, :] + np.einsum("tij,tfj->tfi", R, tips)
        Rc = R @ self.axes[side]
        valid = np.isfinite(P).all(1) & np.isfinite(Rc).all((1, 2)) & np.isfinite(tips_world).all((1, 2))
        out = np.zeros(T, bool)
        for uu, n in used:
            j = uu.by_name[n]
            if j.type != "continuous":
                v = q[n]
                out |= np.isfinite(v) & ((v < j.lower - LIMIT_SLACK) | (v > j.upper + LIMIT_SLACK))
        return P, Rc, tips_world, valid, out

    def episode(self, frames: dict[str, np.ndarray], T: int):
        q = joint_values(self.spec, frames)
        wp, wr = np.zeros((T, 2, 3)), np.tile(np.eye(3), (T, 2, 1, 1))
        ft, va = np.zeros((T, 2, 5, 3)), np.zeros((T, 2), bool)
        stats = {}
        for k, side in enumerate(HANDS):
            if side not in self.spec["hands"]:
                stats[side] = {"valid": 0, "out_of_limits": 0}
                continue
            P, R, tips, ok, out = self.hand(side, q, frames, T)
            wp[ok, k], wr[ok, k], ft[ok, k], va[:, k] = P[ok], R[ok], tips[ok], ok
            stats[side] = {"valid": int(ok.sum()), "out_of_limits": int((out & ok).sum())}
        return wp, wr, ft, va, stats


# ---------------------------------------------------------------- LeRobot datasets

class LeRobotDataset:
    """Episodes and frames of a local LeRobot dataset, layout v2.x (one parquet per episode) or v3.0."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.version = str(self.info.get("codebase_version", "v2.0")).lstrip("v")
        self.fps = float(self.info["fps"])

    def tasks(self) -> dict[int, dict]:
        """task_index -> task record (with at least "task", the LeRobot task text)."""
        m = self.root / "meta"
        if (m / "tasks.jsonl").exists():
            rows = [json.loads(l) for l in (m / "tasks.jsonl").read_text().splitlines() if l.strip()]
            return {int(r["task_index"]): r for r in rows}
        import pandas as pd

        t = pd.read_parquet(m / "tasks.parquet")
        if "task" not in t.columns or "task_index" not in t.columns:     # the task text is often the index
            t = t.reset_index()
            if "task" not in t.columns:
                t = t.rename(columns={"index": "task"})
        return {int(r["task_index"]): r for r in t.to_dict("records")}

    def episodes(self) -> list[dict]:
        m = self.root / "meta"
        if (m / "episodes.jsonl").exists():
            return [json.loads(l) for l in (m / "episodes.jsonl").read_text().splitlines() if l.strip()]
        import pandas as pd

        files = sorted((m / "episodes").rglob("*.parquet"))
        df = pd.concat([pd.read_parquet(f) for f in files]).sort_values("episode_index")
        return [{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()} for r in df.to_dict("records")]

    def data_file(self, ep: dict) -> Path:
        if self.version.startswith("3"):
            return self.root / self.info["data_path"].format(chunk_index=int(ep["data/chunk_index"]),
                                                             file_index=int(ep["data/file_index"]))
        i = int(ep["episode_index"])
        return self.root / self.info["data_path"].format(episode_chunk=i // int(self.info.get("chunks_size", 1000)),
                                                         episode_index=i)

    def video_file(self, ep: dict, key: str) -> Path | None:
        """The episode's own video file (v2.x layout); None for v3.0 files that hold several episodes."""
        if self.version.startswith("3") or not self.info.get("video_path"):
            return None
        i = int(ep["episode_index"])
        return self.root / self.info["video_path"].format(
            episode_chunk=i // int(self.info.get("chunks_size", 1000)), video_key=key, episode_index=i)

    def frames(self, ep: dict, columns: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
        import pyarrow.parquet as pq

        f = self.data_file(ep)
        have = pq.ParquetFile(f).schema_arrow.names
        extra = [c for c in ("episode_index", "frame_index", "timestamp") if c in have]
        t = pq.read_table(f, columns=sorted(set(columns) | set(extra)))
        if "episode_index" in t.column_names:
            import pyarrow.compute as pc

            t = t.filter(pc.equal(t["episode_index"], int(ep["episode_index"])))
        if "frame_index" in t.column_names:
            t = t.take(np.argsort(t["frame_index"].to_numpy(), kind="stable"))
        out = {}
        for c in columns:
            v = t[c].to_numpy(zero_copy_only=False)
            out[c] = np.stack(v).astype(np.float64) if v.dtype == object else v.astype(np.float64)[:, None]
        ts = t["timestamp"].to_numpy().astype(np.float64).ravel() if "timestamp" in t.column_names else None
        return out, ts


def readable(text: str) -> str:
    """'Basic/put_bag_of_coffee_bean_into_container' -> 'put bag of coffee bean into container'."""
    text = " ".join(str(text).split())
    if text and " " not in text and ("_" in text or "/" in text):
        text = text.rsplit("/", 1)[-1].replace("_", " ").strip()
    return text


def episode_text(ep: dict, tasks: dict[int, dict], how: dict | None) -> str:
    """The episode's text: a field of its episode or task record if given and not empty, else its task text."""
    how = how or {}
    t = ep.get("tasks")
    t = t[0] if isinstance(t, (list, tuple, np.ndarray)) and len(t) else t
    rec = tasks.get(int(t)) if isinstance(t, (int, np.integer)) else None
    if rec is None and isinstance(t, str):
        rec = next((r for r in tasks.values() if r.get("task") == t), {"task": t})
    rec = rec or {}
    for value in (ep.get(how["episode_field"]) if how.get("episode_field") else None,
                  rec.get(how["task_field"]) if how.get("task_field") else None,
                  rec.get("task")):
        if isinstance(value, str) and value.strip():
            return readable(value)
    return ""


class EpisodeError(ValueError):
    """Episodes named on the command line that the dataset does not have or the spec does not keep."""


def select_episodes(ds: "LeRobotDataset", spec: Spec, episodes: list[int] | None = None) -> list[dict]:
    """The episodes the spec's episode_filter keeps; with `episodes`, the listed ones among them."""
    flt = spec.get("episode_filter") or {}
    every = ds.episodes()
    eps = [e for e in every if all(str(e.get(k)) == str(v) for k, v in flt.items())]
    if episodes is not None:
        want = set(episodes)
        eps = [e for e in eps if int(e["episode_index"]) in want]
        missing = sorted(want - {int(e["episode_index"]) for e in eps})
        if missing:
            raise EpisodeError(missing_message(missing, every, flt, spec.get("name", "")))
    return eps


def missing_message(missing: list[int], every: list[dict], flt: dict, spec_name: str) -> str:
    """Why named episodes cannot be converted, in one or two sentences."""
    by_index = {int(e["episode_index"]): e for e in every}
    absent = [i for i in missing if i not in by_index]
    parts = []
    if absent:
        idx = sorted(by_index)
        span = f"it has episodes {idx[0]}-{idx[-1]}" if idx else "it lists no episodes"
        parts.append(f"episode{'s' if len(absent) > 1 else ''} {_ranges(absent)} not in the dataset ({span})")
    others = [i for i in missing if i in by_index]
    if others:
        keeps = ", ".join(f"{k} = {v}" for k, v in flt.items())
        has = sorted({", ".join(f"{k} = {by_index[i].get(k)}" for k in flt) for i in others})
        parts.append(f"episode{'s' if len(others) > 1 else ''} {_ranges(others)} not kept by the spec {spec_name} "
                     f"(it keeps {keeps}; {'these have' if len(others) > 1 else 'this one has'} {'; '.join(has)})")
    return "; ".join(parts)


def _ranges(idx: list[int], limit: int = 8) -> str:
    """[1, 2, 3, 7] -> '1-3, 7' (the first `limit` runs, then '...')."""
    runs, start = [], None
    for k, i in enumerate(idx):
        if start is None:
            start = i
        if k + 1 == len(idx) or idx[k + 1] != i + 1:
            runs.append(f"{start}-{i}" if i > start else f"{i}")
            start = None
    return ", ".join(runs[:limit]) + (", ..." if len(runs) > limit else "")


def episode_list(ds: "LeRobotDataset", spec: Spec, name: str) -> str:
    """The episodes the spec keeps, one line per task: episode numbers, count, length and task text."""
    tasks = ds.tasks()
    groups: dict[str, list[dict]] = {}
    for e in select_episodes(ds, spec):
        groups.setdefault(episode_text(e, tasks, spec.get("text")), []).append(e)
    flt = spec.get("episode_filter") or {}
    keeps = f" ({', '.join(f'{k} = {v}' for k, v in flt.items())})" if flt else ""
    n = sum(len(g) for g in groups.values())
    lines = [f"{name}: {n:,} episodes in {len(groups):,} tasks that the spec {spec.get('name', '')} keeps{keeps}",
             "Convert some with --episodes N [N ...]. Columns: episodes, how many, mean length, task.", ""]
    for text, eps in sorted(groups.items(), key=lambda kv: int(kv[1][0]["episode_index"])):
        idx = sorted(int(e["episode_index"]) for e in eps)
        sec = [float(e["length"]) / ds.fps for e in eps if e.get("length") is not None]
        mean = f"{sum(sec) / len(sec):5.0f} s" if sec else "      "
        lines.append(f"{_ranges(idx, 3):<28} {len(idx):>5}  {mean}  {text}")
    return "\n".join(lines)


def bundled_specs() -> list[str]:
    """Names of the specs shipped with simdex (configs/lerobot/NAME.json)."""
    here = Path(__file__).resolve().parents[1]
    return sorted({f.stem for d in (here / "_configs" / "lerobot", here.parent / "configs" / "lerobot")
                   if d.is_dir() for f in d.glob("*.json")})


def is_hub_dataset(dataset: str | Path) -> bool:
    """OWNER/NAME or OWNER/NAME/SUBFOLDER that is not a local path."""
    s = str(dataset)
    return not Path(s).expanduser().exists() and s.count("/") >= 1 and not s.startswith(("/", ".", "~"))


def download_root() -> Path:
    root = paths.maybe("SIMDEX_WORK")
    return root / "data" / "lerobot" if root else Path("~/simdex_demo/lerobot").expanduser()


def hub_meta(dataset: str, local_dir: str | Path | None = None, revision: str | None = None) -> tuple[str, Path, Path]:
    """Download the meta/ folder of a LeRobot dataset on the Hub (small). Returns the repository, the local
    folder it goes to and the dataset's folder in it."""
    from huggingface_hub import snapshot_download

    owner, name, *sub = str(dataset).strip("/").split("/")
    repo, sub = f"{owner}/{name}", "/".join(sub)
    local = Path(local_dir) if local_dir else download_root() / f"{owner}--{name}"
    pre = f"{sub}/" if sub else ""
    snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=[f"{pre}meta/*"], local_dir=local)
    root = local / sub if sub else local
    if not (root / "meta" / "info.json").exists():
        raise FileNotFoundError(f"{dataset}: no meta/info.json; is it a LeRobot dataset?")
    return repo, local, root


def from_hub(dataset: str, spec: Spec, episodes: list[int] | None = None, local_dir: str | Path | None = None,
             revision: str | None = None, log=print) -> Path:
    """Download from the Hugging Face Hub what converting needs: the dataset's meta/ folder, then the
    data files (and the videos, if the spec names one) of the episodes to convert. Files already there
    are not fetched again. dataset: OWNER/NAME, or OWNER/NAME/SUBFOLDER for a dataset inside a folder
    of the repository. Returns the local dataset folder."""
    from huggingface_hub import hf_hub_download, snapshot_download

    repo, local, root = hub_meta(dataset, local_dir, revision)
    ds = LeRobotDataset(root)
    eps = select_episodes(ds, spec, episodes)
    files = {ds.data_file(e) for e in eps}
    if spec.get("video_key"):
        files |= {v for e in eps if (v := ds.video_file(e, spec["video_key"])) is not None}
    todo = sorted(str(f.relative_to(local)) for f in files if not f.exists())
    log(f"{dataset}: {len(eps)} episode{'' if len(eps) == 1 else 's'} to convert; downloading {len(todo)} of "
        f"{len(files)} files into {root}")
    if len(todo) <= 64:
        if todo:
            snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=todo, local_dir=local)
    else:                                       # many patterns make snapshot_download's filtering slow
        from concurrent.futures import ThreadPoolExecutor

        def get(f):
            try:
                hf_hub_download(repo, f, repo_type="dataset", revision=revision, local_dir=local)
                return None
            except Exception as err:            # noqa: BLE001 - a missing video is reported, not fatal
                return f"{f}: {type(err).__name__}"

        with ThreadPoolExecutor(8) as ex:
            failed = [m for m in ex.map(get, todo) if m]
        for m in failed[:10]:
            log("  not downloaded: " + m)
    return root


def check_files(files: list[str | Path]) -> dict:
    """Check converted files as tools/simdex_check.py does; a summary with the first problems."""
    from ..checker import module

    chk = module()
    reps = [chk.check_episode(Path(f)) for f in files]
    count = {}
    for r in reps:
        count[r["status"]] = count.get(r["status"], 0) + 1
    problems = [f"{r['status']} {Path(r['file']).name}: {(r['errors'] or r['warnings'])[0]}"
                for r in reps if r["errors"] or r["warnings"]]
    return {"files": len(reps), "status": count, "problems": problems[:10]}


def convert(dataset: str | Path, spec: Spec, out_dir: str | Path, episodes: list[int] | None = None) -> dict:
    ds = LeRobotDataset(dataset)
    conv = Converter(spec)
    tasks = ds.tasks()
    eps = select_episodes(ds, spec, episodes)
    report = {"dataset": str(Path(dataset).resolve()), "spec": spec.get("name"), "lerobot_version": ds.version,
              "fps": ds.fps, "episodes": 0, "frames": 0, "skipped_no_data": 0, "files": [],
              "axes": {s: np.round(C, 6).tolist() for s, C in conv.axes.items()},
              "axes_check": conv.axes_report}
    name = spec["name"]
    for ep in eps:
        f = ds.data_file(ep)
        if not f.exists():
            report["skipped_no_data"] += 1
            continue
        cols, ts = ds.frames(ep, spec.columns())
        T = next(iter(cols.values())).shape[0]
        wp, wr, ft, va, stats = conv.episode(cols, T)
        i = int(ep["episode_index"])
        meta = {"format": "simdex-format/0.1", "episode_id": f"{name}/episode_{i:06d}",
                "task": episode_text(ep, tasks, spec.get("text")), "fps": ds.fps,
                "source": spec.get("source", name), "embodiment": spec.get("embodiment", "")}
        if spec.get("license"):
            meta["license"] = spec["license"]
        if spec.get("video_key"):
            v = ds.video_file(ep, spec["video_key"])
            if v is not None and v.exists():
                meta["video"] = str(v.resolve())
        meta["lerobot"] = {"episode_index": i, "spec": name}
        arrays = {"wrist_pos": wp.astype(np.float32), "wrist_rot": wr.astype(np.float32),
                  "fingertips": ft.astype(np.float32), "valid": va, "meta_json": np.array(json.dumps(meta))}
        if ts is not None and ts.size == T and T > 1:
            if np.abs(ts - ts[0] - np.arange(T) / ds.fps).max() > 0.5 / ds.fps and (np.diff(ts) > 0).all():
                arrays["timestamps"] = ts - ts[0]
        out = Path(out_dir) / name / f"episode_{i:06d}.simdex.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays)
        report["episodes"] += 1
        report["frames"] += T
        report["files"].append({"file": str(out), "frames": T, **{f"{s}_{k}": v for s, d in stats.items()
                                                                  for k, v in d.items()}})
    return report


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="LeRobot dataset + URDF -> SiMDex format v0.1: download what is "
                                 "needed, convert, check")
    ap.add_argument("--spec", required=True,
                    help=f"a JSON spec, or the name of a bundled one ({', '.join(bundled_specs())})")
    ap.add_argument("--dataset", help="a local LeRobot dataset folder, or OWNER/NAME[/SUBFOLDER] of one on the "
                                      "Hugging Face Hub (only the files needed are downloaded)")
    ap.add_argument("--out", type=Path, help="output folder")
    ap.add_argument("--episodes", type=int, nargs="*", default=None,
                    help="episode numbers to convert: needed for a dataset on the Hub (--list shows them); for a "
                         "local folder the default is every episode the spec keeps")
    ap.add_argument("--list", action="store_true", help="list the episodes the spec keeps, by task, and exit (from "
                                                         "the Hub only the small meta/ folder is downloaded)")
    ap.add_argument("--all", action="store_true", help="Hub only: convert every episode the spec keeps (downloads "
                                                        "all of them; this can be hundreds of GB)")
    ap.add_argument("--revision", default=None, help="Hub only: branch, tag or commit of the dataset")
    ap.add_argument("--download-dir", type=Path, default=None,
                    help="Hub only: where the dataset goes (default: SIMDEX_WORK/data/lerobot or "
                         "~/simdex_demo/lerobot, then OWNER--NAME)")
    ap.add_argument("--no-check", action="store_true", help="do not check the files written")
    ap.add_argument("--suggest-axes", action="store_true", help="print the estimated wrist axes and exit")
    args = ap.parse_args(argv)
    spec = Spec.load(args.spec)
    if args.suggest_axes:
        for side in HANDS:
            h = spec["hands"].get(side)
            if h is None:
                continue
            u = URDF.load(fetch(spec["urdf"][h["fingers"]["urdf"]], spec.dir))
            C, rep = estimate_wrist_axes(u, h["fingers"]["wrist_link"], h["fingers"]["tips"], side)
            print(json.dumps({"hand": side, "axes": np.round(C, 6).tolist(), **rep}))
        return 0
    if args.dataset is None or (args.out is None and not args.list):
        ap.error("--dataset and --out are required (--list needs only --dataset)")
    hub = is_hub_dataset(args.dataset)
    dataset = Path(args.dataset).expanduser()
    see = f"simdex convert lerobot --dataset {args.dataset} --spec {args.spec} --list"
    try:
        if hub and (args.list or (args.episodes is None and not args.all)):
            dataset = hub_meta(args.dataset, args.download_dir, args.revision)[2]
        if args.list:
            print(episode_list(LeRobotDataset(dataset), spec, args.dataset))
            return 0
        if hub and args.episodes is None and not args.all:
            n = len(select_episodes(LeRobotDataset(dataset), spec))
            print(f"error: name the episodes to convert with --episodes N [N ...]: on the Hub, {args.dataset} has "
                  f"{n:,} episodes that the spec {spec['name']} keeps, and converting all of them downloads every "
                  f"one (--all does that). To see them by task: {see}")
            return 2
        if hub:
            dataset = from_hub(args.dataset, spec, args.episodes, args.download_dir, args.revision)
        rep = convert(dataset, spec, args.out, args.episodes)
    except EpisodeError as err:
        print(f"error: {err}. To see the episodes the spec keeps: {see}")
        return 2
    if is_hub_dataset(args.dataset):
        rep["hub"] = {"dataset": args.dataset, "revision": args.revision}
    bad = [f for f in rep["files"] if f["left_out_of_limits"] or f["right_out_of_limits"]]
    print(f"{rep['episodes']} episode{'' if rep['episodes'] == 1 else 's'}, {rep['frames']} frames written to {args.out}; "
          f"{rep['skipped_no_data']} listed episodes without data; {len(bad)} with joints outside their limits")
    ok = True
    if not args.no_check and rep["files"]:
        rep["check"] = check_files([f["file"] for f in rep["files"]])
        ok = set(rep["check"]["status"]) <= {"PASS"}
        print("check: " + ", ".join(f"{v} {k}" for k, v in sorted(rep["check"]["status"].items())))
        for line in rep["check"]["problems"]:
            print("  " + line)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"convert_report_{spec['name']}.json").write_text(json.dumps(rep, indent=1))
    if rep["files"]:
        demo = Path("~/simdex_demo/pool").expanduser()          # made by simdex quickstart / simdex demo
        pool = demo if (demo / "meta.json").exists() else None
        name = str(pool) if pool else "POOL"
        print(f"next: simdex search --pool {name} {rep['files'][0]['file']}   "
              f"(or simdex app --pool {name} --examples {args.out})"
              + ("" if pool else "\n      POOL: a human pool; simdex quickstart builds a small one in ~/simdex_demo/pool"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
