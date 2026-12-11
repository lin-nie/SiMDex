#!/usr/bin/env python3
"""Build the two folders behind the demo's Hugging Face Space. Nothing is uploaded.

    python scripts/build_space.py data --pool POOL --examples LIST.json|DIR --out DATA_DIR [--workers 8]
    python scripts/build_space.py precompute --data DATA_DIR [--featured LABEL]
    python scripts/build_space.py space --out SPACE_DIR --data-repo OWNER/NAME [--data-revision TAG]
                                        [--featured LABEL] [--repo-url URL]

`data` fills the folder for a private dataset repository, which the Space reads:
  pool/        the human pool and its flow cache, without local paths;
  clips/       each pool episode's EgoDex video, only resized (480x270, H.264, a key frame every
               second); resumable: a clip that is already there is kept;
  examples/    the robot examples (SharpaDex v1.0) with their head-camera videos, checked for faces
               (YuNet on every third frame, at about 960 px): an example with a detection is left out
               unless --reviewed says that its detections were checked by eye and are no face;
  build.json   what was written, and the face check of the examples;
  README.md    a short card for the dataset repository, which stays private.
`precompute` adds precomputed/ to that folder: every example searched at its opening frame, as the
Space would search it, with the result clips (robot clip and human clips, each on its own, resized),
captions and tables, and the page's small animation; the page shows them as soon as an example is picked.
What the page opens with is set below (FEATURED, FIRST, START_FRAMES, HEADER) and recorded in
precomputed/index.json, which the Space reads.
`space` fills the Space repository: app.py, a copy of the simdex package, the format checker, the
conversion prompt, DEVIATIONS.md, LICENSE, requirements.txt and the Space card. It holds no data:
app.py downloads pool/, examples/ and precomputed/ from the dataset repository when it starts and the
clips in the background, with the Space's HF_TOKEN secret. With SIMDEX_SPACE_DATA=DATA_DIR it reads a local
folder of the same layout instead (for testing). The Space runs on ZeroGPU hardware, which needs
the `spaces` package and one @spaces.GPU function; the search itself runs on the CPU.

EgoDex (Apple) is available under CC BY-NC-ND terms: the page shows its clips as recorded, only
resized, with nothing drawn on them and no flipping. SharpaDex v1.0 (Sharpa Robotics) is CC BY-NC 4.0.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

CLIP_WIDTH = 480            # a tile of the result video is 480x270
CLIP_CRF = 28
FACE_EVERY = 3              # robot examples: check every third frame for faces
FACE_SIZE = 960             # longest side the face detector sees (never enlarged)
FACE_THRESHOLD = 0.5        # YuNet score; low, so that doubtful cases count as faces
# ZeroGPU hardware supports only these Python versions and PyTorch from 2.8.0 on; 2.13.0 is the newest
# on its list (huggingface.co/docs/hub/spaces-zerogpu, December 2026)
ZEROGPU_PYTHON = {"3.10": "3.10.13", "3.12": "3.12.12"}
ZEROGPU_TORCH = "2.13.0"

# What the page opens with: the featured example, the examples listed right after it, the frames
# these examples open at (instead of simdex.app.default_frame), and the page's small animation: each
# example's robot clip at that frame next to the first human clip found for it, in turn, with captions.
FEATURED = "tomato_boxed_lunch_packaging / episode 19"
FIRST = ["tomato_boxed_lunch_packaging / episode 19", "hang_garment_on_hanger / episode 0"]
START_FRAMES = {"tomato_boxed_lunch_packaging / episode 19": 350, "hang_garment_on_hanger / episode 0": 798}
HEADER = [("tomato_boxed_lunch_packaging / episode 19", "Robot: places a tray", "Human: assembles a stool"),
          ("hang_garment_on_hanger / episode 0", "Robot: picks up a hanger", "Human: sweeps up beads")]

_detector = None


def face_score(img: np.ndarray) -> float:
    """The best face score in a BGR image, 0 if there is none."""
    global _detector
    import cv2

    if _detector is None:
        from blur_faces import FaceBlur

        cv2.setNumThreads(1)
        _detector = FaceBlur(FACE_THRESHOLD)
    s = min(1.0, FACE_SIZE / max(img.shape[:2]))
    x = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    rows = _detector.detect(x)
    return float(rows[:, -1].max()) if len(rows) else 0.0


def screen_video(src: Path) -> dict:
    """Check every FACE_EVERY-th frame of a video for faces."""
    import av

    n = checked = with_face = 0
    best, best_frame = 0.0, -1
    with av.open(str(src)) as c:
        for i, frame in enumerate(c.decode(video=0)):
            n += 1
            if i % FACE_EVERY:
                continue
            checked += 1
            sc = face_score(frame.to_ndarray(format="bgr24"))
            if sc > 0:
                with_face += 1
                if sc > best:
                    best, best_frame = sc, i
    return {"frames": n, "checked": checked, "with_face": with_face, "best_score": round(best, 3),
            "best_frame": best_frame}


def resize_video(src: Path, dst: Path) -> int:
    """Write a video resized to CLIP_WIDTH (same frames, same rate); returns the number of frames."""
    import av
    import cv2

    from simdex.viz import Mp4Writer

    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with av.open(str(src)) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else 30.0
        with Mp4Writer(tmp, fps=fps, crf=CLIP_CRF, keyint=round(fps)) as writer:
            for frame in c.decode(s):
                img = frame.to_ndarray(format="bgr24")
                h, w = img.shape[:2]
                writer.write(cv2.resize(img, (CLIP_WIDTH, 2 * round(CLIP_WIDTH * h / w / 2)),
                                        interpolation=cv2.INTER_AREA))
                n += 1
    tmp.replace(dst)
    return n


def _clip_job(job: tuple[str, str, str]) -> dict:
    eid, src, dst = job
    t0 = time.time()
    try:
        r = {"frames": resize_video(Path(src), Path(dst))}
    except Exception as err:                         # recorded; the page then draws the episode's hands
        r = {"error": f"{type(err).__name__}: {err}"}
    return {"episode_id": eid, **r, "seconds": round(time.time() - t0, 1)}


def make_clips(eps: list[dict], out: Path, workers: int) -> list[dict]:
    """clips/<episode_id>.mp4 for every pool episode with a video; resumable: a clip that is already
    there is kept. Returns the episodes whose clip could not be written."""
    jobs = [(e["episode_id"], e["video"], str(out / "clips" / f"{e['episode_id']}.mp4"))
            for e in eps if e.get("video") and not (out / "clips" / f"{e['episode_id']}.mp4").exists()]
    failed, t0 = [], time.time()
    if jobs:
        with mp.Pool(workers) as pool:
            for k, r in enumerate(pool.imap_unordered(_clip_job, jobs, chunksize=1), 1):
                if "error" in r:
                    failed.append(r)
                if k % 200 == 0 or k == len(jobs):
                    print(f"clips: {k}/{len(jobs)} in {time.time() - t0:.0f} s", flush=True)
    return failed


def copy_pool(src: Path, dst: Path, clips: set[str]) -> dict:
    """The pool without local paths; an episode's video is its clip in the dataset, or none."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.name == "episodes.json":
            eps = json.loads(f.read_text())
            for e in eps:
                e["path"] = None
                e["video"] = f"clips/{e['episode_id']}.mp4" if e["episode_id"] in clips else None
            (dst / f.name).write_text(json.dumps(eps))
        elif f.suffix in (".npy", ".json"):
            shutil.copy2(f, dst / f.name)
    for f in dst.glob("*.json"):
        if any(s in f.read_text() for s in ('"/', str(Path.home()))):
            raise RuntimeError(f"a local path is left in {f}")
    return {"episodes": len(json.loads((dst / "episodes.json").read_text())), "with_clip": len(clips),
            "bytes": sum(f.stat().st_size for f in dst.iterdir())}


def copy_examples(files: list[Path], dst: Path, reviewed: dict | None = None) -> dict:
    """Robot examples with their videos (TASK/SEASON/episode_*.simdex.npz and .mp4), checked for faces.
    An example in which the detector finds a face is left out, unless `reviewed` (example -> note)
    says that its detections were checked by eye and are no face."""
    from simdex.pool import load_simdex

    reviewed = reviewed or {}
    kept, report = [], {}
    for f in files:
        ep = load_simdex(f)
        video = ep["meta"].get("video")
        rel = f.relative_to(f.parents[2])                # TASK/SEASON/episode_*.simdex.npz
        if not video or not Path(video).exists():
            report[str(rel)] = {"error": "no video"}
            continue
        r = report[str(rel)] = screen_video(Path(video))
        if r["with_face"]:
            r["reviewed"] = reviewed.get(str(rel))
            if not (r["reviewed"] or "").startswith("no face"):
                continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        mp4 = target.with_suffix("").with_suffix(".mp4")
        shutil.copy2(video, mp4)
        with np.load(f) as z:
            arrays = {k: z[k] for k in z.files}
        meta = json.loads(str(arrays["meta_json"]))
        meta["video"] = mp4.name                         # next to the file
        arrays["meta_json"] = np.array(json.dumps(meta))
        np.savez_compressed(target, **arrays)
        kept.append(str(rel))
    return {"kept": kept, "screening": report}


def build_data(args) -> int:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    eps = json.loads((args.pool / "episodes.json").read_text())
    if args.limit:
        eps = eps[: args.limit]
    failed = make_clips(eps, out, args.workers)
    clips = {e["episode_id"] for e in eps if (out / "clips" / f"{e['episode_id']}.mp4").exists()}
    pool = copy_pool(args.pool, out / "pool", clips)
    if args.examples.is_dir():
        files = sorted(args.examples.rglob("*.simdex.npz"))
    else:
        from simdex.mine import display_files

        files = display_files(args.examples)
    reviewed = json.loads(args.reviewed.read_text()) if args.reviewed else {}
    ex = copy_examples(files, out / "examples", reviewed.get("examples"))
    summary = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pool": pool,
        "clips": {"episodes": len(eps), "written": len(clips), "failed": failed,
                  "bytes": sum(f.stat().st_size for f in (out / "clips").rglob("*.mp4"))},
        "examples": {"kept": len(ex["kept"]), "of": len(files),
                     "faces": {"detector": "YuNet (OpenCV zoo, face_detection_yunet_2023mar)",
                               "threshold": FACE_THRESHOLD, "every_nth_frame": FACE_EVERY, "longest_side": FACE_SIZE},
                     "screening": ex["screening"]},
    }
    (out / "build.json").write_text(json.dumps(summary, indent=1))
    (out / "README.md").write_text(DATA_CARD)
    print(json.dumps({"pool": pool, "clips": {**summary["clips"], "failed": len(failed)},
                      "examples": {"kept": len(ex["kept"]), "of": len(files)}}, indent=1))
    return 0


DATA_CARD = """---
license: other
viewer: false
---

# Data for the SiMDex retrieval Space

Private: read only by the SiMDex retrieval Space, and not for redistribution. Made by
scripts/build_space.py.

- `pool/`: the human pool (hand-motion features of the EgoDex test split) and its flow cache.
- `clips/`: the EgoDex videos of the pool's episodes, only resized (480x270).
- `examples/`: robot examples from SharpaDex v1.0 with their head-camera videos.
- `precomputed/`: each example's result at the frame it opens at (robot clip and human clips, each
  on its own and resized, with captions), and the page's small animation.

EgoDex by Apple is available under CC BY-NC-ND terms
(https://github.com/apple-aiml-research/ml-egodex#license). SharpaDex v1.0 by Sharpa Robotics is
licensed under CC BY-NC 4.0. Non-commercial use only.
"""


APP = '''"""SiMDex retrieval demo on Hugging Face Spaces (made by scripts/build_space.py; code only).

The human pool, the EgoDex clips and the robot examples are in a private dataset repository that this
Space reads with its HF_TOKEN secret, at a fixed revision. SIMDEX_SPACE_DATA=FOLDER reads a local copy
of the same layout. The Space runs on ZeroGPU hardware, but the search runs on the CPU.
"""
import spaces  # first, before anything imports torch

import os
import threading
from pathlib import Path

from simdex import language
from simdex.app import build_ui, hero_html, launch, space_engine

DATA_REPO = os.environ.get("SIMDEX_DATA_REPO", {data_repo!r})
DATA_REVISION = os.environ.get("SIMDEX_DATA_REVISION", {data_revision!r})
FEATURED = {featured!r}
REPO_URL = {repo_url!r}
LOCAL = os.environ.get("SIMDEX_SPACE_DATA")
TOKEN = os.environ.get("HF_TOKEN")
CREDITS = {credits!r}


# A plain folder, not the Hugging Face cache: the cache keeps files as symbolic links into its blobs/
# folder, and Gradio does not send files whose real location is outside the folders it may serve.
DATA_DIR = Path(os.environ.get("SIMDEX_DATA_DIR") or Path(__file__).resolve().parent / "data")


def from_hub(patterns):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(DATA_REPO, repo_type="dataset", revision=DATA_REVISION, token=TOKEN,
                                  allow_patterns=patterns, local_dir=DATA_DIR))


ROOT = Path(LOCAL) if LOCAL else from_hub(["pool/*", "examples/*", "precomputed/*"])
_clips = {{}}


def video_for(e):
    """A pool episode's clip: in the local folder, or fetched from the dataset repository once."""
    rel = e.get("video")
    if not rel:
        return None
    if (ROOT / rel).exists():
        return ROOT / rel
    if LOCAL:
        return None
    if rel not in _clips:
        from huggingface_hub import hf_hub_download

        try:
            _clips[rel] = Path(hf_hub_download(DATA_REPO, rel, repo_type="dataset", revision=DATA_REVISION,
                                               token=TOKEN, local_dir=DATA_DIR))
        except Exception as err:            # shown drawn this time; tried again next time
            print("clip not available:", rel, err)
            return None
    return _clips[rel]


@spaces.GPU
def gpu_unused():
    """Never called. On ZeroGPU hardware a Space stops at startup unless it has at least one
    @spaces.GPU function; the search runs on the CPU (the sentence encoder is pinned to it)."""
    return None


engine = space_engine(ROOT, FEATURED, video_for=video_for)
language.encode(["warm up"], device="cpu")
demo = build_ui(engine, intro=hero_html(len(engine.pool), repo_url=REPO_URL), credits=CREDITS)

if __name__ == "__main__":
    if not LOCAL:
        threading.Thread(target=from_hub, args=(["clips/*"],), daemon=True).start()
    launch(demo)
'''

CREDITS = (
    "**Data.** Human clips: [EgoDex](https://machinelearning.apple.com/research/egodex-learning-dexterous-manipulation) "
    "by Apple ([data](https://github.com/apple-aiml-research/ml-egodex)), available under "
    "[CC BY-NC-ND](https://github.com/apple-aiml-research/ml-egodex#license) terms; shown as recorded, at a lower "
    "resolution. Robot clips: [SharpaDex v1.0](https://huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0) by Sharpa "
    "Robotics, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); cut into short clips and shown at a "
    "lower resolution. Non-commercial use only. "
    "Uploaded files are processed in memory and not kept.")

CARD = """---
title: SiMDex hand motion search
emoji: 🤖
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: {gradio}
python_version: "{python}"
app_file: app.py
license: apache-2.0
pinned: false
short_description: Find human hand motions that match a robot clip
tags:
  - robotics
  - dexterous-manipulation
  - hand-motion
  - motion-retrieval
  - egodex
  - lerobot
---

# SiMDex: find human hand motions that match a robot's

Pick a robot clip (SharpaDex v1.0). SiMDex compares how the robot's wrists and fingertips move over
the next second with one-second clips of people's hands from EgoDex, and shows the three that move
most alike: the clips side by side, which hand, what the person does, and where the motion is most
alike. You can also upload your own robot episode in SiMDex format.

{links}

An independent implementation based on Sec. 3 and App. A–B of the SiMDex paper; differences are
listed in [DEVIATIONS.md](DEVIATIONS.md).

The code is released under the [Apache License 2.0](LICENSE). It does not cover the data shown here,
which keep their own licences.

{credits}
"""

LINKS = {"Project page": "https://lin-nie.github.io/SiMDex/", "Paper (arXiv 2608.04196)": "https://arxiv.org/abs/2608.04196"}

PACKAGES = ["spaces", "numpy", "scipy", "h5py", "pandas", "pyarrow", "opencv-python-headless",
            "sentence-transformers", "torch", "huggingface_hub", "requests", "matplotlib", "av", "pyyaml", "tqdm"]


def requirements() -> str:
    """The packages the demo needs, pinned to the versions installed here (the ones it was tested with),
    except two. PyTorch: ZeroGPU supports only some versions, so the Space gets the standard build of
    ZEROGPU_TORCH (test with that version installed). spaces: ZeroGPU's build installs its own pinned
    version in the same pip command, so a different pin here stops the build. gradio comes from the
    card's sdk_version."""
    lines = []
    for name in PACKAGES:
        if name == "spaces":
            lines.append("spaces  # not pinned: the ZeroGPU build installs its own version")
        else:
            lines.append(f"{name}=={ZEROGPU_TORCH if name == 'torch' else metadata.version(name)}")
    return "\n".join(lines) + "\n"


def build_space(args) -> int:
    import platform

    import gradio

    out = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(REPO / "simdex", out / "simdex", ignore=shutil.ignore_patterns("__pycache__"))
    for folder in ("tools", "prompts"):
        shutil.copytree(REPO / folder, out / folder, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(REPO / "DEVIATIONS.md", out / "DEVIATIONS.md")
    shutil.copy2(REPO / "LICENSE", out / "LICENSE")
    (out / "app.py").write_text(APP.format(data_repo=args.data_repo, data_revision=args.data_revision,
                                           featured=args.featured, repo_url=args.repo_url,
                                           credits=CREDITS))
    (out / "requirements.txt").write_text(requirements())
    links = {**LINKS, **({"Code": args.repo_url} if args.repo_url else {})}
    links = " · ".join(f"[{k}]({u})" for k, u in links.items())
    minor = ".".join(platform.python_version_tuple()[:2])
    if minor not in ZEROGPU_PYTHON:
        raise SystemExit(f"build the Space with Python {' or '.join(ZEROGPU_PYTHON)}, as ZeroGPU runs; not {minor}")
    python = ZEROGPU_PYTHON[minor]
    (out / "README.md").write_text(CARD.format(gradio=gradio.__version__, python=python, links=links, credits=CREDITS))
    files = [f for f in out.rglob("*") if f.is_file()]
    print(json.dumps({"out": str(out), "files": len(files), "kilobytes": round(sum(f.stat().st_size for f in files) / 1e3)},
                     indent=1))
    return 0


def build_precomputed(args) -> int:
    """DATA/precomputed: the result of every example at its opening frame, as the Space computes it
    (simdex.app.space_engine on the same data folder), so the page shows it as soon as it is picked."""
    from simdex.app import space_engine

    out = args.data / "precomputed"
    if out.exists():
        shutil.rmtree(out)
    engine = space_engine(args.data, args.featured, precomputed=False, first=FIRST, start_frames=START_FRAMES)
    missing = sorted({*FIRST, *START_FRAMES, *(h[0] for h in HEADER)} - set(engine.examples))
    if missing:
        raise SystemExit(f"not among the examples: {missing}")
    t0 = time.time()
    index = engine.precompute(out, header=HEADER)
    (args.data / "README.md").write_text(DATA_CARD)
    files = [f for f in out.rglob("*") if f.is_file()]
    print(json.dumps({"out": str(out), "examples": len(index), "files": len(files), "seconds": round(time.time() - t0, 1),
                      "megabytes": round(sum(f.stat().st_size for f in files) / 1e6, 1)}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="the folder for the private dataset repository")
    d.add_argument("--pool", type=Path, required=True)
    d.add_argument("--examples", type=Path, required=True, help="list from scripts/pick_display_episodes.py, or a folder")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--limit", type=int, default=0, help="only the first N pool episodes get clips (for a test)")
    d.add_argument("--reviewed", type=Path, default=None,
                   help='JSON {"examples": {TASK/SEASON/episode_*.simdex.npz: note}}: robot examples whose face '
                        'detections were checked by eye; a note starting with "no face" keeps the example')
    s = sub.add_parser("space", help="the Space repository (code only)")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--data-repo", required=True, help="OWNER/NAME of the private dataset repository")
    s.add_argument("--data-revision", default=None,
                   help="the dataset revision (tag) this version of the Space reads; default: main")
    s.add_argument("--featured", default=FEATURED, help="the example the page opens with")
    s.add_argument("--repo-url", default=None, help="the code repository, linked from the page")
    c = sub.add_parser("precompute", help="results of the examples at their opening frame, into DATA/precomputed")
    c.add_argument("--data", type=Path, required=True, help="the data folder made by the data command")
    c.add_argument("--featured", default=FEATURED, help="the example the page opens with")
    args = ap.parse_args(argv)
    return {"data": build_data, "space": build_space, "precompute": build_precomputed}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
