#!/usr/bin/env python3
"""Blur every face in a video or an image before it is shown to others.

    python scripts/blur_faces.py IN.mp4 OUT.mp4 [--gif OUT.gif --gif-width 720 --gif-fps 10]
    python scripts/blur_faces.py IN.jpg OUT.jpg

Faces are found with YuNet (OpenCV model zoo, MIT licence; downloaded once at a fixed commit and
checked by SHA-256) on every frame, at a low threshold, and each box (enlarged by a third) is
blurred. The script reports how many frames had faces, so a clip without faces can be confirmed.
The MP4 is written with PyAV; --gif also needs ffmpeg on the path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simdex import paths  # noqa: E402

ZOO_COMMIT = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
MODEL = "face_detection_yunet_2023mar.onnx"
MODEL_URL = f"https://github.com/opencv/opencv_zoo/raw/{ZOO_COMMIT}/models/face_detection_yunet/{MODEL}"
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def model_file() -> Path:
    d = paths.maybe("SIMDEX_WORK")
    d = (d / "cache" if d else Path.home() / ".cache" / "simdex") / "yunet"
    f = d / MODEL
    if not f.exists():
        import requests

        r = requests.get(MODEL_URL, timeout=60)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != MODEL_SHA256:
            raise IOError(f"{MODEL_URL}: unexpected SHA-256")
        d.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    return f


class FaceBlur:
    def __init__(self, threshold: float = 0.5):
        self.det = cv2.FaceDetectorYN.create(str(model_file()), "", (320, 320), threshold, 0.3, 5000)

    def detect(self, img: np.ndarray) -> np.ndarray:
        """(N, 15) YuNet rows: box x, y, w, h, five landmarks, score (last column)."""
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, found = self.det.detect(img)
        return np.zeros((0, 15)) if found is None else found

    def faces(self, img: np.ndarray) -> np.ndarray:
        return self.detect(img)[:, :4]

    def __call__(self, img: np.ndarray) -> tuple[np.ndarray, int]:
        boxes = self.faces(img)
        out = img.copy()
        H, W = img.shape[:2]
        for x, y, w, h in boxes:
            x0, y0 = int(max(0, x - w / 6)), int(max(0, y - h / 6))
            x1, y1 = int(min(W, x + w * 7 / 6)), int(min(H, y + h * 7 / 6))
            if x1 > x0 and y1 > y0:
                k = max(3, (x1 - x0) // 3 * 2 + 1)
                out[y0:y1, x0:x1] = cv2.GaussianBlur(out[y0:y1, x0:x1], (k, k), 0)
        return out, len(boxes)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--threshold", type=float, default=0.5, help="detection score threshold (low: blur more)")
    ap.add_argument("--gif", type=Path, default=None, help="also write an animated GIF")
    ap.add_argument("--gif-width", type=int, default=720)
    ap.add_argument("--gif-fps", type=int, default=10)
    args = ap.parse_args(argv)
    blur = FaceBlur(args.threshold)
    if args.src.suffix.lower() in (".jpg", ".jpeg", ".png"):
        out, n = blur(cv2.imread(str(args.src)))
        cv2.imwrite(str(args.dst), out)
        print(json.dumps({"faces": n}))
        return 0
    cap = cv2.VideoCapture(str(args.src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    frames, with_faces, total = [], 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        out, n = blur(img)
        frames.append(out)
        with_faces += n > 0
        total += n
    cap.release()
    if not frames:
        raise SystemExit(f"cannot read {args.src}")
    from simdex.viz import write_mp4

    write_mp4(frames, args.dst, fps=fps)
    if args.gif:
        vf = (f"fps={args.gif_fps},scale={args.gif_width}:-1:flags=lanczos,split[a][b];"
              "[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.dst), "-vf", vf, str(args.gif)], check=True)
    print(json.dumps({"frames": len(frames), "frames_with_faces": with_faces, "faces": total}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
