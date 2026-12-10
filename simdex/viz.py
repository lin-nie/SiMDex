"""Figures made from run outputs: hand overlays on video, trajectories, side-by-side clips.

Every figure is produced by a command from saved results; nothing is edited by hand.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# One colour per fingertip (thumb, index, middle, ring, little) and for the wrist, BGR.
FINGER_BGR = [(60, 60, 230), (40, 180, 250), (80, 200, 80), (230, 160, 40), (200, 80, 200)]
WRIST_BGR = (255, 255, 255)
HAND_NAMES = ("left", "right")


def read_frames(video: str | Path, indices) -> dict[int, np.ndarray]:
    """Decode the given frame indices (BGR uint8). Sequential decoding, so cheap for nearby frames."""
    want = sorted(set(int(i) for i in indices))
    out: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"cannot open {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, want[0])
    i = want[0]
    while i <= want[-1]:
        ok, img = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = img
        i += 1
    cap.release()
    return out


def project_pose(X: np.ndarray, T_frame_cam: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project points X (..., 3), given in some frame F, with the camera pose T_F_cam (4x4, camera to F).

    The camera axes are OpenCV's (x right, y down, z forward); EgoDex camera poses use them.
    Returns pixel coordinates (..., 2), NaN behind the camera, and depth (...,).
    """
    Tinv = np.linalg.inv(T_frame_cam)
    Xc = X @ Tinv[:3, :3].T + Tinv[:3, 3]
    return project_opencv(Xc, K), Xc[..., 2]


def project_opencv(X_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pinhole projection of points already in an OpenCV camera frame (x right, y down, z forward)."""
    z = np.where(X_cam[..., 2] > 1e-6, X_cam[..., 2], np.nan)
    return np.stack([K[0, 0] * X_cam[..., 0] / z + K[0, 2], K[1, 1] * X_cam[..., 1] / z + K[1, 2]], -1)


def _pt(uv):
    return int(round(float(uv[0]))), int(round(float(uv[1])))


def draw_hand_track(img: np.ndarray, tips_uv: np.ndarray, wrist_uv: np.ndarray, scale: float = 1.0,
                    valid: np.ndarray | None = None) -> np.ndarray:
    """Draw the current hand (first row) and the future fingertip and wrist paths.

    tips_uv (K, 5, 2) and wrist_uv (K, 2) for K = current + future frames.
    """
    out = img.copy()
    r = max(2, int(round(4 * scale)))
    th = max(1, int(round(2 * scale)))
    ok = np.isfinite(tips_uv).all(-1) & (np.ones(tips_uv.shape[:2], bool) if valid is None else valid[:, None])
    okw = np.isfinite(wrist_uv).all(-1) & (np.ones(len(wrist_uv), bool) if valid is None else valid)
    for f in range(5):
        pts = [_pt(p) for p, o in zip(tips_uv[:, f], ok[:, f]) if o]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(out, a, b, FINGER_BGR[f], th, cv2.LINE_AA)
    wpts = [_pt(p) for p, o in zip(wrist_uv, okw) if o]
    for a, b in zip(wpts[:-1], wpts[1:]):
        cv2.line(out, a, b, WRIST_BGR, th, cv2.LINE_AA)
    if okw[0]:
        for f in range(5):
            if ok[0, f]:
                cv2.line(out, _pt(wrist_uv[0]), _pt(tips_uv[0, f]), (200, 200, 200), 1, cv2.LINE_AA)
        cv2.circle(out, _pt(wrist_uv[0]), r + 1, WRIST_BGR, -1, cv2.LINE_AA)
    for f in range(5):
        if ok[0, f]:
            cv2.circle(out, _pt(tips_uv[0, f]), r, FINGER_BGR[f], -1, cv2.LINE_AA)
    return out


def label(img: np.ndarray, text: str, y: int = 24, scale: float = 0.6) -> np.ndarray:
    """White text on a translucent dark box (top-left, baseline at y)."""
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(text, font, scale, 1)
    x0, y0, x1, y1 = 4, max(0, y - h - 5), min(out.shape[1], 12 + w), min(out.shape[0], y + base + 3)
    out[y0:y1, x0:x1] = (out[y0:y1, x0:x1] * 0.35).astype(out.dtype)
    cv2.putText(out, text, (8, y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


class Mp4Writer:
    """H.264 MP4 that browsers play, written frame by frame from BGR uint8 frames of one size, with the
    encoder that comes with PyAV (no separate ffmpeg needed). An odd width or height is padded by one
    pixel. keyint: a key frame every so many frames (faster seeking), or the encoder's default."""

    def __init__(self, out: str | Path, fps: float = 15, crf: int = 23, keyint: int | None = None):
        self.out, self.fps, self.crf, self.keyint = str(out), fps, crf, keyint
        self.f = self.s = None
        self.pad = (0, 0)

    def write(self, img: np.ndarray):
        import av

        if self.f is None:
            from fractions import Fraction

            H, W = img.shape[:2]
            self.pad = (H % 2, W % 2)
            self.f = av.open(self.out, "w", options={"movflags": "faststart"})
            self.s = self.f.add_stream("libx264", rate=Fraction(self.fps).limit_denominator(1001))
            self.s.width, self.s.height, self.s.pix_fmt = W + self.pad[1], H + self.pad[0], "yuv420p"
            self.s.options = {"crf": str(self.crf), "preset": "veryfast"}
            if self.keyint:
                self.s.codec_context.gop_size = self.keyint
        if any(self.pad):
            img = np.pad(img, ((0, self.pad[0]), (0, self.pad[1]), (0, 0)), mode="edge")
        for p in self.s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="bgr24")):
            self.f.mux(p)

    def close(self):
        if self.f is not None:
            for p in self.s.encode():
                self.f.mux(p)
            self.f.close()
            self.f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def write_mp4(frames, out: str | Path, fps: float = 15, crf: int = 23):
    """BGR uint8 frames, all of one size -> H.264 MP4 (see Mp4Writer)."""
    with Mp4Writer(out, fps, crf) as w:
        for img in frames:
            w.write(img)
