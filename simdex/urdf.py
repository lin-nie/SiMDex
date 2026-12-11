"""Minimal URDF reader and forward kinematics, numpy only.

Supports the joint types found in hand models (revolute, continuous,
prismatic, fixed) and mimic joints (value = multiplier * leader + offset, as in
the Inspire hand), and evaluates many configurations at once.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def rpy_to_matrix(rpy) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def axis_angle_matrices(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Rotation matrices (N, 3, 3) about one unit axis by N angles (Rodrigues)."""
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    s, c = np.sin(angles)[:, None, None], np.cos(angles)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray  # (4, 4)
    axis: np.ndarray    # (3,)
    lower: float = -np.inf
    upper: float = np.inf
    mimic: tuple | None = None  # (leader joint, multiplier, offset)


class URDF:
    def __init__(self, joints: list[Joint], links: list[str]):
        self.joints = joints
        self.links = links
        children = {j.child for j in joints}
        roots = [l for l in links if l not in children]
        if len(roots) != 1:
            raise ValueError(f"expected one root link, found {roots}")
        self.root = roots[0]
        self.by_child = {j.child: j for j in joints}
        self.actuated = [j.name for j in joints if j.type in ("revolute", "continuous", "prismatic")]
        self.by_name = {j.name: j for j in joints}

    def limits(self, joint_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper limits of the given joints (-inf/inf where none)."""
        return (np.array([self.by_name[n].lower for n in joint_names]),
                np.array([self.by_name[n].upper for n in joint_names]))

    @classmethod
    def load(cls, path: str | Path) -> "URDF":
        tree = ET.parse(path).getroot()
        links = [l.get("name") for l in tree.findall("link")]
        joints = []
        for j in tree.findall("joint"):
            m = j.find("mimic")
            mimic = None if m is None else (m.get("joint"), float(m.get("multiplier") or 1.0),
                                            float(m.get("offset") or 0.0))
            o = j.find("origin")
            T = np.eye(4)
            if o is not None:
                T[:3, :3] = rpy_to_matrix((o.get("rpy") or "0 0 0").split())
                T[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
            a = j.find("axis")
            axis = np.array([float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()])
            lim = j.find("limit")
            lower = float(lim.get("lower")) if lim is not None and lim.get("lower") is not None else -np.inf
            upper = float(lim.get("upper")) if lim is not None and lim.get("upper") is not None else np.inf
            if j.get("type") == "continuous":
                lower, upper = -np.inf, np.inf
            joints.append(Joint(j.get("name"), j.get("type"), j.find("parent").get("link"),
                                j.find("child").get("link"), T, axis, lower, upper, mimic))
        return cls(joints, links)

    def chain(self, link: str) -> list[Joint]:
        """Joints from the root to `link`, root first."""
        out = []
        while link != self.root:
            j = self.by_child[link]
            out.append(j)
            link = j.parent
        return out[::-1]

    def fk(self, q: np.ndarray, joint_names: list[str], links: list[str]) -> np.ndarray:
        """Poses (N, L, 4, 4) of `links` in the root frame for configurations q (N, J).

        `joint_names` gives the order of the columns of q. A mimic joint that is not listed follows
        its leader (multiplier * leader + offset); other joints not listed stay at 0.
        """
        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        col = {n: i for i, n in enumerate(joint_names)}
        missing = [n for n in joint_names if n not in self.by_name]
        if missing:
            raise KeyError(f"joints not in the URDF: {missing}")
        N = q.shape[0]

        def value(j: Joint, depth: int = 0):
            """Joint values (N,), or None when the joint stays at 0."""
            if j.name in col:
                return q[:, col[j.name]]
            if j.mimic is not None and j.mimic[0] in self.by_name and depth < 16:
                lead = value(self.by_name[j.mimic[0]], depth + 1)
                if lead is None:
                    return np.full(N, j.mimic[2]) if j.mimic[2] else None
                return j.mimic[1] * lead + j.mimic[2]
            return None

        out = np.empty((N, len(links), 4, 4))
        cache: dict[str, np.ndarray] = {self.root: np.broadcast_to(np.eye(4), (N, 4, 4))}

        def pose(link: str) -> np.ndarray:
            if link in cache:
                return cache[link]
            j = self.by_child[link]
            T = pose(j.parent) @ j.origin
            v = value(j) if j.type in ("revolute", "continuous", "prismatic") else None
            if v is not None and j.type in ("revolute", "continuous"):
                M = np.zeros((N, 4, 4))
                M[:, :3, :3] = axis_angle_matrices(j.axis, v)
                M[:, 3, 3] = 1.0
                T = T @ M
            elif v is not None:
                M = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
                M[:, :3, 3] = np.outer(v, j.axis / np.linalg.norm(j.axis))
                T = T @ M
            cache[link] = T
            return T

        for i, link in enumerate(links):
            out[:, i] = pose(link)
        return out

    def relative(self, q: np.ndarray, joint_names: list[str], base: str, links: list[str]) -> np.ndarray:
        """Poses (N, L, 4, 4) of `links` in the frame of link `base`."""
        P = self.fk(q, joint_names, [base] + list(links))
        return np.linalg.inv(P[:, :1]) @ P[:, 1:]


def estimate_wrist_axes(urdf: URDF, wrist_link: str, tip_links: list[str], side: str) -> tuple[np.ndarray, dict]:
    """An estimate of the canonical wrist frame (format/simdex_format_v0.1.md) in `wrist_link` coordinates.

    Assumes that all joints at 0 (mimic joints following their leaders) is an open, flat hand, as in
    most hand URDFs. Columns of the returned 3x3 matrix are the canonical x, y, z axes: x from the
    wrist toward the middle finger's knuckle (its first moving joint), as the format defines it;
    y across the fingertips (index -> little for the right hand, little -> index for the left
    hand) made orthogonal to x (tips rather than knuckles, because some hands have a joint in the
    palm before the little finger's knuckle); z = x * y (out of the palm). `tip_links` are the
    fingertip links in the order thumb, index, middle, ring, little.

    The report checks the palm side: bending every joint of a finger a quarter of the way toward its
    larger limit must move the fingertip to +z (fingers start to curl toward the palm; at the full
    limit, a finger that bends far, as the BrainCo hand's, can wrap past its knuckle). If it does
    not, the model looks like the other side's hand, or the zero pose is not an open hand; then give
    the axes explicitly.
    """
    if side not in ("left", "right"):
        raise ValueError(side)
    below = {j.child for j in urdf.chain(wrist_link)} | {wrist_link} if wrist_link != urdf.root else {urdf.root}
    knuckle = next((j.child for j in urdf.chain(tip_links[2]) if j.type != "fixed" and j.child not in below), None)
    P = urdf.relative(np.zeros((1, 0)), [], wrist_link, list(tip_links) + ([knuckle] if knuckle else []))[0, :, :3, 3]
    tips = P[:5]
    x = (P[5] if knuckle else tips[2])
    x = x / np.linalg.norm(x)
    across = (tips[4] - tips[1]) if side == "right" else (tips[1] - tips[4])
    y = across - (across @ x) * x
    y /= np.linalg.norm(y)
    C = np.stack([x, y, np.cross(x, y)], axis=1)
    curl = []
    for f in range(1, 5):
        moving = [j for j in urdf.chain(tip_links[f])
                  if j.type in ("revolute", "prismatic") and j.mimic is None and j.parent not in below - {wrist_link}
                  and j.child not in below]
        if not moving:
            continue
        bend = [(j.upper if abs(j.upper) >= abs(j.lower) else j.lower) for j in moving]
        bend = [0.25 * b if np.isfinite(b) else 0.0 for b in bend]       # the start of the curl
        moved = urdf.relative(np.array([bend]), [j.name for j in moving], wrist_link, [tip_links[f]])[0, 0, :3, 3]
        curl.append(float((C.T @ (moved - tips[f]))[2]))
    report = {"middle_knuckle": knuckle, "open_tips_canonical": (C.T @ tips.T).T.round(4).tolist(),
              "curl_dz": [round(c, 4) for c in curl],
              "palm_ok": bool(curl) and all(c > 0 for c in curl)}
    return C, report
