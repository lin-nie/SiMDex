"""Anchors (queries) from any file in SiMDex format: robot demonstrations or user uploads.

An anchor is one frame t of an episode with its next 30 steps. It goes through the same
steps as the human pool (resampling, wrist-speed filter, smoothing, wrist-local retargeting)
but is never mirrored (D19); AnchorConfig.paper() leaves out the speed filter and the smoothing,
which the paper applies to the human pool only. A hand counts for an anchor when it is valid on all
31 frames; an anchor needs at least one such hand, and only those hands are scored (D12).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import descriptor as D
from .pool import PoolConfig, process_episode
from .retrieval import Anchor


@dataclass
class AnchorConfig:
    stride: int = 1                  # D8: every stride-th frame of an episode is an anchor (default: all)
    max_wrist_speed: float | None = PoolConfig.max_wrist_speed   # D19, as for human clips (None: no filter)
    smooth_window: int = PoolConfig.smooth_window                # D19, as for human clips (0: no smoothing)
    smooth_order: int = PoolConfig.smooth_order

    @classmethod
    def paper(cls, **kw) -> "AnchorConfig":
        """The paper's robot clips: no wrist-speed filter and no smoothing, steps the paper lists for the
        human pool only (D19)."""
        return cls(**{"max_wrist_speed": None, "smooth_window": 0, **kw})

    def pool_config(self) -> PoolConfig:
        """The settings of simdex.pool.process_episode for a robot clip: never mirrored, one hand is enough."""
        return PoolConfig(max_wrist_speed=self.max_wrist_speed, smooth_window=self.smooth_window,
                          smooth_order=self.smooth_order, mirror=False, require_both_hands=False)


def window_hands(valid: np.ndarray, horizon: int = D.H) -> np.ndarray:
    """(T', 2) bool: hand h is valid on frames t..t+horizon, for every start t with a full window."""
    T = valid.shape[0]
    if T <= horizon:
        return np.zeros((0, 2), bool)
    out = np.zeros((T - horizon, 2), bool)
    for h in range(2):
        c = np.r_[0, np.cumsum(valid[:, h].astype(np.int64))]
        out[:, h] = (c[horizon + 1:] - c[:T - horizon]) == horizon + 1
    return out


def episode_anchors(path, cfg: AnchorConfig = AnchorConfig(), frames=None, encode=None) -> list[Anchor]:
    """Anchors of one episode (a file or an episode loaded with `load_simdex`): the given frames,
    or every cfg.stride-th frame with a valid hand."""
    r = process_episode(path, cfg.pool_config(), human=False)
    wh = window_hands(r["valid"])
    ok = np.nonzero(wh.any(1))[0]
    if frames is not None:
        want = np.asarray(sorted(set(int(f) for f in frames)), dtype=np.int64)
        ts = want[np.isin(want, ok)]
    else:
        ts = ok[::max(1, cfg.stride)]
    if ts.size == 0:
        return []
    if encode is None:
        from . import language

        def encode(texts):
            return language.encode(texts, device="cpu")
    ids = r["text_ids"][ts, 0]
    used = sorted(set(int(i) for i in ids))
    emb = dict(zip(used, np.asarray(encode([r["texts"][i] for i in used]), np.float32)))
    phat = D.stage1_pose(r["p"], ts)
    f = D.stage2_features(r["wrist_pos"], r["wrist_rot"], r["p"], ts)
    out = []
    for n, t in enumerate(ts):
        text = r["texts"][int(ids[n])]
        out.append(Anchor(
            phat=phat[n], hands=wh[t].copy(), lang=emb[int(ids[n])], F_wr=f["F_wr"][n], F_ft=f["F_ft"][n],
            w_tr=f["w_tr"][n], w_rot=f["w_rot"][n],
            meta={"anchor_id": f"{r['episode_id']}:{int(t)}", "episode_id": r["episode_id"], "t": int(t),
                  "text": text, "task": r["task"], "source": r["source"], "video": r["video"], "path": r["path"],
                  "source_frame": None if r["source_frame"] is None else int(r["source_frame"][t])}))
    return out
