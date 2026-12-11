"""Figure commands. Each one reads saved outputs and writes images; anchors and episodes are drawn
at random with a fixed seed, never chosen by hand.

    python -m simdex.figures egodex-overlay --src DIR --out PNG [--n 6 --seed 0]
    python -m simdex.figures wrist-frame (--file EPISODE.simdex.npz | --src DIR [--seed 0]) --out PNG
    python -m simdex.figures pool-stats --pool POOL_DIR --out MD
    python -m simdex.figures open-hand --egodex DIR --out PNG
    python -m simdex.figures sharpadex-overlay --season TASK/SEASON --out PNG [--n 6 --seed 0]
    python -m simdex.figures sharpadex-stats --converted DIR --out MD
    python -m simdex.figures side-by-side --pool POOL --display LIST.json --out DIR [--seed 0 --top 3 --video]
    python -m simdex.figures run-report --run RESULTS_DIR --out MD
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import descriptor as D
from .viz import FINGER_BGR, draw_hand_track, label, project_pose, read_frames


def _load(path):
    from .pool import load_simdex

    return load_simdex(path)


def egodex_track_image(ep: dict, t: int, img: np.ndarray | None = None) -> np.ndarray:
    """Frame t of a converted EgoDex episode with both hands now (dots) and their next 30 steps (lines)."""
    K = ep["camera_intrinsics"].astype(np.float64)
    cam = ep["camera_pose"][t].astype(np.float64)
    if img is None:
        img = read_frames(ep["meta"]["video"], [t])[t]
    k = np.arange(t, min(t + D.H + 1, ep["wrist_pos"].shape[0]))
    for h in range(2):
        tips_uv, _ = project_pose(ep["fingertips"][k, h].astype(np.float64), cam, K)
        wrist_uv, _ = project_pose(ep["wrist_pos"][k, h].astype(np.float64), cam, K)
        img = draw_hand_track(img, tips_uv, wrist_uv, scale=img.shape[1] / 960, valid=ep["valid"][k, h])
    return img


def egodex_overlay_tile(path: Path, t: int, width: int = 960) -> np.ndarray:
    """Video frame t with both hands now (dots) and their next 30 steps (lines), from the converted file."""
    ep = _load(path)
    img = egodex_track_image(ep, t)
    scale = width / img.shape[1]
    img = cv2.resize(img, (width, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    img = label(img, f"{ep['meta']['episode_id']}  t={t}", y=26)
    return label(img, ep["meta"]["task"][:95], y=52, scale=0.5)


def egodex_overlay(src: Path, out: Path, n: int = 6, seed: int = 0, cols: int = 2) -> list[tuple[str, int]]:
    files = sorted(src.rglob("*.simdex.npz"))
    rng = np.random.default_rng(seed)
    picks, tiles = [], []
    for i in rng.permutation(len(files)):
        ep = _load(files[i])
        ts = D.sample_starts(ep["valid"])
        if ts.size == 0:
            continue
        t = int(rng.choice(ts))
        tiles.append(egodex_overlay_tile(files[i], t))
        picks.append((str(files[i]), t))
        if len(tiles) == n:
            break
    rows = [np.concatenate(tiles[r:r + cols], axis=1) for r in range(0, len(tiles), cols)]
    legend = np.zeros((40, rows[0].shape[1], 3), np.uint8)
    x = 10
    for name, c in zip(("thumb", "index", "middle", "ring", "little", "wrist"), FINGER_BGR + [(255, 255, 255)]):
        cv2.circle(legend, (x + 8, 20), 7, c, -1)
        cv2.putText(legend, name, (x + 22, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        x += 130
    cv2.putText(legend, "dots: now; lines: next 30 steps (1 s), drawn with the current camera",
                (x + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.concatenate([legend] + rows, axis=0))
    return picks


def wrist_frame_plot(path: Path, out: Path):
    """Wrist-local fingertips p_t (5 fingers x 3 axes) of both hands over one episode."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = _load(path)
    p = D.fingertips_local(ep["wrist_pos"].astype(np.float64), ep["wrist_rot"].astype(np.float64),
                           ep["fingertips"].astype(np.float64)).reshape(-1, 2, 5, 3)
    v = ep["valid"]
    t = np.arange(p.shape[0]) / 30.0
    fig, axes = plt.subplots(3, 2, figsize=(11, 7), sharex=True)
    names = ("thumb", "index", "middle", "ring", "little")
    colors = [tuple(c / 255 for c in bgr[::-1]) for bgr in FINGER_BGR]
    for h in range(2):
        for a in range(3):
            ax = axes[a, h]
            for f in range(5):
                y = np.where(v[:, h], p[:, h, f, a], np.nan) * 100
                ax.plot(t, y, color=colors[f], lw=1.2, label=names[f])
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set_ylabel(f"{'xyz'[a]} (cm)")
            if a == 0:
                ax.set_title(f"{('left', 'right')[h]} hand, wrist frame")
    axes[-1, 0].set_xlabel("time (s)")
    axes[-1, 1].set_xlabel("time (s)")
    axes[0, 1].legend(loc="upper right", fontsize=8, ncol=5)
    fig.suptitle(f"{ep['meta']['episode_id']}: {ep['meta']['task'][:90]}", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def pool_stats_markdown(pool_dir: Path) -> str:
    """Statistics of a built pool as a Markdown report (counts only, no data)."""
    from collections import Counter

    from .pool import Pool

    pool = Pool(pool_dir)
    st = pool.meta["stats"]
    eps = pool.episodes
    task_of = lambda e: e["episode_id"].split("/")[0]  # noqa: E731
    ep_task = Counter(task_of(e) for e in eps)
    smp_task = Counter()
    for e in eps:
        smp_task[task_of(e)] += e["n_samples"]
    n_samples = np.array([e["n_samples"] for e in eps])
    n_frames = np.array([e["n_frames"] for e in eps])
    no_sample = [e for e in eps if e["n_samples"] == 0]
    one_hand = sum(1 for e in no_sample if min(e["stats"]["valid_frames"]) == 0)
    cfg = pool.meta["config"]
    lines = [
        f"# Pool `{pool.meta['name']}`", "",
        f"Built {pool.meta['created']} from {st['files']} files; config: " + ", ".join(f"{k}={v}" for k, v in cfg.items()) + ".",
        f"Encoder: {pool.meta['encoder']}.", "",
        "| quantity | value |", "|---|---|",
        f"| episodes | {st['episodes']:,} |",
        f"| episodes with at least one sample | {st['episodes_with_samples']:,} |",
        f"| episodes without samples | {len(no_sample):,} (one hand never valid: {one_hand:,}) |",
        f"| mirrored episodes | {st['mirrored_episodes']:,} ({st['mirrored_episodes'] / max(1, st['episodes']):.1%}) |",
        f"| frames | {st['frames']:,} ({st['hours']:.2f} h at 30 fps) |",
        f"| frames with both hands valid | {st['frames_both_hands_valid']:,} ({st['frames_both_hands_valid'] / max(1, st['frames']):.1%}) |",
        f"| frames removed by the wrist-speed cap | {st['frames_removed_by_speed']:,} |",
        f"| samples (t + 30 future steps, stride 1) | {st['samples']:,} ({st['sample_hours']:.2f} h of start frames) |",
        f"| samples per episode with samples: median / max | {int(np.median(n_samples[n_samples > 0]))} / {int(n_samples.max())} |",
        f"| frames per episode: median / max | {int(np.median(n_frames))} / {int(n_frames.max())} |",
        f"| distinct instructions (after left/right swap in mirrored episodes) | {st['distinct_texts']:,} |",
        f"| tasks | {len(ep_task)} |", "",
        "Shared action per sample: 30 steps x 42 dims (wrist 2 x 6, fingertips 2 x 15).", "",
        "## Samples per task (largest and smallest 10)", "",
        "| task | episodes | samples |", "|---|---:|---:|",
    ]
    ordered = smp_task.most_common()
    for t, n in ordered[:10] + [("...", None)] + ordered[-10:]:
        lines.append(f"| {t} | {ep_task.get(t, '')} | {'' if n is None else f'{n:,}'} |")
    return "\n".join(lines) + "\n"


def sharpadex_track_image(ep: dict, t: int, K, R_cr, t_cr, width: int = 480, img: np.ndarray | None = None) -> np.ndarray:
    """Head-camera frame t, resized to `width`, with both Wave hands now (dots) and their next 30 steps (lines)."""
    if img is None:
        img = read_frames(ep["meta"]["video"], [t])[t]
    k = np.arange(t, min(t + D.H + 1, ep["wrist_pos"].shape[0]))

    def proj(X):
        Xc = X @ R_cr.T + t_cr
        return np.stack([K[0, 0] * Xc[..., 0] / Xc[..., 2] + K[0, 2], K[1, 1] * Xc[..., 1] / Xc[..., 2] + K[1, 2]], -1)

    scale = width / img.shape[1]
    big = cv2.resize(img, (width, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_CUBIC)
    for h in range(2):
        tips_uv = proj(ep["fingertips"][k, h].astype(np.float64)) * scale
        wrist_uv = proj(ep["wrist_pos"][k, h].astype(np.float64)) * scale
        big = draw_hand_track(big, tips_uv, wrist_uv, scale=width / 480, valid=ep["valid"][k, h])
    return big


def sharpadex_overlay_tile(path: Path, t: int, K, R_cr, t_cr, width: int = 480) -> np.ndarray:
    """Head-camera frame t with both Wave hands now (dots) and their next 30 steps (lines), from the converted file."""
    ep = _load(path)
    big = sharpadex_track_image(ep, t, K, R_cr, t_cr, width)
    m = ep["meta"]
    big = label(big, f"{m['sharpadex']['task_dir']} ep {m['sharpadex']['episode_index']} t={t}", y=20, scale=0.5)
    seg = next((g["text"] for g in m.get("segments", []) if g["start"] <= t < g["end"]), m["task"])
    return label(big, seg[:70], y=42, scale=0.42)


def sharpadex_overlay(season: str, out: Path, n: int = 6, seed: int = 0, cols: int = 3) -> list:
    from . import paths
    from .sources import sharpadex as SD

    conv = paths.work("cache", "sharpadex_simdex", season)
    calib = paths.work("data", "sharpadex_calib", season)
    K, R_cr, t_cr = SD.head_camera(calib, conv)
    files = [f for f in sorted(conv.glob("*.simdex.npz")) if Path(_load(f)["meta"]["video"]).exists()]
    rng = np.random.default_rng(seed)
    picks, tiles = [], []
    for i in rng.permutation(len(files))[:n]:
        ep = _load(files[i])
        ts = D.sample_starts(ep["valid"])
        t = int(rng.choice(ts))
        tiles.append(sharpadex_overlay_tile(files[i], t, K, R_cr, t_cr))
        picks.append((files[i].name, t))
    rows = [np.concatenate(tiles[r:r + cols], axis=1) for r in range(0, len(tiles), cols)]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.concatenate(rows, axis=0))
    return picks


def _sharpadex_file_stats(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        T = int(z["valid"].shape[0])
        valid = z["valid"]
    seg = meta.get("segments", [])
    sd = meta["sharpadex"]
    return {"task": sd["task_dir"], "season": sd["season"], "robot": sd["season"].split("_")[1], "frames": T,
            "frames_both_valid": int((valid[:, 0] & valid[:, 1]).sum()),
            "segment_frames": int(sum(g["end"] - g["start"] for g in seg)), "segments": len(seg),
            "texts": [g["text"] for g in seg], "instruction_parsed": meta["task"] != sd["task_text"]}


def sharpadex_stats_markdown(converted: Path, workers: int = 16) -> str:
    from collections import defaultdict
    from .workers import process_pool

    files = sorted(converted.glob("*/*/*.simdex.npz"))
    with process_pool(workers) as ex:
        rows = list(ex.map(_sharpadex_file_stats, files, chunksize=64))
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    frames = sum(r["frames"] for r in rows)
    seg_frames = sum(r["segment_frames"] for r in rows)
    lines = [
        "# SharpaDex v1.0 after conversion", "",
        "| quantity | value |", "|---|---|",
        f"| tasks | {len(by_task)} |",
        f"| seasons | {len({(r['task'], r['season']) for r in rows}):,} |",
        f"| robots | {len({r['robot'] for r in rows})} |",
        f"| episodes | {len(rows):,} |",
        f"| frames | {frames:,} ({frames / 30 / 3600:.1f} h at 30 fps) |",
        f"| frames with both hands valid | {sum(r['frames_both_valid'] for r in rows):,} |",
        f"| frames inside a sub-task segment | {seg_frames:,} ({seg_frames / max(1, frames):.1%}) |",
        f"| segments | {sum(r['segments'] for r in rows):,} |",
        f"| distinct segment texts (Skill tag removed) | {len({t for r in rows for t in r['texts']}):,} |",
        f"| episodes whose task text has no Instruction part | {sum(not r['instruction_parsed'] for r in rows):,} |",
        "", "## Per task", "",
        "| task | seasons | robots | episodes | frames | hours | in segments | distinct segment texts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task in sorted(by_task):
        rs = by_task[task]
        f = sum(r["frames"] for r in rs)
        lines.append(f"| {task} | {len({r['season'] for r in rs})} | {len({r['robot'] for r in rs})} | {len(rs):,} | "
                     f"{f:,} | {f / 30 / 3600:.2f} | {sum(r['segment_frames'] for r in rs) / max(1, f):.0%} | "
                     f"{len({t for r in rs for t in r['texts']})} |")
    return "\n".join(lines) + "\n"


def run_report_markdown(run_dir: Path) -> str:
    """Summary of a mining run (simdex.mine): counts, coverage, human tasks, timings, Stage III."""
    import pandas as pd

    run = json.loads((run_dir / "run.json").read_text())
    union = pd.read_parquet(run_dir / "mined.parquet")
    pa = pd.read_parquet(run_dir / "per_anchor.parquet", columns=["anchor_id", "rank", "s_flow", "r_flow", "sample"])
    pool_dir = Path(run["pool"])
    eps = json.loads((pool_dir / "episodes.json").read_text())
    n_ep_pool = sum(1 for e in eps if e["n_samples"] > 0)
    t = run["timings"]
    lines = [f"# Mining run `{run_dir.name}`", "",
             f"Created {run['created']}; pool `{pool_dir.name}` ({run['pool_samples']:,} samples); "
             f"{len(run['files'])} anchor episode files; stride {run['anchor_config']['stride']}; "
             f"Stage II components {', '.join(run['retrieval_config']['components'])} "
             f"(hands: {run['retrieval_config']['hand_weighting']}); K_I {t.get('n_candidates', run['retrieval_config']['k1']):,}, "
             f"K_II {run['retrieval_config']['k2']}; Stage III {'on' if run['stage3'] else 'off'}.", "",
             "| quantity | value |", "|---|---|",
             f"| anchors | {run['anchors']:,} |",
             f"| rows (anchor, human sample) | {run['rows']:,} |",
             f"| mined human samples (union) | {run['mined_samples']:,} ({run['mined_samples'] / run['pool_samples']:.1%} of the pool) |",
             f"| mined human episodes | {run['mined_episodes']:,} of {n_ep_pool:,} with samples |",
             f"| anchors per mined sample: median / 90th pct / max | {union['n_anchors'].median():.0f} / "
             f"{union['n_anchors'].quantile(0.9):.0f} / {union['n_anchors'].max():,} |",
             f"| mirrored share of mined samples | {union['mirrored'].mean():.1%} |", ""]
    lines += ["## Time", "", "| step | per anchor, median | 90th pct | total CPU |", "|---|---|---|---|"]
    for k, name in (("stage1_s", "Stage I"), ("stage2_s", "Stage II"), ("stage3_s", "Stage III")):
        if k in t:
            lines.append(f"| {name} | {t[k]['median'] * 1000:.0f} ms | {t[k]['p90'] * 1000:.0f} ms | {t[k]['total'] / 3600:.2f} h |")
    lines += ["", f"Anchor features: {t.get('anchor_features_s_total', 0):.0f} s. Wall time of retrieval: "
              f"{t.get('wall_s', 0) / 60:.1f} min " + (f"with {run['workers']} worker processes (one thread each)."
                                                     if run.get("workers") else "in one process."), ""]
    tasks = union["human_episode"].str.split("/").str[0].value_counts()
    lines += ["## Human tasks most often mined", "", "| task | mined samples | share |", "|---|---:|---:|"]
    lines += [f"| {k} | {v:,} | {v / len(union):.1%} |" for k, v in tasks.head(15).items()]
    lines += ["", f"{len(tasks)} tasks in all.", ""]
    if run["stage3"] and pa["s_flow"].notna().any():
        f = pa[pa["s_flow"].notna()]
        bins = pd.cut(f["rank"], [0, 10, 50, 100], labels=["1-10", "11-50", "51-100"])
        per = f.groupby("anchor_id")[["rank", "r_flow"]].corr(method="spearman").xs("rank", level=1)["r_flow"]
        lines += ["## Stage III (verification only)", "",
                  f"{f['anchor_id'].nunique():,} anchors have a flow score. Mean flow similarity by Stage II rank:", "",
                  "| Stage II rank | mean flow similarity |", "|---|---:|"]
        lines += [f"| {k} | {v:.3f} |" for k, v in f.groupby(bins, observed=True)["s_flow"].mean().items()]
        lines += ["", f"Spearman correlation between the Stage II rank and the Stage III rank within an anchor's "
                      f"top {run['retrieval_config']['k2']}: median {per.median():.2f} (25th–75th pct "
                      f"{per.quantile(0.25):.2f} to {per.quantile(0.75):.2f}).", ""]
    return "\n".join(lines)


HUMAN_COLOR, ROBOT_COLOR = "#257de0", "#f47230"        # categorical slots 1 and 2 (dataviz reference palette)
TEXT, TEXT_2 = "#191919", "#666666"
FINGER_LETTERS = ("T", "I", "M", "R", "L")


def open_hand_samples(egodex_dir: Path, min_share: float = 0.95, max_abs_z: float = 0.02):
    """Wrist-local fingertips (canonical frame) of open, flat human hands, per hand: (n, 5, 3).

    A hand-frame counts as open and flat when the mean distance of the four fingertips
    (index..little) from the wrist is in the top 5% of all valid hand-frames and none of
    them is more than 2 cm off the palm plane.
    """
    per_hand = {0: [], 1: []}
    for f in sorted(egodex_dir.rglob("*.simdex.npz")):
        ep = _load(f)
        p = D.fingertips_local(ep["wrist_pos"].astype(np.float64), ep["wrist_rot"].astype(np.float64),
                               ep["fingertips"].astype(np.float64)).reshape(-1, 2, 5, 3)
        for h in range(2):
            v = ep["valid"][:, h]
            if v.any():
                per_hand[h].append(p[v, h])
    out = {}
    for h, chunks in per_hand.items():
        P = np.concatenate(chunks)
        reach = np.linalg.norm(P[:, 1:], axis=-1).mean(1)
        flat = np.abs(P[:, 1:, 2]).max(1) <= max_abs_z
        keep = (reach >= np.quantile(reach, min_share)) & flat
        out[h] = (P[keep], int(len(P)))
    return out


def open_hand_figure(egodex_dir: Path, out: Path) -> dict:
    """Open flat hand, human (EgoDex) vs robot (Wave URDF zero pose), in the canonical wrist frame (D1 check)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .sources import sharpadex as SD

    human = open_hand_samples(egodex_dir)
    hands = SD.WaveHands()
    robot = {h: hands.fingertips(side, np.zeros((1, 22)))[0] @ SD.C_TCP for h, side in enumerate(("left", "right"))}
    stats = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6))
    rng = np.random.default_rng(0)
    for h, side in enumerate(("left", "right")):
        P, n_all = human[h]
        med = np.median(P, axis=0)
        r = robot[h]
        cos = float(med.ravel() @ r.ravel() / (np.linalg.norm(med) * np.linalg.norm(r)))
        ang = np.degrees(np.arccos(np.clip((med * r).sum(1) / (np.linalg.norm(med, axis=1) * np.linalg.norm(r, axis=1)), -1, 1)))
        stats[side] = {"human_frames": int(len(P)), "of_valid_hand_frames": n_all, "cosine_p_hat": round(cos, 4),
                       "finger_direction_deg": dict(zip(FINGER_LETTERS, np.round(ang, 1).tolist())),
                       "human_median_cm": np.round(med * 100, 1).tolist(), "robot_zero_pose_cm": np.round(r * 100, 1).tolist()}
        cloud = P[rng.choice(len(P), size=min(400, len(P)), replace=False)]
        for row, (a, name) in enumerate(((1, "y"), (2, "z"))):
            ax = axes[row, h]
            ax.scatter(cloud[:, :, 0].ravel() * 100, cloud[:, :, a].ravel() * 100, s=6, color=HUMAN_COLOR, alpha=0.08,
                       linewidths=0)
            for pts, color, label in ((med, HUMAN_COLOR, "human (EgoDex), median"), (r, ROBOT_COLOR, "robot (Wave URDF, zero pose)")):
                for f in range(5):
                    ax.plot([0, pts[f, 0] * 100], [0, pts[f, a] * 100], color=color, lw=1.5)
                ax.scatter(pts[:, 0] * 100, pts[:, a] * 100, s=60, color=color, edgecolors="white", linewidths=2,
                           label=label, zorder=3)
                for f in (range(5) if row == 0 else [0]):      # side view: the four fingers overlap, label the thumb
                    ax.annotate(FINGER_LETTERS[f], (pts[f, 0] * 100, pts[f, a] * 100), xytext=(6, 4),
                                textcoords="offset points", fontsize=9, color=TEXT)
            ax.scatter([0], [0], s=40, color=TEXT, zorder=4)
            ax.axhline(0, color="#d0d0d0", lw=0.8, zorder=0)
            ax.set_aspect("equal")
            ax.set_xlabel("x: wrist to middle knuckle (cm)", color=TEXT_2)
            ax.set_ylabel(f"{name} (cm)" + ("" if a == 1 else ": out of the palm"), color=TEXT_2)
            ax.tick_params(colors=TEXT_2)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if row == 0:
                ax.set_title(f"{side} hand, top view: cosine of p\u0302 = {cos:.3f}", color=TEXT, fontsize=11)
            else:
                ax.set_title(f"{side} hand, side view", color=TEXT, fontsize=11)
    axes[0, 0].legend(loc="lower left", fontsize=9, frameon=False)
    fig.suptitle("Open flat hand in the shared wrist frame. Light dots: 400 random open, flat human hand-frames; "
                 "T I M R L: thumb to little finger", fontsize=10, color=TEXT)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("egodex-overlay")
    a.add_argument("--src", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--n", type=int, default=6)
    a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("wrist-frame")
    g = b.add_mutually_exclusive_group(required=True)
    g.add_argument("--file", type=Path)
    g.add_argument("--src", type=Path, help="pick one episode of this folder at random")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", type=Path, required=True)
    so = sub.add_parser("sharpadex-overlay")
    so.add_argument("--season", required=True, help="TASK/SEASON")
    so.add_argument("--out", type=Path, required=True)
    so.add_argument("--n", type=int, default=6)
    so.add_argument("--seed", type=int, default=0)
    ss = sub.add_parser("sharpadex-stats")
    ss.add_argument("--converted", type=Path, required=True)
    ss.add_argument("--out", type=Path, required=True)
    sb = sub.add_parser("side-by-side", help="robot anchors (random) and their top human samples")
    sb.add_argument("--pool", type=Path, required=True)
    sb.add_argument("--display", type=Path, required=True, help="JSON from scripts/pick_display_episodes.py")
    sb.add_argument("--out", type=Path, required=True)
    sb.add_argument("--seed", type=int, default=0)
    sb.add_argument("--top", type=int, default=3)
    sb.add_argument("--video", action="store_true")
    sb.add_argument("--components", default=None, help="Stage II components, comma-separated (default: the config's)")
    sb.add_argument("--hand-weighting", default=None, choices=("activity", "equal"))
    sb.add_argument("--flow", action="store_true", help="Stage III scores from the pool's flow cache")
    rr = sub.add_parser("run-report", help="summary of a mining run")
    rr.add_argument("--run", type=Path, required=True)
    rr.add_argument("--out", type=Path, required=True)
    o = sub.add_parser("open-hand")
    o.add_argument("--egodex", type=Path, required=True, help="folder of converted EgoDex files")
    o.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("pool-stats")
    c.add_argument("--pool", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "egodex-overlay":
        picks = egodex_overlay(args.src, args.out, args.n, args.seed)
        print(json.dumps({"out": str(args.out), "seed": args.seed, "picks": picks}, indent=1))
    elif args.cmd == "wrist-frame":
        f = args.file
        if f is None:
            files = sorted(args.src.rglob("*.simdex.npz"))
            f = files[int(np.random.default_rng(args.seed).integers(len(files)))]
        wrist_frame_plot(f, args.out)
        print(json.dumps({"out": str(args.out), "file": str(f), "seed": args.seed}))
    elif args.cmd == "sharpadex-overlay":
        picks = sharpadex_overlay(args.season, args.out, args.n, args.seed)
        print(json.dumps({"out": str(args.out), "season": args.season, "seed": args.seed, "picks": picks}))
    elif args.cmd == "sharpadex-stats":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(sharpadex_stats_markdown(args.converted))
        print(args.out)
    elif args.cmd == "side-by-side":
        from .pool import Pool
        from .sidebyside import side_by_side

        from .retrieval import RetrievalConfig

        rcfg = RetrievalConfig()
        if args.components:
            rcfg.components = tuple(args.components.split(","))
        if args.hand_weighting:
            rcfg.hand_weighting = args.hand_weighting
        pool = Pool(args.pool)
        flow = None
        if args.flow:
            from .flow import FlowScorer

            flow = FlowScorer(pool)
        summary = side_by_side(pool, args.display, args.out, args.seed, args.top, args.video, rcfg=rcfg, flow=flow)
        print(json.dumps([{k: a[k] for k in ("task", "anchor_id", "figure", "stage_s")} for a in summary], indent=1))
    elif args.cmd == "run-report":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(run_report_markdown(args.run))
        print(args.out)
    elif args.cmd == "open-hand":
        stats = open_hand_figure(args.egodex, args.out)
        args.out.with_suffix(".json").write_text(json.dumps(stats, indent=1))
        print(json.dumps(stats, indent=1))
    elif args.cmd == "pool-stats":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(pool_stats_markdown(args.pool))
        print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
