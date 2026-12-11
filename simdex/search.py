"""The most similar human clips for one robot clip.

    simdex search --pool POOL EPISODE.simdex.npz [--frame T] [--top 3] [--video result.mp4] [--json result.json]

EPISODE is a file in SiMDex format (format/simdex_format_v0.1.md). It is checked first. The clip is
frame T and the next 30 frames, one second (default: a moment where the hands clearly move; the output
lists other such moments). Stage III runs when
the pool has a flow cache (simdex flow cache) and the episode has a video. Prints the most similar human clips and
writes a video of them next to the robot clip (default: simdex_result.mp4 in the current folder).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

FPS = 30                        # SiMDex files are at 30 frames a second

from .app import COLUMNS, Engine, check_markdown, default_frame, moving_frames


def format_table(rows: list[list], columns: list[str] = COLUMNS, width: int = 48) -> str:
    cells = [[str(c) for c in columns]] + [[str(v) if len(str(v)) <= width else str(v)[:width - 3] + "..." for v in r]
                                         for r in rows]
    w = [max(len(r[k]) for r in cells) for k in range(len(columns))]
    lines = ["  ".join(r[k].ljust(w[k]) for k in range(len(columns))) for r in cells]
    return "\n".join([lines[0], "  ".join("-" * x for x in w)] + lines[1:])


def run(pool: Path, episode: Path, frame: int | None = None, top: int = 3, video: Path | None = None,
        flow: bool = True, engine: Engine | None = None, paper: bool = False, log=print) -> dict:
    """paper: the paper's settings (Stage II's four components with equal hand weights, 10,000 Stage I
    candidates in any pool, robot clips neither speed-filtered nor smoothed; see DEVIATIONS.md)."""
    from .anchors import AnchorConfig
    from .retrieval import RetrievalConfig

    t0 = time.time()
    engine = engine or Engine(pool, None, flow=flow, rcfg=RetrievalConfig.paper() if paper else None,
                              acfg=AnchorConfig.paper() if paper else None)
    q = engine.load(episode)
    log(check_markdown(q.check).replace("**", ""))
    if q.frames.size == 0:
        raise SystemExit("no frame of this episode has a hand valid for the next 30 frames" if q.check["status"] == "PASS"
                         else "the file does not pass the format check")
    t = default_frame(q) if frame is None else int(q.frames[abs(q.frames - int(frame)).argmin()])
    if frame is not None and t != int(frame):
        log(f"frame {frame} has no hand valid for the next 30 frames; using frame {t}")
    res = engine.search(q, t, use_flow=flow, top=top, video_path=video)
    st = ", ".join(f"Stage {'I' * k} {v:.2f} s" for k, v in res["stage_s"].items())
    n = int(q.processed["valid"].shape[0])
    how = "a moment where the hands clearly move" if frame is None else "the frame asked for"
    log(f"\n{q.label}, frame {t} of {n} ({t / FPS:.1f} s; {how}): {res['anchor']['text']}")
    others = [f for f in moving_frames(q) if abs(f - t) >= 15]
    if others:
        log("Other moments where the hands clearly move: frames "
            + ", ".join(f"{f} ({f / FPS:.1f} s)" for f in others) + "; search one with --frame T.")
    log(f"CPU time: {st}. Ranks are among the {res['n_candidates']:,} Stage I candidates (1 = most similar).\n")
    log(format_table(res["rows"]))
    log("")
    for line in res["lines"]:
        log(line.replace("**", ""))
    log(f"\nvideo: {Path(res['video']).resolve()} (the robot clip top left, the human clips next to it)  "
        f"[{time.time() - t0:.1f} s]")
    return {"episode": str(episode), "frame": t, "text": res["anchor"]["text"], "columns": COLUMNS, "rows": res["rows"],
            "explanations": res["lines"], "stage_s": res["stage_s"], "video": res["video"],
            "n_candidates": res["n_candidates"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode", type=Path, help="robot episode in SiMDex format (.simdex.npz)")
    ap.add_argument("--pool", type=Path, required=True, help="human pool (simdex pool, or OUT/pool of simdex demo)")
    ap.add_argument("--frame", type=int, default=None, metavar="T",
                    help="the clip to search starts at frame T, counted from 0 at 30 frames a second "
                         "(default: a moment where the hands clearly move; the output lists others)")
    ap.add_argument("--top", type=int, default=3, help="how many human clips to show (default: %(default)s)")
    ap.add_argument("--video", type=Path, default=Path("simdex_result.mp4"),
                    help="the video of the clips side by side (default: %(default)s in the current folder)")
    ap.add_argument("--json", type=Path, default=None, help="also write the result as JSON")
    ap.add_argument("--no-flow", action="store_true", help="skip Stage III")
    ap.add_argument("--paper", action="store_true",
                    help="the paper's settings: Stage II's four components with equal hand weights, "
                         "10,000 Stage I candidates, robot clips neither speed-filtered nor smoothed")
    args = ap.parse_args(argv)
    out = run(args.pool, args.episode, args.frame, args.top, args.video, flow=not args.no_flow, paper=args.paper)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
