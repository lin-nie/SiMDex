"""The demo's engine (simdex.app) on a small synthetic pool: uploads from bytes, uploaded videos at
another frame rate, Stage III from an uploaded video, human clips without EgoDex camera data."""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from simdex import descriptor as D
from simdex import flow as F
from simdex import pool as P
from simdex.anchors import AnchorConfig
from simdex.app import (HAND_BGR, Engine, Query, check_markdown, decode_video_bytes, default_frame,
                        motion_activity, skeleton_frames, view_axes)
from simdex.retrieval import RetrievalConfig

from test_pool import fake_encode, synth_episode

BITS = 6                                    # frame index drawn as 6 black/white blocks


def draw_video(path: Path, n: int, fps: float, seed: int, size=(160, 96)):
    """A moving box (for optical flow) and the frame index in binary in the top row."""
    rng = np.random.default_rng(seed)
    vx, vy = rng.integers(1, 4, 2) * rng.choice([-1, 1], 2)
    W, H = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for k in range(n):
        img = np.full((H, W, 3), 40, np.uint8)
        x, y = 60 + int(vx) * k % 60, 40 + int(vy) * k % 30
        cv2.rectangle(img, (x, y), (x + 24, y + 20), (230, 230, 230), -1)
        for b in range(BITS):
            img[0:16, 16 * b:16 * b + 16] = 255 if (k >> b) & 1 else 0
        vw.write(img)
    vw.release()


def frame_index(img: np.ndarray) -> int:
    return sum(1 << b for b in range(BITS) if img[2:14, 16 * b + 2:16 * b + 14].mean() > 128)


def ids_by_mirror(want: list[bool]) -> list[str]:
    out, i = [], 0
    for w in want:
        while P.mirror_draw(f"synth/app{i}", P.PoolConfig().mirror_seed) != w:
            i += 1
        out.append(f"synth/app{i}")
        i += 1
    return out


def npz_bytes(ep: dict) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **ep)
    return buf.getvalue()


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    d = tmp_path_factory.mktemp("app")
    files = []
    # four human episodes with a video (two of them mirrored in the pool), two without
    for k, eid in enumerate(ids_by_mirror([True, False, True, False, True, False])):
        ep = synth_episode(40 + k, T=90, task=f"move the cup {['left', 'right', 'up'][k % 3]}", episode_id=eid)
        if k < 4:
            meta = json.loads(ep["meta_json"])
            meta["video"] = str(d / f"human{k}.mp4")
            draw_video(Path(meta["video"]), 90, 30, k)
            ep["meta_json"] = json.dumps(meta)
        f = d / f"human{k}.simdex.npz"
        np.savez_compressed(f, **ep)
        files.append(f)
    P.build_pool(files, d / "pool", P.PoolConfig(), workers=0, encode=fake_encode)
    meta = F.build_cache(d / "pool", F.FlowConfig(), workers=1)
    assert meta["episodes"] == 4 and not meta["errors"]
    eng = Engine(d / "pool", None, flow=True, rcfg=RetrievalConfig(k1=300, k2=20), encode=fake_encode,
                 out_dir=d / "out")
    eng.tmp = d
    return eng


def robot_upload(fps: float = 30.0, T: int = 60, seed: int = 7) -> dict:
    ep = synth_episode(seed, T=T, task="move the cup to the left", episode_id="robot/upload")
    meta = json.loads(ep["meta_json"])
    meta["fps"] = fps
    meta["video"] = "/somewhere/on/the/users/machine.mp4"
    ep["meta_json"] = json.dumps(meta)
    return ep


def test_upload_from_bytes_and_search_without_video(engine):
    before = set(os.listdir(engine.out_dir))
    q = engine.upload(npz_bytes(robot_upload()), name="mine.simdex.npz")
    assert set(os.listdir(engine.out_dir)) == before                    # nothing written
    assert q.check["status"] == "PASS" and q.frames.size == 60 - D.H
    assert "video" not in q.episode["meta"]                             # a path on the user's machine
    img = engine.preview(q, int(q.frames[0]))
    assert img.ndim == 3 and img.shape[2] == 3
    res = engine.search(q, int(q.frames[10]), use_flow=True)            # no video: Stage III is skipped
    assert set(res["stage_s"]) == {1, 2}
    assert len(res["rows"]) == 3 and all(len(r) == 12 for r in res["rows"])
    assert [r[0] for r in res["rows"]] == [1, 2, 3] and all(r[-1] == "-" for r in res["rows"])
    assert all(1 <= v <= 300 for r in res["rows"] for v in r[5:11])     # Stage II ranks among the candidates
    cap = cv2.VideoCapture(res["video"])
    assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 960 and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 30
    cap.release()
    assert res["lines"][0].startswith("**#1**")


def test_failed_check_returns_the_report(engine):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import make_example

    bad = make_example.variants(make_example.make_episode())["error_reflection"]
    q = engine.upload(npz_bytes(bad), name="bad.simdex.npz")
    assert q.check["status"] == "FAIL" and q.frames.size == 0
    assert "error:" in check_markdown(q.check) and "det < 0" in check_markdown(q.check)
    q = engine.upload(b"not a zip file", name="junk.simdex.npz")
    assert q.check["status"] == "FAIL" and q.frames.size == 0


def test_uploaded_video_at_15_fps(engine, tmp_path):
    """Data and video at 15 fps: the arrays are resampled to 30 fps, so processed frame i shows video
    frame i // 2, and Stage III gets the flow between video frames, mapped like the pool's cache."""
    path = tmp_path / "robot15.mp4"
    draw_video(path, 60, 15, seed=3)
    video = decode_video_bytes(path.read_bytes())
    assert len(video) == 60 and not video.truncated
    assert [frame_index(video[i]) for i in (0, 1, 37, 59)] == [0, 1, 37, 59]
    q = engine.upload(npz_bytes(robot_upload(fps=15.0)), video=video)
    src = q.processed["source_frame"]
    assert q.processed["valid"].shape[0] == 119 and src is not None
    t = int(q.frames[20])
    shown = [frame_index(img) for img in engine.video_frames(q, t)]
    assert shown == [int(src[i]) for i in range(t, t + D.H + 1)]
    assert all(abs(int(src[i]) - i / 2) <= 0.5 for i in range(t, t + D.H + 1))      # the nearest video frame
    S = engine.upload_flow_stats(q, t)
    assert S.shape == (D.H, F.stat_size(engine.flow.cfg)) and np.isfinite(S).all()
    ref = F.video_stats(path, engine.flow.cfg)[np.asarray(src[t:t + D.H])]       # as build_cache maps it
    sim = F.similarity(F.clip_descriptor(S, engine.flow.cfg), F.clip_descriptor(ref, engine.flow.cfg),
                       engine.flow.cfg)
    assert sim > 0.98
    res = engine.search(q, t, use_flow=True)
    assert set(res["stage_s"]) == {1, 2, 3}
    assert any(r[-1] != "-" for r in res["rows"])                       # pool clips with a video are scored
    late = int(q.frames[-1])
    assert len(engine.video_frames(q, late)) == min(D.H + 1, 119 - late)


def test_short_video_gives_no_flow_instead_of_wrong_frames(engine, tmp_path):
    path = tmp_path / "short.mp4"
    draw_video(path, 20, 30, seed=4)
    q = engine.upload(npz_bytes(robot_upload()), video=decode_video_bytes(path.read_bytes()))
    S = engine.upload_flow_stats(q, 25)
    assert np.isnan(S).all()
    assert F.clip_descriptor(S, engine.flow.cfg) is None


def test_decode_video_bytes_limits(tmp_path):
    path = tmp_path / "big.mp4"
    draw_video(path, 12, 30, seed=5, size=(640, 384))
    v = decode_video_bytes(path.read_bytes(), max_frames=10, max_side=320)
    assert len(v) == 10 and v.truncated and v[0].shape == (192, 320, 3)
    with pytest.raises(Exception):
        decode_video_bytes(b"\x00" * 1000)


def test_human_frames_video_mirroring_and_drawn_fallback(engine):
    eps = engine.pool.episodes
    with_video = [e for e in eps if e.get("video")]
    mirrored = next(e for e in with_video if e["mirrored"])
    frames = engine.human_frames(mirrored, 5, True)
    assert len(frames) == D.H + 1
    assert frame_index(cv2.flip(frames[0], 1)) == 5 and frame_index(cv2.flip(frames[-1], 1)) == 5 + D.H
    plain = next(e for e in with_video if not e["mirrored"])
    assert [frame_index(x) for x in engine.human_frames(plain, 7, False)[:3]] == [7, 8, 9]
    no_video = next(e for e in eps if not e.get("video"))
    drawn = engine.human_frames(no_video, 5, False)
    assert len(drawn) == D.H + 1 and drawn[0].shape == (270, 480, 3)
    assert (drawn[0] != 24).any()                                       # something was drawn
    gone = dict(no_video, path="/nowhere/x.simdex.npz")                 # e.g. a pool copied without its files
    assert all((a == b).all() for a, b in zip(engine.human_frames(gone, 5, False), drawn))
    r = P.process_episode(Path(no_video["path"]), engine.pool_cfg, human=True)
    np.testing.assert_allclose(engine.pool.frames_p[no_video["frame_start"] + 5], r["p"][5], atol=1e-6)


def test_view_axes_follow_the_hands():
    T = 10
    R = np.zeros((T, 2, 3, 3))
    R[:] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # fingers along +y, palm down
    fwd, up = view_axes(R, np.ones((T, 2), bool))
    np.testing.assert_allclose(fwd, R[0, 0][:, 0], atol=1e-9)
    np.testing.assert_allclose(up, [0.0, 0.0, 1.0], atol=1e-9)
    R2 = R.copy()                                                        # palms facing each other
    R2[:, 0] = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    R2[:, 1] = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    fwd2, up2 = view_axes(R2, np.ones((T, 2), bool))
    assert abs(fwd2 @ up2) < 1e-9 and abs(np.linalg.norm(up2) - 1) < 1e-9
    wp = np.zeros((40, 2, 3))
    ft = np.zeros((40, 2, 5, 3)) + np.array([0.1, 0.0, 0.0])
    img = skeleton_frames(wp, ft, np.ones((40, 2), bool), 0, axes=(fwd, up))
    assert len(img) == D.H + 1


def test_drawn_hands_fit_the_tile():
    """Hands far apart, high and low: everything is drawn inside the tile, below the tile's name."""
    rng = np.random.default_rng(0)
    T = 40
    wp = np.zeros((T, 2, 3))
    wp[:, 0] = [0.4, 0.45, 0.3]                                          # left hand far left and high
    wp[:, 1] = [0.5, -0.5, -0.2]                                         # right hand far right and low
    wp += np.linspace(0, 0.2, T)[:, None, None] * rng.normal(size=3)
    ft = wp[:, :, None] + np.array([0.12, 0.0, 0.0]) + rng.normal(0, 0.03, (T, 2, 5, 3))
    img = skeleton_frames(wp, ft, np.ones((T, 2), bool), 0, axes=None, title="t")
    for frame in img:
        assert (frame[:28] == 24).all()                                  # tile name area left empty
        for bgr in HAND_BGR:                                             # both wrists are drawn
            assert (frame == np.array(bgr, np.uint8)).all(-1).any()
    big = skeleton_frames(wp * 10, ft * 10, np.ones((T, 2), bool), 0, title="t")
    assert all((frame[:28] == 24).all() for frame in big)


def test_old_result_videos_are_removed(engine):
    old = engine.out_dir / "result_1.mp4"
    old.write_bytes(b"x")
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    q = engine.upload(npz_bytes(robot_upload()))
    engine.search(q, int(q.frames[0]), use_flow=False)
    assert not old.exists()


def test_page_builds(engine):
    gr = pytest.importorskip("gradio")
    from simdex.app import build_ui, prompt_text

    demo = build_ui(engine)
    assert isinstance(demo, gr.Blocks)
    assert "simdex_check.py" in prompt_text() and not prompt_text().startswith("#")


def test_page_citation_is_the_readme_one_and_tiles_take_a_class():
    from simdex.app import CITATION, cards_html

    assert CITATION.startswith("@misc{") and CITATION in (Path(__file__).resolve().parents[1] / "README.md").read_text()
    tile = {"robot": True, "video": "a.mp4", "poster": "a.jpg", "title": "Robot", "text": "x", "meta": "m"}
    assert cards_html([tile], "sx-one").startswith('<div class="sx-cards sx-one"><figure class="sx-card sx-robot">')
    assert cards_html([tile]).startswith('<div class="sx-cards"><figure')


def _moving_query(speed: np.ndarray, segments: list[dict]) -> Query:
    """One hand whose wrist moves along x at speed[t] metres per frame; the other hand is not tracked."""
    T = speed.size
    wp = np.zeros((T, 2, 3))
    wp[:, 0, 0] = np.concatenate([[0.0], np.cumsum(speed[:-1])])
    wr = np.broadcast_to(np.eye(3), (T, 2, 3, 3)).copy()
    valid = np.zeros((T, 2), bool)
    valid[:, 0] = True
    r = {"wrist_pos": wp, "wrist_rot": wr, "p": np.zeros((T, 2, 15)), "valid": valid}
    frames = np.arange(T - D.H)
    return Query({"meta": {"segments": segments}}, "test", frames, processed=r)


def test_motion_activity_sums_the_moving_hand():
    q = _moving_query(np.full(100, 0.01), [])
    act = motion_activity(q.processed)
    np.testing.assert_allclose(act[:100 - D.H], 0.01 * D.H)             # 30 steps of 1 cm, one hand
    assert np.isnan(act[100 - D.H:]).all()                              # no whole clip left


def test_default_frame_skips_the_start_and_the_return_to_rest():
    speed = np.zeros(600)
    speed[:60] = 0.02                                                   # fast reach from rest
    speed[200:400] = 0.01                                               # working in the main sub-task
    speed[450:560] = 0.002
    speed[560:] = 0.03                                                  # fast return to rest, no sub-task
    segs = [{"start": 0, "end": 100, "text": "reach"}, {"start": 100, "end": 450, "text": "work"},
            {"start": 450, "end": 560, "text": "place"}]
    t = default_frame(_moving_query(speed, segs))
    assert 200 <= t and t + D.H <= 400                                  # inside the working part
    assert abs(t - (100 + 450 - D.H) / 2) <= 1                          # the moving clip nearest the middle
    still = speed.copy()
    still[200:400] = 0.0                                                # the main sub-task does not move
    t2 = default_frame(_moving_query(still, segs))
    assert 450 <= t2 and t2 + D.H <= 560                                # the next sub-task that moves
    t3 = default_frame(_moving_query(speed, []))                        # no sub-tasks: middle 70%, most motion
    assert int(0.15 * 600) <= t3 and t3 + D.H < 600 - int(0.15 * 600) and speed[t3] > 0


def test_moving_frames_are_apart_in_time_order_and_skip_the_ends():
    from simdex.app import moving_frames

    speed = np.full(600, 0.001)
    speed[:50] = 0.05                                                   # fast reach from rest: an end
    speed[150:200] = 0.02
    speed[300:330] = 0.03
    speed[420:470] = 0.015
    f = moving_frames(_moving_query(speed, []), n=4, sep=45)
    assert f == sorted(f) and len(f) == 3 and all(b - a >= 45 for a, b in zip(f, f[1:]))
    assert all(int(0.1 * 600) <= x and x + D.H < 600 - int(0.1 * 600) for x in f)
    assert [lo <= x + D.H // 2 < hi for x, (lo, hi) in zip(f, [(130, 220), (280, 350), (400, 490)])] == [True] * 3
    assert moving_frames(_moving_query(np.zeros(600), []), n=4) == []   # nothing moves more than usual


def test_featured_example_opens_with_its_result(engine, tmp_path):
    ex = tmp_path / "examples"
    ex.mkdir()
    for k, eid in enumerate(["robot/a", "robot/b"]):
        ep = synth_episode(70 + k, T=80, task="move the cup", episode_id=eid)
        np.savez_compressed(ex / f"r{k}.simdex.npz", **ep)
    eng = Engine(engine.tmp / "pool", ex, flow=False, rcfg=RetrievalConfig(k1=300, k2=20), encode=fake_encode,
                 out_dir=tmp_path / "out", featured="robot/b")
    assert eng.example_labels() == ["robot/b", "robot/a"] and eng.featured == "robot/b"
    q, res = eng.featured_result()
    assert q.label == "robot/b" and res["frame"] == default_frame(q) and Path(res["video"]).name == "featured.mp4"
    assert eng.featured_result()[1] is res                              # computed once
    eng._clean_outputs()
    assert Path(res["video"]).exists()                                  # not removed with old results
    assert Engine(engine.tmp / "pool", ex, flow=False, encode=fake_encode, out_dir=tmp_path / "o2").featured == "robot/a"


def test_mirrored_clips_flipped_or_as_recorded(engine, tmp_path):
    eps = [e for e in engine.pool.episodes if e.get("video") and e["mirrored"]]
    e = eps[0]
    flipped, how = engine.human_clip(e, 5, True)
    assert how == "flipped" and frame_index(cv2.flip(flipped[0], 1)) == 5
    asis = Engine(engine.tmp / "pool", None, flow=False, encode=fake_encode, out_dir=tmp_path, flip_mirrored=False,
                  human_view="video")
    frames, how = asis.human_clip(e, 5, True)
    assert how == "as recorded" and frame_index(frames[0]) == 5
    drawn = Engine(engine.tmp / "pool", None, flow=False, encode=fake_encode, out_dir=tmp_path, human_view="drawn")
    assert drawn.human_clip(e, 5, True)[1] == "drawn"
    q = asis.upload(npz_bytes(robot_upload()))
    res = asis.search(q, int(q.frames[10]), use_flow=False)
    notes = [line for line, b in zip(res["lines"], res["best"]) if b["mirrored"] and res["shown"][res["best"].index(b)] == "as recorded"]
    assert all("shown as recorded" in line for line in notes)


def test_mp4_writer_any_rate_and_odd_size(tmp_path):
    from simdex.viz import Mp4Writer, write_mp4

    write_mp4([np.full((95, 161, 3), k * 20, np.uint8) for k in range(5)], tmp_path / "odd.mp4", fps=29.97)
    cap = cv2.VideoCapture(str(tmp_path / "odd.mp4"))
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (162, 96)
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 5 and abs(cap.get(cv2.CAP_PROP_FPS) - 29.97) < 0.01
    with Mp4Writer(tmp_path / "k.mp4", fps=30, keyint=10) as w:
        for k in range(40):
            w.write(np.full((48, 64, 3), 128, np.uint8))
    import av

    with av.open(str(tmp_path / "k.mp4")) as c:
        keys = [i for i, f in enumerate(c.decode(video=0)) if f.key_frame]
    assert len(keys) >= 4 and max(np.diff(keys)) <= 10                  # a key frame at least every 10 frames


def test_plain_words_for_hands_and_times():
    from simdex.app import clock, episode_words, hand_words, main_hands, plain_label

    assert plain_label("empty_dustpan_into_bin / episode 20") == "Empty dustpan into bin, episode 20"
    assert episode_words("sweep_dustpan/4") == ("Sweep dustpan", "4")
    assert clock(0) == "0.0–1.0 s" and clock(2086) == "69.5–70.5 s"
    # one hand moves 20 cm, the other 1 cm: the first drives the match; comparable paths: both hands
    assert main_hands({"anchor_hands": "LR", "anchor_path_L": 0.2, "anchor_path_R": 0.01}) == "L"
    assert main_hands({"anchor_hands": "LR", "anchor_path_L": 0.1, "anchor_path_R": 0.08}) == "LR"
    assert main_hands({"anchor_hands": "R", "anchor_path_R": 0.0}) == "R"
    assert hand_words("L") == "left hand" and hand_words("L", mirrored=True) == "right hand"
    assert hand_words("LR", mirrored=True) == "both hands"


def test_result_tiles_precompute_and_reload(engine, tmp_path):
    """Precomputed example results: written once, read back with absolute paths, shown as tiles whose
    captions are escaped and whose clips are files the page can fetch."""
    from simdex.app import cards_html, load_precomputed

    ex = tmp_path / "examples"
    ex.mkdir()
    for k, eid in enumerate(["robot/a", "robot/b"]):
        np.savez_compressed(ex / f"r{k}.simdex.npz", **synth_episode(80 + k, T=80, task="move <the> cup", episode_id=eid))
    eng = Engine(engine.tmp / "pool", ex, flow=False, rcfg=RetrievalConfig(k1=300, k2=20), encode=fake_encode,
                 out_dir=tmp_path / "out", featured="robot/b", human_view="video", flip_mirrored=False)
    index = eng.precompute(tmp_path / "pre", log=lambda *_: None)
    assert set(index) == {"robot/a", "robot/b"} and (tmp_path / "pre" / "header.webp").exists()
    pre = load_precomputed(tmp_path / "pre")
    entry = pre["robot/b"]
    assert len(entry["cards"]) == 4 and entry["cards"][0]["robot"] and len(entry["rows"]) == 3
    assert all(Path(c["video"]).exists() and Path(c["poster"]).exists() for c in entry["cards"])
    assert entry["frame"] == default_frame(eng.example("robot/b"))
    q = eng.example("robot/b")
    live = eng.search(q, entry["frame"], use_flow=False, media="cards")
    assert [[b["human_episode"], int(b["human_t"]), bool(b["mirrored"])] for b in live["best"]] == entry["best"]
    again = Engine(engine.tmp / "pool", ex, flow=False, rcfg=RetrievalConfig(k1=300, k2=20, threads=2),
                   encode=fake_encode, out_dir=tmp_path / "o2", precomputed=tmp_path / "pre")
    assert again.precomputed_dir == tmp_path / "pre" and set(again.precomputed) == {"robot/a", "robot/b"}
    assert Path(again.thumbnail("robot/a")) == tmp_path / "pre" / "robot_a" / "thumb.jpg"
    # made with other settings (here the paper's): the page searches instead of showing them as its own
    paper = Engine(engine.tmp / "pool", ex, flow=False, rcfg=RetrievalConfig.paper(k1=300, k2=20),
                   encode=fake_encode, out_dir=tmp_path / "o3", precomputed=tmp_path / "pre")
    assert paper.precomputed == {} and paper.precomputed_dir == tmp_path / "pre"
    assert Path(paper.thumbnail("robot/a")).parent == tmp_path / "o3"
    raw = Engine(engine.tmp / "pool", ex, flow=False, rcfg=RetrievalConfig(k1=300, k2=20), encode=fake_encode,
                 out_dir=tmp_path / "o5", precomputed=tmp_path / "pre", acfg=AnchorConfig.paper())
    assert raw.precomputed == {}                                        # robot clips prepared otherwise (D19)
    # a folder written before the settings were recorded was made with the defaults
    page = json.loads((tmp_path / "pre" / "index.json").read_text())
    del page["search_settings"]
    (tmp_path / "pre" / "index.json").write_text(json.dumps(page))
    old = Engine(engine.tmp / "pool", ex, flow=False, encode=fake_encode, out_dir=tmp_path / "o4",
                 precomputed=tmp_path / "pre")
    assert set(old.precomputed) == {"robot/a", "robot/b"}
    page = cards_html(entry["cards"])
    assert page.count("<video") == 4 and "/gradio_api/file=" in page and "<the>" not in page
    assert "muted" in page and "playsinline" in page and "poster=" in page


def test_examples_listed_first_open_at_their_frames_and_the_animation_shows_pairs_in_turn(engine, tmp_path):
    """Examples listed right after the featured one and opening at a given frame; precompute uses those
    frames, records them in index.json (which a page engine reads back), and writes an animation of two
    captioned pairs, one after the other."""
    from PIL import Image

    from simdex.app import caption_band, load_precomputed, shown_frames

    ex = tmp_path / "examples"
    ex.mkdir()
    for k, eid in enumerate(["robot/a", "robot/b", "robot/c"]):
        np.savez_compressed(ex / f"r{k}.simdex.npz", **synth_episode(90 + k, T=80, task="move the cup", episode_id=eid))
    eng = Engine(engine.tmp / "pool", ex, flow=False, rcfg=RetrievalConfig(k1=300, k2=20), encode=fake_encode,
                 out_dir=tmp_path / "out", featured="robot/b", human_view="video", flip_mirrored=False,
                 first=["robot/c", "robot/b", "nope"], start_frames={"robot/c": 20, "robot/b": 33, "nope": 1})
    assert eng.example_labels() == ["robot/b", "robot/c", "robot/a"]
    assert eng.start_frames == {"robot/c": 20, "robot/b": 33}
    qa, qb = eng.example("robot/a"), eng.example("robot/b")
    assert eng.start_frame(qb) == int(qb.frames[np.argmin(np.abs(qb.frames - 33))])
    assert eng.start_frame(qa) == default_frame(qa)

    eng.precompute(tmp_path / "pre", header=[("robot/b", "Robot: b", ""), ("robot/c", "", "Human: c")],
                   log=lambda *_: None)
    page = json.loads((tmp_path / "pre" / "index.json").read_text())
    assert page["featured"] == "robot/b" and page["first"] == ["robot/c", "robot/b"]
    assert page["start_frames"] == {"robot/c": 20, "robot/b": 33}
    assert [h[0] for h in page["header"]] == ["robot/b", "robot/c"]
    assert page["header"][0][1] == "Robot: b" and page["header"][0][2].startswith("Human: ")   # made from the task
    assert page["header"][1][1].startswith("Robot: ") and page["header"][1][2] == "Human: c"
    pre = load_precomputed(tmp_path / "pre")
    assert pre["robot/b"]["frame"] == eng.start_frame(qb) and pre["robot/a"]["frame"] == default_frame(qa)
    with Image.open(tmp_path / "pre" / "header.webp") as im:
        total = 0
        for k in range(im.n_frames):
            im.seek(k)
            im.load()                                                       # the frame's duration is read here
            total += im.info["duration"]
        assert im.size == (2 * 320 + 48, 180 + 4 + 40)
    assert shown_frames(D.H + 1) == list(range(D.H + 1))               # 15 a second at half speed: every frame
    assert len(shown_frames(D.H + 1, fps=10)) == 21 and shown_frames(D.H + 1, fps=10)[:4] == [0, 2, 3, 5]
    assert total == 2 * 31 * 67 + 2 * 600                               # both pairs, each held at its end

    again = Engine(engine.tmp / "pool", ex, flow=False, encode=fake_encode, out_dir=tmp_path / "o2",
                   featured="robot/b", precomputed=tmp_path / "pre")
    assert again.example_labels() == ["robot/b", "robot/c", "robot/a"] and again.start_frames == page["start_frames"]
    band = caption_band("a caption much too long for the band " * 4, (120, 24))
    assert band.shape == (24, 120, 4) and band[12, 60, 3] > 0 and band[0, 0, 3] == 0   # rounded corners


def test_egodex_episode_ids_are_unique_across_parts_and_read_plainly():
    from simdex.app import episode_words
    from simdex.sources.egodex import episode_id

    parts = ("test", "part1", "part2", "part3", "part4", "part5", "extra")
    ids = {episode_id("assemble_gears", "0", p) for p in parts}     # task names recur across parts
    assert len(ids) == len(parts) and "assemble_gears/0" in ids     # the test split keeps its IDs
    assert episode_words("sweep_dustpan/4") == ("Sweep dustpan", "4")
    assert episode_words("part2/sweep_dustpan/4") == ("Sweep dustpan", "4 (part2)")


def test_split_egodex_episode_ids_for_fetching():
    from simdex.fetch import split_episode_id

    assert split_episode_id("sweep_dustpan/4") == ("test", "sweep_dustpan", "4")
    assert split_episode_id("part2/sweep_dustpan/4") == ("part2", "sweep_dustpan", "4")
    with pytest.raises(ValueError):
        split_episode_id("sweep_dustpan")
