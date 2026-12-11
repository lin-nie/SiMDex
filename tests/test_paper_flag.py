"""--paper on every command that has it: each one, run on a small pool, searches with the paper's
settings, written out here once more (Sec. 3 and App. A-B; DEVIATIONS.md, "The paper's settings"),
and prepares robot clips as the paper does: no speed filter and no smoothing (D19)."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from simdex import anchors as AN
from simdex import app as A
from simdex import language
from simdex import mine as M
from simdex import pool as P
from simdex import selfcheck as S

from test_pool import fake_encode, synth_episode

PAPER = {"kappa": 60.0, "w_pose": 0.5, "w_lang": 0.5, "k1": 10_000, "k2": 100, "k1_fraction": 0.0,
         "components": ("wr", "ft", "tr", "rot"), "hand_weighting": "equal"}


def paper_like(cfg) -> bool:
    return all(getattr(cfg, k) == v for k, v in PAPER.items())


def paper_robot(pcfg) -> bool:
    """The settings a robot clip was processed with (a PoolConfig) are the paper's: no wrist-speed filter,
    no smoothing, no mirroring."""
    return pcfg.max_wrist_speed is None and pcfg.smooth_window == 0 and not pcfg.mirror


def ids_mirrored(want: list[bool]) -> list[str]:
    out, i = [], 0
    for w in want:
        while P.mirror_draw(f"synth/paper{i}", P.PoolConfig().mirror_seed) != w:
            i += 1
        out.append(f"synth/paper{i}")
        i += 1
    return out


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    d = tmp_path_factory.mktemp("paper")
    (d / "human").mkdir()
    for k, eid in enumerate(ids_mirrored([True, False, True, False])):
        np.savez_compressed(d / "human" / f"h{k}.simdex.npz",
                            **synth_episode(200 + k, T=90, task="move the cup to the left", episode_id=eid))
    (d / "robot").mkdir()
    np.savez_compressed(d / "robot" / "r.simdex.npz",
                        **synth_episode(300, T=80, task="move the cup", episode_id="robot/a"))
    P.build_pool(sorted((d / "human").glob("*.simdex.npz")), d / "pool", P.PoolConfig(), workers=0,
                 encode=fake_encode)
    return d


@pytest.fixture
def seen(monkeypatch):
    """The settings every Stage I call gets; the language model replaced by fake_encode."""
    out = []
    for mod in (M, S):
        real = mod.stage1

        def spy(pool, a, cfg, *args, _real=real, **kw):
            out.append(cfg)
            return _real(pool, a, cfg, *args, **kw)

        monkeypatch.setattr(mod, "stage1", spy)
    monkeypatch.setattr(language, "encode", lambda texts, **kw: fake_encode(texts))
    return out


@pytest.fixture
def robot_steps(monkeypatch):
    """The settings every robot clip is processed with: for the search (simdex.anchors) and for the page
    (simdex.app: the frames it can start from, the drawn hands)."""
    out = []
    for mod in (AN, A):
        real = mod.process_episode

        def spy(path, cfg, human=True, _real=real):
            if not human:
                out.append(cfg)
            return _real(path, cfg, human=human)

        monkeypatch.setattr(mod, "process_episode", spy)
    return out


def test_settings_written_out_are_the_papers():
    assert paper_like(A.RetrievalConfig.paper())
    assert not paper_like(A.RetrievalConfig())
    assert paper_robot(AN.AnchorConfig.paper().pool_config())
    assert not paper_robot(AN.AnchorConfig().pool_config())
    assert AN.AnchorConfig.paper(stride=7).stride == 7


@pytest.mark.parametrize("paper", [True, False])
def test_search(small, seen, robot_steps, tmp_path, paper):
    from simdex import search

    assert search.main([str(small / "robot" / "r.simdex.npz"), "--pool", str(small / "pool"), "--no-flow",
                        "--video", str(tmp_path / "v.mp4"), "--json", str(tmp_path / "r.json")]
                       + (["--paper"] if paper else [])) == 0
    assert seen and all(paper_like(c) == paper for c in seen)
    assert len(robot_steps) >= 2 and all(paper_robot(c) == paper for c in robot_steps)   # the page and the search
    if not paper:
        assert all(c == AN.AnchorConfig().pool_config() for c in robot_steps)           # filtered and smoothed
    rows = json.loads((tmp_path / "r.json").read_text())["rows"]
    assert rows and all((r[9] == "-" and r[10] == "-") == paper for r in rows)   # how far, language: not counted


def test_mine(small, seen, robot_steps, tmp_path):
    assert M.main(["--pool", str(small / "pool"), "--episode", str(small / "robot" / "r.simdex.npz"),
                   "--frames", "10,30", "--paper", "--out", str(tmp_path / "run")]) == 0
    assert len(seen) == 2 and all(paper_like(c) for c in seen)
    assert robot_steps and all(paper_robot(c) for c in robot_steps)
    run = json.loads((tmp_path / "run" / "run.json").read_text())
    rc = run["retrieval_config"]
    assert all(rc[k] == (list(v) if isinstance(v, tuple) else v) for k, v in PAPER.items())
    assert run["anchor_config"] == {"stride": 1, "max_wrist_speed": None, "smooth_window": 0, "smooth_order": 2}


def test_selfcheck(small, seen, capsys):
    S.main([str(small / "pool"), "--n", "4", "--paper"])               # each query also shifted a few frames
    paper = A.RetrievalConfig.paper()
    assert all(c == paper or c == S.motion_only(paper) for c in seen)  # and once without language, by design
    assert sum(c == paper for c in seen) >= 4
    rc = json.loads(capsys.readouterr().out)["config"]
    assert all(rc[k] == (list(v) if isinstance(v, tuple) else v) for k, v in PAPER.items())


@pytest.mark.parametrize("command", ["app", "demo"])
def test_app_and_demo(small, seen, robot_steps, monkeypatch, tmp_path, command):
    engines = []
    monkeypatch.setattr(A, "build_ui", lambda engine, **kw: engines.append(engine))
    monkeypatch.setattr(A, "launch", lambda *a, **kw: None)
    if command == "app":
        assert A.main(["--pool", str(small / "pool"), "--examples", str(small / "robot"), "--paper", "--no-flow"]) == 0
    else:
        from simdex import demo

        monkeypatch.setattr(demo, "prepare", lambda *a, **kw: {
            "pool_dir": small / "pool", "robot_dir": small / "robot", "robot_label": "robot/a", "use_flow": False})
        assert demo.main(["--paper", "--out", str(tmp_path)]) == 0
    assert len(engines) == 1 and paper_like(engines[0].rcfg)
    assert engines[0].acfg == AN.AnchorConfig.paper()
    assert seen and all(paper_like(c) for c in seen)                     # the opening example's search
    assert len(robot_steps) >= 2 and all(paper_robot(c) for c in robot_steps)


def test_pool_keeps_left_and_right_in_mirrored_instructions(small, monkeypatch, tmp_path):
    monkeypatch.setattr(language, "encode", lambda texts, **kw: fake_encode(texts))
    src = tmp_path / "src"
    shutil.copytree(small / "human", src)
    for flag, word in (([], "right"), (["--paper"], "left")):
        out = tmp_path / ("paper" if flag else "default")
        assert P.main(["--src", str(src), "--out", str(out), "--workers", "0", *flag]) == 0
        pool = P.Pool(out)
        mirrored = [e for e in pool.episodes if e["mirrored"]]
        assert len(mirrored) == 2
        for e in pool.episodes:
            i = int(np.nonzero(np.asarray(pool.sample_episode) == pool.episodes.index(e))[0][0])
            text = pool.texts[int(pool.sample_text[i, 0])]
            assert text == ("move the cup to the " + (word if e["mirrored"] else "left")), (flag, e["mirrored"], text)
