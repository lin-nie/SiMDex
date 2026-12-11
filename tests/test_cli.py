"""The `simdex` command (simdex.cli), `simdex search`, the quickstart's local path and the notebook."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from simdex import cli
from simdex import pool as P
from simdex.retrieval import RetrievalConfig

from test_pool import fake_encode, synth_episode

REPO = Path(__file__).resolve().parents[1]


def test_help_and_unknown_commands(capsys):
    assert cli.main([]) == 0 and "simdex quickstart" in capsys.readouterr().out
    assert cli.main(["nonsense"]) == 2
    assert cli.main(["convert"]) == 2 and cli.main(["convert", "rosbag"]) == 2
    for cmd, mod in cli.COMMANDS.items():
        assert cli._module(mod).main is not None, cmd
    for mod in cli.CONVERTERS.values():
        assert cli._module(mod).main is not None


def test_check_command(tmp_path):
    sys.path.insert(0, str(REPO / "tools"))
    import make_example

    v = make_example.variants(make_example.make_episode())
    np.savez(tmp_path / "good.simdex.npz", **v["good"])
    assert cli.main(["check", str(tmp_path / "good.simdex.npz")]) == 0
    np.savez(tmp_path / "bad.simdex.npz", **v["error_reflection"])
    assert cli.main(["check", str(tmp_path)]) != 0


@pytest.fixture(scope="module")
def small_pool(tmp_path_factory):
    d = tmp_path_factory.mktemp("clipool")
    files = []
    for k in range(4):
        ep = synth_episode(60 + k, T=80, task=f"move the cup {['left', 'right'][k % 2]}", episode_id=f"synth/cli{k}")
        f = d / f"h{k}.simdex.npz"
        np.savez_compressed(f, **ep)
        files.append(f)
    P.build_pool(files, d / "pool", P.PoolConfig(), workers=0, encode=fake_encode)
    robot = synth_episode(9, T=70, task="move the cup to the left", episode_id="robot/cli",
                          segments=[{"start": 0, "end": 20, "text": "reach"}, {"start": 20, "end": 60, "text": "move the cup"}])
    np.savez_compressed(d / "robot.simdex.npz", **robot)
    return d


def test_search_writes_table_video_and_json(small_pool, tmp_path, capsys):
    from simdex.app import Engine
    from simdex.search import run

    eng = Engine(small_pool / "pool", None, flow=False, rcfg=RetrievalConfig(k1=200, k2=10), encode=fake_encode,
                 out_dir=tmp_path)
    res = run(small_pool / "pool", small_pool / "robot.simdex.npz", frame=None, video=tmp_path / "r.mp4", flow=False,
              engine=eng)
    out = capsys.readouterr().out
    assert "Format check: PASS" in out and "human clip" in out and res["video"] == str(tmp_path / "r.mp4")
    assert (tmp_path / "r.mp4").stat().st_size > 0 and len(res["rows"]) == 3
    from simdex.app import default_frame

    assert res["frame"] == default_frame(eng.load(small_pool / "robot.simdex.npz")) >= int(0.15 * 70)
    res = run(small_pool / "pool", small_pool / "robot.simdex.npz", frame=65, video=tmp_path / "r2.mp4", flow=False,
              engine=eng)
    assert res["frame"] == 70 - 31                       # the last frame with 30 frames after it
    json.dumps(res, default=str)


def test_quickstart_on_local_data(tmp_path):
    """Two EgoDex tasks from a local copy and a local SharpaDex season: no download."""
    from simdex import paths
    from simdex.fetch import QUICKSTART_ROBOT
    from simdex.quickstart import run

    egodex, sharpadex = paths.maybe("EGODEX_DIR"), paths.maybe("SHARPADEX_DIR")
    season = QUICKSTART_ROBOT[0]
    if egodex is None or not (Path(egodex) / "test" / "stack_unstack_cups").is_dir():
        pytest.skip("EgoDex test split not available")
    if sharpadex is None or not (Path(sharpadex) / season / "lerobot_v3.0" / "meta" / "info.json").exists():
        pytest.skip("SharpaDex season not available")
    lines = []
    s = run(tmp_path, tasks=("stack_unstack_cups", "pour"), per_task=3, video=True, flow=False, egodex_dir=egodex,
            sharpadex_dir=sharpadex, workers=2, log=lines.append)
    assert s["egodex_episodes"] == 6 and (tmp_path / "result.mp4").exists()
    assert len(s["result"]["rows"]) == 3 and (tmp_path / "quickstart.json").exists()
    again = run(tmp_path, tasks=("stack_unstack_cups", "pour"), per_task=3, video=True, flow=False, egodex_dir=egodex,
                sharpadex_dir=sharpadex, workers=2, log=lines.append)
    assert again["result"]["rows"] == s["result"]["rows"]        # the second run reuses what the first built
    assert again["times"]["pool_s"] < s["times"]["pool_s"]


def test_notebook_cells_compile():
    nb = json.loads((REPO / "notebooks" / "quickstart.ipynb").read_text())
    assert nb["nbformat"] == 4
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert any("simdex quickstart" in "".join(c["source"]) for c in code)
    for c in code:
        lines = [ln for ln in "".join(c["source"]).splitlines() if not ln.lstrip().startswith(("!", "%"))]
        compile("\n".join(lines), "cell", "exec")


def test_the_hub_notice_about_tokens_is_left_out_once():
    import logging

    cli.main(["--version"])
    log = logging.getLogger("huggingface_hub.utils._http")
    nag = log.makeRecord(log.name, logging.WARNING, __file__, 1, "You are sending unauthenticated requests to the "
                         "HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.", None, None)
    other = log.makeRecord(log.name, logging.WARNING, __file__, 1, "Retrying in 1s", None, None)
    assert not log.filter(nag) and log.filter(other)
    n = len(log.filters)
    cli.main(["--version"])
    assert len(log.filters) == n


def test_the_encoder_loads_quietly_and_leaves_progress_bars_as_they_were():
    from transformers.utils import logging as tf_logging

    from simdex import language

    before = tf_logging.is_progress_bar_enabled()
    language._model.cache_clear()
    emb = language.encode(["pour water into a cup"])
    assert emb.shape == (1, 384) and tf_logging.is_progress_bar_enabled() == before


def test_the_encoder_says_once_that_it_downloads_and_shows_no_bar(monkeypatch, capsys):
    import sentence_transformers
    from transformers.utils import logging as tf_logging

    from simdex import language

    calls = []

    class NotCached:
        def __init__(self, name, device=None, revision=None, local_files_only=False):
            calls.append((local_files_only, tf_logging.is_progress_bar_enabled()))
            if local_files_only:
                raise OSError("not in the cache")

    before = tf_logging.is_progress_bar_enabled()
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", NotCached)
    language._model.cache_clear()
    try:
        tf_logging.enable_progress_bar()
        language._model()
        assert calls == [(True, False), (False, False)]           # the cache first, then the download; no bar
        assert "downloading the sentence encoder" in capsys.readouterr().err
        assert tf_logging.is_progress_bar_enabled()               # left as it was
    finally:
        language._model.cache_clear()
        (tf_logging.enable_progress_bar if before else tf_logging.disable_progress_bar)()


def test_download_bars_only_on_a_terminal(monkeypatch):
    import io
    import os

    import huggingface_hub.utils as hub_utils

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    key = "HF_HUB_DISABLE_PROGRESS_BARS"
    monkeypatch.setenv(key, "0")                 # so that the variable is put back as it was after the test
    monkeypatch.delenv(key)
    was = hub_utils.are_progress_bars_disabled()
    try:
        hub_utils.enable_progress_bars()
        monkeypatch.setattr(sys, "stderr", Terminal())
        cli._bars_only_on_a_terminal()
        assert key not in os.environ and not hub_utils.are_progress_bars_disabled()
        monkeypatch.setattr(sys, "stderr", io.StringIO())            # a file or a pipe
        cli._bars_only_on_a_terminal()
        assert os.environ[key] == "1" and hub_utils.are_progress_bars_disabled()
        hub_utils.enable_progress_bars()
        monkeypatch.setenv(key, "0")                                 # the user's own setting decides
        cli._bars_only_on_a_terminal()
        assert os.environ[key] == "0" and not hub_utils.are_progress_bars_disabled()
    finally:
        os.environ.pop(key, None)
        (hub_utils.disable_progress_bars if was else hub_utils.enable_progress_bars)()
