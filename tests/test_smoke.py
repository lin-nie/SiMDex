"""End-to-end smoke test (see tests/smoke.py); skipped when the EgoDex test split is not available."""
from __future__ import annotations

import json

import pytest

import smoke


@pytest.mark.skipif(smoke.egodex_test_dir() is None, reason="EgoDex test split not found (EGODEX_DIR)")
def test_smoke_egodex(tmp_path):
    got = smoke.run(tmp_path)
    assert all(q["own_episode_first"] for q in got["queries"]), "human-to-human: a query's own episode is not first"
    want = json.loads(smoke.EXPECTED.read_text())
    assert got["stats"] == want["stats"]
    for g, w in zip(got["queries"], want["queries"]):
        assert g["query"] == w["query"]
        assert g["top"] == w["top"], f"top {smoke.TOP} changed for query {g['query']}"
    if got["robot"] is None:                      # SharpaDex season not downloaded here: human part only
        got["robot"] = want["robot"]
    else:
        assert got["robot"]["converted"] == want["robot"]["converted"]
        for g, w in zip(got["robot"]["anchors"], want["robot"]["anchors"]):
            assert g == w, f"robot anchor {g['anchor_id']}: top {smoke.TOP} changed"
    assert got == want


@pytest.mark.skipif(smoke.egodex_test_dir() is None, reason="EgoDex test split not found (EGODEX_DIR)")
def test_egodex_ids_carry_the_part_outside_the_test_split(tmp_path):
    import numpy as np

    from simdex.sources.egodex import EgoDexConfig, _convert_one

    h5 = sorted(smoke.egodex_test_dir().glob("*/0.hdf5"))[0]
    got = {}
    for split in ("test", "part1", None):                  # None: a caller that passes no split
        job = (h5, tmp_path / str(split), EgoDexConfig()) + ((split,) if split else ())
        status, _, err = _convert_one(job)
        assert status == "ok", err
        with np.load(tmp_path / str(split) / h5.parent.name / "0.simdex.npz") as z:
            meta = json.loads(str(z["meta_json"]))
        got[split] = (meta["episode_id"], meta["egodex"]["split"])
    assert got["test"] == got[None] == (f"{h5.parent.name}/0", "test")
    assert got["part1"] == (f"part1/{h5.parent.name}/0", "part1")
