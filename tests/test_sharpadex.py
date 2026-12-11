"""Unit tests of the SharpaDex converter (simdex.sources.sharpadex) on hand-made data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simdex.geometry import is_rotation
from simdex.sources import sharpadex as SD

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import simdex_check  # noqa: E402


def _hands():
    try:
        return SD.WaveHands()
    except Exception as exc:  # noqa: BLE001 - no network and no cached URDF
        pytest.skip(f"Wave URDF not available: {exc!r}")


def test_instruction_and_subtask_text():
    task = ("Task: Paper Stapling | Instruction: Pick up the stapler. Then staple the paper. "
            "| Scene: A sheet of paper. | Success: It is stapled.")
    assert SD.instruction(task) == "Pick up the stapler. Then staple the paper."
    assert SD.instruction("Fold the towel.") == "Fold the towel."
    assert SD.clean_subtask("Pick up the stapler with the right hand. | Skill: pick") == \
        "Pick up the stapler with the right hand."


def test_segments_from_labels():
    labels = np.array([6, 6, 0, 0, 0, 1, 1, 6, 6, 0])
    texts = {0: "A. | Skill: pick", 1: "B. | Skill: place", 6: "Task: T | Instruction: I"}
    segs = SD.segments_from_labels(labels, texts, task_text_ids={6})
    assert segs == [{"start": 2, "end": 5, "text": "A."}, {"start": 5, "end": 7, "text": "B."},
                    {"start": 9, "end": 10, "text": "A."}]


def test_tcp_to_canonical_axes():
    assert is_rotation(SD.C_TCP)
    x, y, z = SD.C_TCP.T                     # canonical axes in TCP coordinates
    np.testing.assert_array_equal(x, [0, 0, 1])    # toward the fingers = TCP +Z
    np.testing.assert_array_equal(z, [1, 0, 0])    # out of the palm = TCP +X
    np.testing.assert_array_equal(y, [0, -1, 0])


def test_wave_zero_pose_in_canonical_frame():
    hands = _hands()
    for side, sign in (("left", 1.0), ("right", -1.0)):
        p = hands.fingertips(side, np.zeros((1, 22)))[0] @ SD.C_TCP        # canonical local, (5, 3)
        assert (p[:, 0] > 0.08).all()                                       # every fingertip ahead of the wrist
        assert sign * p[0, 1] > 0.05                                         # thumb on its side
        assert sign * (p[1, 1] - p[4, 1]) > 0                               # index on the thumb side of the little finger
        q = np.zeros((1, 22))
        q[0, [5, 9, 13, 18]] = 1.2                                          # MCP flexion of the four fingers
        pf = hands.fingertips(side, q)[0] @ SD.C_TCP
        assert (pf[1:, 2] > p[1:, 2] + 0.03).all()                          # flexed fingers move to the palm side (+z)


def _fake_season(root: Path, T=(40, 30)):
    """A two-episode LeRobot v3.0 season with the columns the converter reads."""
    import pandas as pd

    meta = root / "lerobot_v3.0" / "meta"
    (meta / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "lerobot_v3.0" / "data" / "chunk-000").mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"fps": 30, "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"}))
    pd.DataFrame({"task_index": [0], "task": ["Task: Toy | Instruction: Move the cube. | Scene: x | Success: y"]}).to_parquet(meta / "tasks.parquet")
    pd.DataFrame({"subtask_index": [0, 1], "subtask": ["Grasp the cube. | Skill: pick",
                                                       "Task: Toy | Instruction: Move the cube. | Scene: x | Success: y"]}).to_parquet(meta / "subtasks.parquet")
    rng = np.random.default_rng(0)
    rows, eps, start = [], [], 0
    for e, n in enumerate(T):
        for t in range(n):
            state = np.zeros(65)
            state[7:29] = rng.uniform(0, 0.5, 22)
            state[36:58] = rng.uniform(0, 0.5, 22)
            tcp = np.r_[0.4, 0.2, 0.1 + 0.001 * t, rng.normal(0, 0.5, 3), 0.4, -0.2, 0.1, rng.normal(0, 0.5, 3)]
            rows.append({"episode_index": e, "frame_index": t, "timestamp": t / 30, "observation.state": state.astype(np.float32),
                         "observation.state.tcp_pose": tcp.astype(np.float32), "subtask_index": 0 if 5 <= t < 15 else 1,
                         "task_index": 0})
        eps.append({"episode_index": e, "length": n, "data/chunk_index": 0, "data/file_index": 0,
                    "dataset_from_index": start, "dataset_to_index": start + n})
        start += n
    pd.DataFrame(rows).to_parquet(root / "lerobot_v3.0" / "data" / "chunk-000" / "file-000.parquet")
    pd.DataFrame(eps).to_parquet(meta / "episodes" / "chunk-000" / "file-000.parquet")
    return rows


def test_convert_season_end_to_end(tmp_path):
    hands = _hands()
    season = tmp_path / "src" / "toy_task" / "season_A"
    rows = _fake_season(season)
    rep = SD.convert_season(season, tmp_path / "out", hands)
    assert rep["written"] == 2 and not rep["issues"]
    f = tmp_path / "out" / "toy_task" / "season_A" / "episode_000000.simdex.npz"
    z = np.load(f)
    meta = json.loads(str(z["meta_json"]))
    assert meta["episode_id"] == "toy_task/season_A/000000"
    assert meta["task"] == "Move the cube."
    assert meta["segments"] == [{"start": 5, "end": 15, "text": "Grasp the cube."}]
    r = rows[7]
    tcp = r["observation.state.tcp_pose"].astype(np.float64)
    np.testing.assert_allclose(z["wrist_pos"][7, 0], tcp[:3], atol=1e-6)
    R = Rotation.from_rotvec(tcp[3:6]).as_matrix()
    np.testing.assert_allclose(z["wrist_rot"][7, 0], R @ SD.C_TCP, atol=1e-5)
    tips = tcp[:3] + hands.fingertips("left", r["observation.state"][7:29][None].astype(np.float64))[0] @ R.T
    np.testing.assert_allclose(z["fingertips"][7, 0], tips, atol=1e-5)
    assert z["valid"].all()
    assert simdex_check.check_episode(f)["status"] == "PASS"


def test_the_video_path_is_absolute_when_the_folders_are_given_relative(tmp_path, monkeypatch):
    """The format reads a relative video path from the file's folder, so the converter writes an absolute one."""
    _fake_season(tmp_path / "src" / "toy_task" / "season_A")
    monkeypatch.chdir(tmp_path)
    assert SD.convert_season(Path("src/toy_task/season_A"), Path("out"), _hands())["written"] == 2
    meta = json.loads(str(np.load(tmp_path / "out" / "toy_task" / "season_A" / "episode_000001.simdex.npz")["meta_json"]))
    video = Path(meta["video"])
    assert video.is_absolute()
    assert video == (tmp_path / "src" / "toy_task" / "season_A" / "lerobot_v2.1" / "videos" / "chunk-000"
                     / "observation.images.head_left" / "episode_000001.mp4").resolve()
