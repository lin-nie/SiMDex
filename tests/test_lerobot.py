"""Generic LeRobot + URDF converter: a synthetic hand with known geometry, both LeRobot layouts,
mimic joints, the wrist-axes estimate, and (when the data is here) SharpaDex and Humanoid Everyday."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from simdex.sources import lerobot as L
from simdex.urdf import URDF, estimate_wrist_axes

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import simdex_check  # noqa: E402

# Right hand, open, in the canonical wrist frame: knuckles at x = 0.09, tips further along +x.
KNUCKLE_Y = {"thumb": -0.07, "index": -0.025, "middle": 0.0, "ring": 0.02, "little": 0.04}
LENGTH = {"thumb": 0.06, "index": 0.09, "middle": 0.10, "ring": 0.09, "little": 0.07}
C = np.array([[0.0, 0.0, 1.0],      # columns: canonical x, y, z in hand-link coordinates (as for SharpaDex)
              [0.0, -1.0, 0.0],
              [1.0, 0.0, 0.0]])
CURL_AXIS = np.array([0.0, -1.0, 0.0])  # canonical: positive angles curl toward +z (the palm)
MIMIC = 0.8


def _xyz(v):
    return " ".join(f"{x:.6f}" for x in v)


def synthetic_urdf(path: Path, mcp_upper: float = 1.6) -> Path:
    """base -(arm_yaw about z)-> arm -(fixed, 0.3 m)-> hand; five fingers with a mimic distal joint."""
    ax = C @ CURL_AXIS
    parts = ['<robot name="synth">', '<link name="base"/>', '<link name="arm"/>', '<link name="hand"/>',
             '<joint name="arm_yaw" type="revolute"><parent link="base"/><child link="arm"/>'
             '<origin xyz="0 0 0.5" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>',
             '<joint name="wrist" type="fixed"><parent link="arm"/><child link="hand"/>'
             '<origin xyz="0.3 0 0" rpy="0 0 0"/></joint>']
    for f, y in KNUCKLE_Y.items():
        half = LENGTH[f] / 2
        parts += [f'<link name="{f}_prox"/>', f'<link name="{f}_dist"/>', f'<link name="{f}_tip"/>',
                  f'<joint name="{f}_mcp" type="revolute"><parent link="hand"/><child link="{f}_prox"/>'
                  f'<origin xyz="{_xyz(C @ [0.09, y, 0])}" rpy="0 0 0"/><axis xyz="{_xyz(ax)}"/>'
                  f'<limit lower="0" upper="{mcp_upper}"/></joint>',
                  f'<joint name="{f}_pip" type="revolute"><parent link="{f}_prox"/><child link="{f}_dist"/>'
                  f'<origin xyz="{_xyz(C @ [half, 0, 0])}" rpy="0 0 0"/><axis xyz="{_xyz(ax)}"/>'
                  f'<limit lower="0" upper="1.6"/><mimic joint="{f}_mcp" multiplier="{MIMIC}" offset="0"/></joint>',
                  f'<joint name="{f}_tipj" type="fixed"><parent link="{f}_dist"/><child link="{f}_tip"/>'
                  f'<origin xyz="{_xyz(C @ [half, 0, 0])}" rpy="0 0 0"/></joint>']
    parts.append("</robot>")
    path.write_text("\n".join(parts))
    return path


def rot_about(axis, a):
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def expected_tip(f: str, theta: float) -> np.ndarray:
    """Tip of finger f in the canonical wrist frame for MCP angle theta (closed form)."""
    half = LENGTH[f] / 2
    R1 = rot_about(CURL_AXIS, theta)
    R2 = rot_about(CURL_AXIS, MIMIC * theta)
    return np.array([0.09, KNUCKLE_Y[f], 0.0]) + R1 @ (np.array([half, 0, 0]) + R2 @ np.array([half, 0, 0]))


FINGERS = ("thumb", "index", "middle", "ring", "little")


def synthetic_state(T: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(T) / 30.0
    yaw = 0.4 * np.sin(2 * t + rng.uniform(0, 3))
    n = 0.5 + 0.5 * np.cos(3 * t[:, None] + rng.uniform(0, 3, 5)[None])   # 1 = open
    n[0] = 1.0                                                            # frame 0: open hand
    yaw[0] = 0.0
    return np.concatenate([yaw[:, None], n], axis=1)


def spec_for(urdf: Path) -> dict:
    return {"name": "synth", "source": "synthetic", "embodiment": "one arm, five-finger hand",
            "text": {"task_field": "description"},
            "urdf": {"body": str(urdf)}, "base_link": "base",
            "joints": [{"column": "observation.state", "names": ["arm_yaw"] + [f"{f}_mcp" for f in FINGERS],
                        "scale": [1.0] + [-1.6] * 5, "offset": [0.0] + [1.6] * 5}],
            "hands": {"right": {"wrist": {"urdf": "body", "link": "hand"},
                                "fingers": {"urdf": "body", "wrist_link": "hand",
                                            "tips": [f"{f}_tip" for f in FINGERS]},
                                "axes": "auto"}}}


def write_v21(root: Path, states: list[np.ndarray]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta").mkdir(parents=True)
    info = {"codebase_version": "v2.1", "fps": 30, "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "Synthetic/wave_the_hand", "description": "wave the right hand"}) + "\n"
        + json.dumps({"task_index": 1, "task": "Synthetic/close_the_fingers", "description": None}) + "\n")
    eps = []
    for i, S in enumerate(states):
        T = len(S)
        eps.append({"episode_index": i, "tasks": [i % 2], "length": T})
        tab = pa.table({"observation.state": pa.array(list(S.astype(np.float32))),
                        "timestamp": pa.array((np.arange(T) / 30).astype(np.float32)),
                        "frame_index": pa.array(np.arange(T)), "episode_index": pa.array(np.full(T, i)),
                        "task_index": pa.array(np.full(T, i % 2))})
        f = root / "data" / "chunk-000" / f"episode_{i:06d}.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(tab, f)
    (root / "meta" / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))


def write_v30(root: Path, states: list[np.ndarray]) -> None:
    """The same episodes, LeRobot v3.0 layout: one data file for all episodes, rows shuffled."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    info = {"codebase_version": "v3.0", "fps": 30, "chunks_size": 1000,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    pd.DataFrame({"task_index": [0, 1], "description": ["wave the right hand", None]},
                 index=pd.Index(["Synthetic/wave_the_hand", "Synthetic/close_the_fingers"], name="task")
                 ).to_parquet(root / "meta" / "tasks.parquet")
    rows, eps = [], []
    for i, S in enumerate(states):
        for t, s in enumerate(S):
            rows.append((list(s.astype(np.float32)), t / 30, t, i))
        eps.append({"episode_index": i, "tasks": [["Synthetic/wave_the_hand", "Synthetic/close_the_fingers"][i % 2]],
                    "length": len(S), "data/chunk_index": 0, "data/file_index": 0})
    order = np.random.default_rng(0).permutation(len(rows))
    rows = [rows[k] for k in order]
    tab = pa.table({"observation.state": pa.array([r[0] for r in rows]),
                    "timestamp": pa.array(np.array([r[1] for r in rows], np.float32)),
                    "frame_index": pa.array([r[2] for r in rows]), "episode_index": pa.array([r[3] for r in rows])})
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(tab, root / "data" / "chunk-000" / "file-000.parquet")
    pd.DataFrame(eps).to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")


def test_mimic_joint_follows_leader_and_can_be_overridden(tmp_path):
    u = URDF.load(synthetic_urdf(tmp_path / "s.urdf"))
    implicit = u.relative(np.array([[0.7]]), ["index_mcp"], "hand", ["index_tip"])
    explicit = u.relative(np.array([[0.7, 0.56]]), ["index_mcp", "index_pip"], "hand", ["index_tip"])
    other = u.relative(np.array([[0.7, 0.0]]), ["index_mcp", "index_pip"], "hand", ["index_tip"])
    np.testing.assert_allclose(implicit, explicit, atol=1e-12)
    assert not np.allclose(implicit, other)
    np.testing.assert_allclose(C.T @ implicit[0, 0, :3, 3], expected_tip("index", 0.7), atol=1e-12)


def test_estimate_wrist_axes_recovers_the_frame_and_checks_the_side(tmp_path):
    u = URDF.load(synthetic_urdf(tmp_path / "s.urdf"))
    tips = [f"{f}_tip" for f in FINGERS]
    Ce, rep = estimate_wrist_axes(u, "hand", tips, "right")
    np.testing.assert_allclose(Ce, C, atol=1e-9)
    assert rep["palm_ok"] and len(rep["curl_dz"]) == 4
    _, wrong = estimate_wrist_axes(u, "hand", tips, "left")
    assert not wrong["palm_ok"]


def test_the_palm_check_looks_at_the_start_of_the_curl(tmp_path):
    """Fingers that can bend far wrap past their knuckle at the limit; the check bends them a quarter of the way."""
    u = URDF.load(synthetic_urdf(tmp_path / "s.urdf", mcp_upper=3.0))
    assert expected_tip("index", 3.0)[2] < 0 < expected_tip("index", 0.75)[2]   # at the limit the tip is past the knuckle
    tips = [f"{f}_tip" for f in FINGERS]
    Ce, rep = estimate_wrist_axes(u, "hand", tips, "right")
    np.testing.assert_allclose(Ce, C, atol=1e-9)
    assert rep["palm_ok"] and all(c > 0 for c in rep["curl_dz"])
    assert not estimate_wrist_axes(u, "hand", tips, "left")[1]["palm_ok"]


def test_readable_and_episode_text():
    assert L.readable("Basic/put_bag_of_coffee_bean_into_container") == "put bag of coffee bean into container"
    assert L.readable("  pick up  the cup ") == "pick up the cup"
    tasks = {0: {"task": "Kitchen/pour_water", "description": "pour water into the cup"}, 1: {"task": "stack_cups"}}
    assert L.episode_text({"tasks": [0]}, tasks, {"task_field": "description"}) == "pour water into the cup"
    assert L.episode_text({"tasks": [1]}, tasks, {"task_field": "description"}) == "stack cups"
    assert L.episode_text({"tasks": ["fold the towel"]}, {}, None) == "fold the towel"
    assert L.episode_text({"tasks": [0], "note": "x y"}, tasks, {"episode_field": "note"}) == "x y"


@pytest.mark.parametrize("layout", ["v2.1", "v3.0"])
def test_convert_synthetic_dataset(tmp_path, layout):
    urdf = synthetic_urdf(tmp_path / "s.urdf")
    states = [synthetic_state(60, 0), synthetic_state(45, 1)]
    states[1][10:13, 2] = np.nan                       # a tracking gap in one finger
    states[1][20, 3] = -0.5                            # a value that maps outside the joint limits
    root = tmp_path / "ds"
    (write_v21 if layout == "v2.1" else write_v30)(root, states)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec_for(urdf)))
    rep = L.convert(root, L.Spec.load(spec_path), tmp_path / "out")
    assert rep["episodes"] == 2 and rep["frames"] == 105
    files = sorted((tmp_path / "out" / "synth").glob("*.simdex.npz"))
    assert [f.name for f in files] == ["episode_000000.simdex.npz", "episode_000001.simdex.npz"]
    for f in files:
        r = simdex_check.check_episode(f)
        assert r["status"] == "PASS" and not r["warnings"], r
    with np.load(files[0]) as z:
        meta = json.loads(str(z["meta_json"]))
        wp, wr, ft, va = z["wrist_pos"].astype(float), z["wrist_rot"].astype(float), z["fingertips"].astype(float), z["valid"]
    assert meta["task"] == "wave the right hand" and meta["episode_id"] == "synth/episode_000000"
    assert va[:, 1].all() and not va[:, 0].any()       # right hand only
    S = states[0]
    for t in (0, 17, 41):
        R = np.array([[np.cos(S[t, 0]), -np.sin(S[t, 0]), 0], [np.sin(S[t, 0]), np.cos(S[t, 0]), 0], [0, 0, 1]])
        np.testing.assert_allclose(wp[t, 1], [0, 0, 0.5] + R @ [0.3, 0, 0], atol=1e-6)
        np.testing.assert_allclose(wr[t, 1], R @ C, atol=1e-6)
        local = (ft[t, 1] - wp[t, 1]) @ wr[t, 1]                 # R^T (q - o), canonical wrist frame
        theta = 1.6 * (1 - S[t, 1:])
        np.testing.assert_allclose(local, [expected_tip(f, th) for f, th in zip(FINGERS, theta)], atol=1e-6)
    with np.load(files[1]) as z:
        meta1 = json.loads(str(z["meta_json"]))
        va1 = z["valid"]
    assert meta1["task"] == "close the fingers"           # no description: the task name in words
    assert not va1[10:13, 1].any() and va1[:10, 1].all() and va1[13:, 1].all()
    assert rep["files"][1]["right_out_of_limits"] == 1 and rep["files"][0]["right_out_of_limits"] == 0


def _sharpadex_season():
    try:
        from simdex import paths

        d = paths.get("SHARPADEX_DIR") / "staple_paper" / "season_POC22048_2026_06_23_15_33_21_train"
        conv = paths.get("SIMDEX_WORK") / "cache" / "sharpadex_simdex" / "staple_paper" / d.name
    except Exception:  # noqa: BLE001
        return None, None
    return (d, conv) if (d / "lerobot_v3.0").exists() and (conv / "episode_000000.simdex.npz").exists() else (None, None)


def test_sharpadex_spec_reproduces_the_sharpadex_converter(tmp_path):
    season, conv = _sharpadex_season()
    if season is None:
        pytest.skip("SharpaDex staple_paper season not available")
    spec = L.Spec.load(REPO / "configs" / "lerobot" / "sharpadex_wave.json")
    try:
        rep = L.convert(season / "lerobot_v3.0", spec, tmp_path, episodes=[0])
    except Exception as exc:  # noqa: BLE001 - no network and no cached URDF
        pytest.skip(f"Wave URDF not available: {exc!r}")
    assert rep["episodes"] == 1
    with np.load(tmp_path / "sharpadex" / "episode_000000.simdex.npz") as a, np.load(conv / "episode_000000.simdex.npz") as b:
        for k in ("wrist_pos", "wrist_rot", "fingertips", "valid"):
            np.testing.assert_array_equal(a[k], b[k])


def test_humanoid_everyday_h1_files_pass(tmp_path):
    from simdex import paths

    root = paths.maybe("SIMDEX_WORK")
    ds = root / "data" / "humanoid_everyday" if root else None
    if ds is None or not (ds / "data" / "chunk-003" / "episode_003764.parquet").exists():
        pytest.skip("Humanoid Everyday H1 sample not available")
    try:
        rep = L.convert(ds, L.Spec.load(REPO / "configs" / "lerobot" / "humanoid_everyday_h1.json"), tmp_path,
                        episodes=[3764])
    except Exception as exc:  # noqa: BLE001 - no network and no cached URDF
        pytest.skip(f"H1 URDFs not available: {exc!r}")
    f = tmp_path / "humanoid_everyday_h1" / "episode_003764.simdex.npz"
    r = simdex_check.check_episode(f)
    assert r["status"] == "PASS" and not r["warnings"], r
    assert rep["axes_check"]["left"]["palm_ok"] and rep["axes_check"]["right"]["palm_ok"]
    assert rep["files"][0]["left_out_of_limits"] == 0 and rep["files"][0]["right_out_of_limits"] == 0
    with np.load(f) as z:
        hand = z["fingertips"] - z["wrist_pos"][:, :, None]
        moving = np.linalg.norm(np.diff(hand, axis=0), axis=-1).sum(axis=(0, 2))
    assert moving[1] > 3 * moving[0]          # "use the right hand ...": the right fingers move most


G1_WBT = {"unitree_g1_wbt_inspire": ("G1_WBT_Inspire_Plastic_Box_Parts", 0.1654 - 0.0415),
          "unitree_g1_wbt_brainco": ("G1_WBT_Brainco_Plastic_Box_Parts", 0.1098 - 0.0591)}


@pytest.mark.parametrize("name", sorted(G1_WBT))
def test_unitree_g1_wbt_wrists_follow_the_datasets_own_end_effector_poses(tmp_path, name):
    """The wrist the converter computes (pelvis -> waist -> arm -> hand base) and the dataset's own
    end-effector pose in the pelvis frame (left/right_ee_pose_gripper_base: x, y, z, roll, pitch, yaw)
    differ by a fixed offset along the forearm; checks the arm order, the waist order and the hands."""
    import pandas as pd
    from scipy.spatial.transform import Rotation

    from simdex import paths

    folder, along = G1_WBT[name]
    root = paths.maybe("SIMDEX_WORK")
    ds = root / "data" / "lerobot" / f"unitreerobotics--{folder}" if root else None
    data = ds / "data" / "chunk-000" / "file-000.parquet" if ds else None
    if data is None or not data.exists():
        pytest.skip(f"{folder} not available")
    try:
        rep = L.convert(ds, L.Spec.load(name), tmp_path, episodes=[0])
    except Exception as exc:  # noqa: BLE001 - no network and no cached URDF
        pytest.skip(f"G1 URDFs not available: {exc!r}")
    f = tmp_path / name / "episode_000000.simdex.npz"
    r = simdex_check.check_episode(f)
    assert r["status"] == "PASS", r
    assert rep["axes_check"]["left"]["palm_ok"] and rep["axes_check"]["right"]["palm_ok"]
    assert rep["files"][0]["left_out_of_limits"] == 0 and rep["files"][0]["right_out_of_limits"] == 0
    df = pd.read_parquet(data)
    df = df[df["episode_index"] == 0].sort_values("frame_index")
    with np.load(f) as z:
        assert z["valid"].all()
        for h, side in enumerate(("left", "right")):
            ee = np.stack(df[f"observation.state.{side}_ee_pose_gripper_base"].to_numpy()).astype(float)
            R_ee = Rotation.from_euler("xyz", ee[:, 3:]).as_matrix()
            # the end effector sits `along` metres further along the forearm (x of the dataset's EE frame)
            gap = np.linalg.norm(ee[:, :3] - z["wrist_pos"][:, h], axis=1)
            assert np.abs(gap - along).max() < 0.008, (side, gap.min(), gap.max())
            rel = Rotation.from_matrix(np.einsum("tji,tjk->tik", z["wrist_rot"][:, h].astype(float), R_ee))
            spread = (rel.mean().inv() * rel).magnitude()
            assert np.degrees(spread).max() < 0.1, side                  # a fixed rotation in every frame


def test_bundled_specs_pin_their_robot_models():
    for name in L.bundled_specs():
        spec = L.Spec.load(name)
        for key, entry in spec.get("urdf", {}).items():
            if isinstance(entry, dict):                                  # downloaded: a commit, not a branch
                assert re.search(r"/[0-9a-f]{40}/", entry["url"]), (name, key)
                assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), (name, key)
        for side, h in spec["hands"].items():
            assert len(h["fingers"]["tips"]) == 5 and h["fingers"]["urdf"] in spec["urdf"], (name, side)
            assert "column" in h["wrist"] or h["wrist"]["urdf"] in spec["urdf"], (name, side)


def test_bundled_specs_load_by_name():
    assert {"sharpadex_wave", "humanoid_everyday_h1", "unitree_g1_wbt_inspire", "unitree_g1_wbt_brainco"} <= set(L.bundled_specs())
    assert L.Spec.load("humanoid_everyday_h1")["name"] == "humanoid_everyday_h1"
    with pytest.raises(FileNotFoundError, match="sharpadex_wave"):
        L.Spec.load("no_such_spec")


def test_one_command_from_the_hub_downloads_only_what_it_converts(tmp_path, monkeypatch, capsys):
    """simdex convert lerobot --dataset OWNER/NAME/SUBFOLDER ...: meta/ and the chosen episode's data
    come from the Hub (here a stand-in that serves a local folder), then the file is converted and checked."""
    import fnmatch
    import shutil

    import huggingface_hub

    urdf = synthetic_urdf(tmp_path / "s.urdf")
    hub = tmp_path / "hub"
    write_v21(hub / "sub", [synthetic_state(60, 0), synthetic_state(45, 1)])
    fetched = []

    def fake_snapshot(repo, repo_type=None, revision=None, allow_patterns=None, local_dir=None, **kw):
        assert repo == "owner/name" and repo_type == "dataset"
        for f in sorted(hub.rglob("*")):
            rel = f.relative_to(hub).as_posix()
            if f.is_file() and any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
                (Path(local_dir) / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, Path(local_dir) / rel)
                fetched.append(rel)
        return str(local_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec_for(urdf)))
    out = tmp_path / "out"
    code = L.main(["--dataset", "owner/name/sub", "--spec", str(spec_path), "--out", str(out),
                   "--episodes", "1", "--download-dir", str(tmp_path / "dl")])
    text = capsys.readouterr().out
    assert code == 0, text
    assert "check: 1 PASS" in text and "next: simdex search" in text
    assert [f for f in fetched if f.startswith("sub/data/")] == ["sub/data/chunk-000/episode_000001.parquet"]
    assert (out / "synth" / "episode_000001.simdex.npz").exists() and not (out / "synth" / "episode_000000.simdex.npz").exists()
    rep = json.loads((out / "convert_report_synth.json").read_text())
    assert rep["hub"]["dataset"] == "owner/name/sub" and rep["check"]["status"] == {"PASS": 1}


def test_from_the_hub_episodes_are_named_listed_or_refused_in_plain_words(tmp_path, monkeypatch, capsys):
    """--list shows the episodes the spec keeps by task (meta/ only); without --episodes nothing is
    downloaded; a wrong episode number is one line, not a traceback."""
    import fnmatch
    import shutil

    import huggingface_hub

    urdf = synthetic_urdf(tmp_path / "s.urdf")
    hub = tmp_path / "hub"
    write_v21(hub / "sub", [synthetic_state(60, 0), synthetic_state(45, 1)])
    fetched = []

    def fake_snapshot(repo, repo_type=None, revision=None, allow_patterns=None, local_dir=None, **kw):
        for f in sorted(hub.rglob("*")):
            rel = f.relative_to(hub).as_posix()
            if f.is_file() and any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
                (Path(local_dir) / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, Path(local_dir) / rel)
                fetched.append(rel)
        return str(local_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec_for(urdf)))
    common = ["--dataset", "owner/name/sub", "--spec", str(spec_path), "--download-dir", str(tmp_path / "dl")]

    assert L.main(common + ["--list"]) == 0
    text = capsys.readouterr().out
    assert "owner/name/sub: 2 episodes in 2 tasks that the spec synth keeps" in text
    assert re.search(r"^0 +1 +2 s  wave the right hand$", text, re.M), text
    assert re.search(r"^1 +1 +2 s  close the fingers$", text, re.M), text
    assert all(f.startswith("sub/meta/") for f in fetched)

    out = tmp_path / "out"
    assert L.main(common + ["--out", str(out)]) == 2
    text = capsys.readouterr().out
    assert "error: name the episodes to convert with --episodes" in text and "has 2 episodes" in text
    assert "--list" in text and not out.exists()
    assert L.main(common + ["--out", str(out), "--episodes", "1", "7"]) == 2
    text = capsys.readouterr().out
    assert text.startswith("error: episode 7 not in the dataset (it has episodes 0-1)"), text
    assert "Traceback" not in text and all(f.startswith("sub/meta/") for f in fetched)


def test_why_named_episodes_are_left_out():
    every = [{"episode_index": 0, "robot_type": "g1"}, {"episode_index": 1, "robot_type": "h1"},
             {"episode_index": 2, "robot_type": "g1"}]
    msg = L.missing_message([0, 2, 5], every, {"robot_type": "h1"}, "humanoid_everyday_h1")
    assert msg == ("episode 5 not in the dataset (it has episodes 0-2); episodes 0, 2 not kept by the spec "
                   "humanoid_everyday_h1 (it keeps robot_type = h1; these have robot_type = g1)")
    assert L._ranges([1, 2, 3, 7, 9, 10]) == "1-3, 7, 9-10"
    assert L._ranges(list(range(0, 40, 2)), limit=3) == "0, 2, 4, ..."
