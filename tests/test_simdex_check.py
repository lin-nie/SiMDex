"""Tests for tools/simdex_check.py on the synthetic examples of tools/make_example.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import make_example  # noqa: E402
import simdex_check  # noqa: E402

# name -> (status, words that must appear in the errors / warnings / notes)
EXPECTED = {
    "good": ("PASS", [], [], []),
    "warn_units_mm": ("PASS", [], ["meters", "m/s"], []),
    "warn_hands_swapped": ("PASS", [], ["index fingertip"], []),
    "warn_axes_flipped": ("PASS", [], ["toward the fingers", "index fingertip"], []),
    "note_single_hand": ("PASS", [], [], ["single-hand"]),
    "warn_middle_behind": ("PASS", [], ["middle fingertip has x <= 0", "24%"], []),
    "warn_fps_timestamps": ("PASS", [], ["timestamps give 30.0 fps"], []),
    "note_task_identifier": ("PASS", [], [], ["identifier"]),
    "note_video_missing": ("PASS", [], [], ["not found"]),
    "error_not_rotation": ("FAIL", ["orthonormal"], [], []),
    "error_reflection": ("FAIL", ["reflection"], [], []),
    "error_no_task": ("FAIL", ['"task"'], [], []),
    "error_nan_in_valid": ("FAIL", ["NaN"], [], []),
    "error_four_fingers": ("FAIL", ["fingertips has shape"], [], []),
}


@pytest.fixture(scope="module")
def example_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("examples")
    assert make_example.main([str(out)]) == 0
    return out


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_examples(example_dir, name):
    status, err_words, warn_words, note_words = EXPECTED[name]
    report = simdex_check.check_episode(example_dir / f"{name}.simdex.npz")
    assert report["status"] == status, report
    for words, field in ((err_words, "errors"), (warn_words, "warnings"), (note_words, "notes")):
        text = " | ".join(report[field])
        for w in words:
            assert w in text, (name, field, report[field])
    if name == "good":
        assert not report["errors"] and not report["warnings"] and not report["notes"], report


def test_cli_exit_codes(example_dir, capsys):
    assert simdex_check.main([str(example_dir / "good.simdex.npz")]) == 0
    assert simdex_check.main([str(example_dir)]) == 1  # the folder holds broken files too
    capsys.readouterr()


def test_duplicate_episode_ids_fail(example_dir, tmp_path, capsys):
    import shutil

    for k in range(2):
        shutil.copy(example_dir / "good.simdex.npz", tmp_path / f"copy{k}.simdex.npz")
    assert simdex_check.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert out.count("is used by 2 files") == 2 and "0 of 2 files pass" in out
