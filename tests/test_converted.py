"""Every converted file under SIMDEX_WORK/cache/*_simdex/ must pass tools/simdex_check.py.

Skipped when SIMDEX_WORK is not set or holds no converted files. Above MAX_FILES files a
fixed random sample is checked, to keep `make check` short; every file is checked right
after each conversion (`tools/simdex_check.py --workers 16`, report in work/reports/).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from simdex import paths

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import simdex_check  # noqa: E402

MAX_FILES = 2_000


def converted_files() -> list[Path]:
    work = paths.maybe("SIMDEX_WORK")
    if work is None:
        return []
    return sorted(Path(work, "cache").glob("*_simdex/**/*.simdex.npz"))


FILES = converted_files()


@pytest.mark.skipif(not FILES, reason="no converted files under SIMDEX_WORK/cache/*_simdex/")
def test_all_converted_files_pass():
    files = FILES
    if len(files) > MAX_FILES:
        files = [files[i] for i in np.sort(np.random.default_rng(0).choice(len(files), MAX_FILES, replace=False))]
    failed = []
    for f in files:
        r = simdex_check.check_episode(f)
        if r["status"] != "PASS":
            failed.append(f"{f}: {r['errors']}")
    assert not failed, f"{len(failed)} of {len(files)} files fail:\n" + "\n".join(failed[:20])
