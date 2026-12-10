"""The format checker, tools/simdex_check.py: a single file that needs only NumPy, so that it can be
handed out alone. This loads it from wherever this installation keeps it (see paths.bundled)."""
from __future__ import annotations

import importlib.util
import sys

from .paths import bundled


def module():
    if "simdex_check" in sys.modules:
        return sys.modules["simdex_check"]
    spec = importlib.util.spec_from_file_location("simdex_check", bundled("tools", "simdex_check.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["simdex_check"] = mod
    spec.loader.exec_module(mod)
    return mod
