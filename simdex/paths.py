"""Where data and outputs live.

Paths are never written into the code. Each one is read from an environment
variable of the same name, or else from a ``KEY=VALUE`` file whose location is
given by ``SIMDEX_PATHS`` (see ``paths.env.example``).

    SIMDEX_WORK     large outputs: caches, features, pools, figures
    EGODEX_DIR      EgoDex root (the folder that holds test/, part1/, ...)
    SHARPADEX_DIR   local copy of SharpaDex v1.0
"""
from __future__ import annotations

import os
from pathlib import Path


def _read_env_file(path: str | Path) -> dict:
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = os.path.expandvars(value.strip())
    return out


def get(name: str, default: str | Path | None = None) -> Path:
    if os.environ.get(name):
        return Path(os.environ[name])
    paths_file = os.environ.get("SIMDEX_PATHS")
    if paths_file and Path(paths_file).is_file():
        values = _read_env_file(paths_file)
        if values.get(name):
            return Path(values[name])
    if default is not None:
        return Path(default)
    raise KeyError(f"{name} is not set: export {name}, or point SIMDEX_PATHS to a file with {name}=...")


def maybe(name: str) -> Path | None:
    """Like get(), but None when the name is not set anywhere."""
    try:
        return get(name)
    except KeyError:
        return None


def work(*parts: str) -> Path:
    """A path under SIMDEX_WORK."""
    return get("SIMDEX_WORK").joinpath(*parts)


def bundled(folder: str, name: str) -> Path:
    """A file the package ships from the repository's `tools/` or `prompts/` folder: inside the installed
    package (as simdex/_tools, simdex/_prompts) or, in a clone or an editable install, in the repository."""
    here = Path(__file__).resolve().parent
    for p in (here / f"_{folder}" / name, here.parent / folder / name):
        if p.is_file():
            return p
    raise FileNotFoundError(f"{folder}/{name} is missing from this installation of simdex")
