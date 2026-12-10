"""simdex: find human hand motions that match a robot clip.

    simdex demo                          the demo page on a small example, from nothing (a few minutes)
    simdex quickstart                    the same example, one query on the command line
    simdex search --pool POOL FILE       the most similar human clips for one robot clip
    simdex check FILE|DIR ...            check files in SiMDex format
    simdex convert egodex|sharpadex|lerobot ...
                                         convert a dataset to SiMDex files
    simdex fetch egodex|sharpadex ...    download parts of EgoDex / SharpaDex from their official sources
    simdex pool --src DIR --out POOL     build a human pool from SiMDex files
    simdex flow cache --pool POOL        optical-flow cache of a pool (Stage III)
    simdex mine --pool POOL ...          retrieve for many robot anchors; result tables
    simdex selfcheck POOL                human-to-human check of a pool
    simdex figures ...                   figures from pools and runs
    simdex app --pool POOL               the demo page for your own pool and robot examples

`simdex COMMAND --help` shows the options of a command.
"""
from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "demo": "simdex.demo",
    "quickstart": "simdex.quickstart",
    "search": "simdex.search",
    "check": "simdex_check",
    "fetch": "simdex.fetch",
    "pool": "simdex.pool",
    "flow": "simdex.flow",
    "mine": "simdex.mine",
    "selfcheck": "simdex.selfcheck",
    "figures": "simdex.figures",
    "app": "simdex.app",
}
CONVERTERS = {"egodex": "simdex.sources.egodex", "sharpadex": "simdex.sources.sharpadex",
              "lerobot": "simdex.sources.lerobot"}


def _module(name: str):
    if name == "simdex_check":                     # a single file in tools/, so that it can be handed out alone
        from .checker import module

        return module()
    return importlib.import_module(name)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "convert":
        if not rest or rest[0] not in CONVERTERS:
            print("usage: simdex convert {egodex,sharpadex,lerobot} [options]  (add --help after the source)")
            return 2
        return _run(CONVERTERS[rest[0]], rest[1:], f"simdex convert {rest[0]}")
    if cmd not in COMMANDS:
        print(f"unknown command {cmd!r}\n{__doc__}")
        return 2
    return _run(COMMANDS[cmd], rest, f"simdex {cmd}")


def _run(name: str, args: list[str], prog: str) -> int:
    """Run a module's main(args); its argparse usage lines then name the command (`prog`)."""
    old = sys.argv[0] if sys.argv else ""
    if sys.argv:
        sys.argv[0] = prog
    else:
        sys.argv.append(prog)
    try:
        return int(_module(name).main(args) or 0)
    finally:
        sys.argv[0] = old


if __name__ == "__main__":
    raise SystemExit(main())
