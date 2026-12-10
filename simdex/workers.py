"""Worker processes for the parallel steps.

They are started with "spawn", not "fork": forking a process that already runs threads (PyTorch,
OpenCV, a web server, video decoders) can leave the child waiting forever on a lock that one of
those threads held at the moment of the fork.
"""
from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor


def process_pool(workers: int, **kwargs) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), **kwargs)
