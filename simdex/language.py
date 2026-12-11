"""Sentence embeddings for Stage I (all-MiniLM-L6-v2, 384-d, not fine-tuned)."""
from __future__ import annotations

import re
import sys
from functools import lru_cache

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Pinned revision of the encoder on the Hugging Face Hub, for reproducible embeddings.
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"   # main as of 2026-06-01

_SKILL = re.compile(r"\s*\|\s*Skill:.*$", flags=re.IGNORECASE)


def clean(text: str) -> str:
    """Normalize an instruction before encoding: drop a trailing '| Skill: ...' tag, squeeze spaces."""
    text = _SKILL.sub("", str(text))
    return " ".join(text.split())


@lru_cache(maxsize=2)
def _model(device: str | None = None, revision: str | None = REVISION):
    """The encoder: from the local cache when it is there (no request to the Hub), otherwise downloaded
    once (about 90 MB), with one line saying so. No progress bars either way; their setting is left as
    it was."""
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging as tf_logging

    bars = tf_logging.is_progress_bar_enabled()
    tf_logging.disable_progress_bar()
    try:
        try:
            return SentenceTransformer(MODEL, device=device, revision=revision, local_files_only=True)
        except Exception:                               # noqa: BLE001 - not in the cache yet: download it
            print(f"downloading the sentence encoder {MODEL} (about 90 MB, once)", file=sys.stderr)
        return SentenceTransformer(MODEL, device=device, revision=revision)
    finally:
        if bars:
            tf_logging.enable_progress_bar()


def encode(texts: list[str], device: str | None = None, batch_size: int = 256) -> np.ndarray:
    """Unit-norm embeddings (n, 384), float32."""
    if not texts:
        return np.zeros((0, 384), np.float32)
    emb = _model(device).encode([clean(t) for t in texts], batch_size=batch_size, convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=False)
    return emb.astype(np.float32)
