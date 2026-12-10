"""Sentence embeddings for Stage I (all-MiniLM-L6-v2, 384-d, not fine-tuned)."""
from __future__ import annotations

import re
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
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL, device=device, revision=revision)


def encode(texts: list[str], device: str | None = None, batch_size: int = 256) -> np.ndarray:
    """Unit-norm embeddings (n, 384), float32."""
    if not texts:
        return np.zeros((0, 384), np.float32)
    emb = _model(device).encode([clean(t) for t in texts], batch_size=batch_size, convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=False)
    return emb.astype(np.float32)
