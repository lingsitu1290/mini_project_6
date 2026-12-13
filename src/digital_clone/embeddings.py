"""One shared SentenceTransformer instance (loading it costs ~1-2 s)."""

from __future__ import annotations

import logging
import threading
from functools import lru_cache

import numpy as np

# torch must initialise its OpenMP runtime before faiss is imported: on macOS
# the reverse order loads two libomp copies and the process dies silently on
# the first forward pass. Every module that uses faiss imports this one first.
import torch  # noqa: F401  (import-order side effect)

log = logging.getLogger(__name__)
_lock = threading.Lock()


@lru_cache(maxsize=2)
def get_model(name: str):
    from sentence_transformers import SentenceTransformer

    with _lock:
        log.info("loading embedding model %s", name)
        # CPU beats MPS for the 1-10 sentence batches used at query time.
        return SentenceTransformer(name, device="cpu")


class Embedder:
    """L2-normalised embeddings, so inner product == cosine similarity."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = get_model(self.model_name)
        return self._model

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], batch_size: int = 64,
               show_progress: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        emb = self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=show_progress)
        return np.asarray(emb, dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]
