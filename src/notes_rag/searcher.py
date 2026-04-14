"""Cosine similarity search over the persistent index."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embedder import embed_texts
from .index_store import IndexStore, StoredChunk


@dataclass(frozen=True)
class Hit:
    chunk: StoredChunk
    score: float


def search(store: IndexStore, query: str, *, top_k: int = 5, model_name: str | None = None) -> list[Hit]:
    vectors = store.all_vectors()
    if vectors.shape[0] == 0:
        return []
    name = model_name or store.get_meta("model") or None
    q_vec = embed_texts([query], model_name=name) if name else embed_texts([query])
    if q_vec.shape[1] != vectors.shape[1]:
        raise ValueError(
            f"Query embedding dim {q_vec.shape[1]} != index dim {vectors.shape[1]}. "
            "Re-index with the same model."
        )
    scores = vectors @ q_vec[0]
    order = np.argsort(-scores)[:top_k]
    chunks = store.fetch_by_index(order.tolist())
    return [Hit(chunk=c, score=float(scores[i])) for c, i in zip(chunks, order)]
