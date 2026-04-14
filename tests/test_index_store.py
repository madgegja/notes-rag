"""Tests for the index store (no embedding model needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from notes_rag.chunker import Chunk
from notes_rag.index_store import IndexStore


def test_add_and_fetch_round_trip(tmp_path: Path) -> None:
    store = IndexStore(index_dir=tmp_path)
    chunks = [
        Chunk(source="a.md", heading="A", text="alpha alpha", order=0),
        Chunk(source="a.md", heading="B", text="beta beta", order=1),
    ]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store.add_chunks(chunks, vectors)

    assert store.count() == 2
    loaded = store.all_vectors()
    assert loaded.shape == (2, 2)
    assert np.allclose(loaded, vectors)

    fetched = store.fetch_by_index([1, 0])
    assert [c.heading for c in fetched] == ["B", "A"]


def test_meta_set_and_get(tmp_path: Path) -> None:
    store = IndexStore(index_dir=tmp_path)
    store.set_meta("model", "x")
    assert store.get_meta("model") == "x"
    store.set_meta("model", "y")
    assert store.get_meta("model") == "y"
    assert store.get_meta("missing") is None


def test_reset_clears_data(tmp_path: Path) -> None:
    store = IndexStore(index_dir=tmp_path)
    store.add_chunks(
        [Chunk(source="a", heading="h", text="t", order=0)],
        np.array([[1.0, 0.0]], dtype=np.float32),
    )
    assert store.count() == 1
    store.reset()
    assert store.count() == 0
    assert store.all_vectors().shape == (0, 0)


def test_append_concatenates_vectors(tmp_path: Path) -> None:
    store = IndexStore(index_dir=tmp_path)
    store.add_chunks(
        [Chunk(source="a", heading="h", text="t", order=0)],
        np.array([[1.0, 0.0]], dtype=np.float32),
    )
    store.add_chunks(
        [Chunk(source="b", heading="h", text="t", order=0)],
        np.array([[0.0, 1.0]], dtype=np.float32),
    )
    assert store.count() == 2
    assert store.all_vectors().shape == (2, 2)
