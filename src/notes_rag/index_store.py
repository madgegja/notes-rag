"""Persistent index: SQLite for chunk metadata, .npy for vectors."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunker import Chunk

DEFAULT_INDEX_DIR = Path(".notes-rag")
DB_FILENAME = "index.sqlite"
VEC_FILENAME = "vectors.npy"


@dataclass
class StoredChunk:
    rowid: int
    source: str
    heading: str
    text: str
    order: int


class IndexStore:
    def __init__(self, index_dir: Path = DEFAULT_INDEX_DIR) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.index_dir / DB_FILENAME
        self.vec_path = self.index_dir / VEC_FILENAME
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                heading TEXT NOT NULL,
                "order" INTEGER NOT NULL,
                text TEXT NOT NULL
            )"""
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )"""
        )
        self._conn.commit()

    def reset(self) -> None:
        self._conn.execute("DELETE FROM chunks")
        self._conn.execute("DELETE FROM meta")
        self._conn.commit()
        if self.vec_path.exists():
            self.vec_path.unlink()

    def add_chunks(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        assert len(chunks) == vectors.shape[0]
        cur = self._conn.cursor()
        cur.executemany(
            'INSERT INTO chunks (source, heading, "order", text) VALUES (?, ?, ?, ?)',
            [(c.source, c.heading, c.order, c.text) for c in chunks],
        )
        self._conn.commit()

        if self.vec_path.exists():
            existing = np.load(self.vec_path)
            combined = np.vstack([existing, vectors])
        else:
            combined = vectors
        np.save(self.vec_path, combined)

    def all_vectors(self) -> np.ndarray:
        if not self.vec_path.exists():
            return np.zeros((0, 0), dtype=np.float32)
        return np.load(self.vec_path)

    def fetch(self, rowids: list[int]) -> list[StoredChunk]:
        if not rowids:
            return []
        placeholders = ",".join("?" * len(rowids))
        cur = self._conn.execute(
            f'SELECT id, source, heading, "order", text FROM chunks WHERE id IN ({placeholders})',
            rowids,
        )
        by_id = {
            row[0]: StoredChunk(rowid=row[0], source=row[1], heading=row[2], order=row[3], text=row[4])
            for row in cur.fetchall()
        }
        return [by_id[r] for r in rowids if r in by_id]

    def fetch_by_index(self, indices: list[int]) -> list[StoredChunk]:
        """Translate vector indices (0-based) into rowids and fetch."""
        cur = self._conn.execute("SELECT id FROM chunks ORDER BY id")
        all_ids = [row[0] for row in cur.fetchall()]
        rowids = [all_ids[i] for i in indices if 0 <= i < len(all_ids)]
        return self.fetch(rowids)

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        self._conn.commit()

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def close(self) -> None:
        self._conn.close()
