"""Walk a notes directory and build the persistent index."""

from __future__ import annotations

from pathlib import Path

from .chunker import chunk_file
from .embedder import DEFAULT_MODEL, embed_texts
from .index_store import IndexStore


def iter_markdown(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.md") if p.is_file())


def build_index(
    notes_dir: Path,
    *,
    index_dir: Path,
    model_name: str = DEFAULT_MODEL,
    rebuild: bool = False,
) -> dict[str, int]:
    store = IndexStore(index_dir=index_dir)
    if rebuild:
        store.reset()

    files = iter_markdown(notes_dir)
    all_chunks = []
    for path in files:
        all_chunks.extend(chunk_file(path))

    if not all_chunks:
        return {"files": len(files), "chunks": 0}

    texts = [c.text for c in all_chunks]
    vectors = embed_texts(texts, model_name=model_name)
    store.add_chunks(all_chunks, vectors)
    store.set_meta("model", model_name)
    store.set_meta("notes_dir", str(notes_dir))

    total = store.count()
    store.close()
    return {"files": len(files), "chunks": total}
