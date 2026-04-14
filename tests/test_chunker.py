"""Tests for the markdown chunker."""

from __future__ import annotations

from notes_rag.chunker import chunk_markdown


def test_chunks_aligned_with_headings() -> None:
    text = """# Top

intro paragraph that is reasonably long enough to keep as a chunk on its own.

## Section A

content of section a, some words, more words, enough to pass min length.

## Section B

content of section b with sufficient length for a chunk to be retained here.
"""
    chunks = chunk_markdown(text, source="test.md")
    headings = [c.heading for c in chunks]
    assert "Top" in headings
    assert "Section A" in headings
    assert "Section B" in headings
    assert all(c.source == "test.md" for c in chunks)
    assert all(c.order == i for i, c in enumerate(chunks))


def test_oversized_section_is_split() -> None:
    long_para = "word " * 800  # ~4000 chars
    text = f"## Long\n\n{long_para}"
    chunks = chunk_markdown(text, source="big.md", max_chars=1000)
    long_chunks = [c for c in chunks if c.heading == "Long"]
    assert len(long_chunks) >= 3


def test_no_headings_falls_back_to_split() -> None:
    text = "just a paragraph " * 100  # 1700 chars no headings
    chunks = chunk_markdown(text, source="flat.md", max_chars=500)
    assert len(chunks) >= 3
    assert all(c.heading == "(no heading)" for c in chunks)


def test_short_sections_filtered_by_min_chars() -> None:
    text = "## Tiny\n\nshort"
    chunks = chunk_markdown(text, source="t.md", min_chars=50)
    assert chunks == []
