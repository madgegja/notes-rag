"""Markdown chunking by headings, with size-based fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
DEFAULT_MAX_CHARS = 1500
DEFAULT_MIN_CHARS = 80


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str
    text: str
    order: int


def _split_oversized(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    paragraphs = re.split(r"\n\s*\n", text)
    buf = ""
    for p in paragraphs:
        if len(buf) + len(p) + 2 <= max_chars:
            buf = f"{buf}\n\n{p}".strip() if buf else p
        else:
            if buf:
                parts.append(buf)
            if len(p) > max_chars:
                # hard split very long paragraph
                for i in range(0, len(p), max_chars):
                    parts.append(p[i : i + max_chars])
                buf = ""
            else:
                buf = p
    if buf:
        parts.append(buf)
    return parts


def chunk_markdown(
    text: str,
    source: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[Chunk]:
    """Split markdown into chunks aligned with H1-H6 boundaries."""
    matches = list(_HEADING_RE.finditer(text))
    chunks: list[Chunk] = []
    order = 0

    if not matches:
        for piece in _split_oversized(text.strip(), max_chars):
            if len(piece) >= min_chars:
                chunks.append(Chunk(source=source, heading="(no heading)", text=piece, order=order))
                order += 1
        return chunks

    # Pre-section before the first heading
    first_start = matches[0].start()
    if first_start > 0:
        pre = text[:first_start].strip()
        if len(pre) >= min_chars:
            for piece in _split_oversized(pre, max_chars):
                chunks.append(Chunk(source=source, heading="(preamble)", text=piece, order=order))
                order += 1

    for i, m in enumerate(matches):
        heading = m.group(2).strip()
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section = text[body_start:body_end].strip()
        if not section:
            continue
        full = f"{m.group(0)}\n\n{section}".strip()
        for piece in _split_oversized(full, max_chars):
            if len(piece) >= min_chars:
                chunks.append(Chunk(source=source, heading=heading, text=piece, order=order))
                order += 1

    return chunks


def chunk_file(path: Path, **kwargs) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    return chunk_markdown(text, source=str(path), **kwargs)
