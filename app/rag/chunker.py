"""Heading-aware Markdown document chunker with metadata preservation."""

from __future__ import annotations

import re
from pathlib import Path

from app.schemas import DocumentChunk

HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$")


def chunk_markdown(
    text: str,
    *,
    source: str,
    max_chars: int = 380,
    overlap_chars: int = 60,
) -> list[DocumentChunk]:
    """Split a Markdown document by section headings, then sliding window if long."""
    sections: list[tuple[str, str]] = []
    current_title = "概览"
    buffer: list[str] = []

    for line in text.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_title, body))
                buffer = []
            current_title = match.group(2).strip()
        else:
            buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_title, body))

    chunks: list[DocumentChunk] = []
    stem = Path(source).stem
    idx = 0

    for section_title, body in sections:
        if len(body) <= max_chars:
            idx += 1
            chunks.append(
                DocumentChunk(
                    doc_id=f"{stem}#{idx}",
                    source=source,
                    section=section_title,
                    content=f"【{section_title}】\n{body}",
                )
            )
            continue

        start = 0
        while start < len(body):
            end = min(len(body), start + max_chars)
            piece = body[start:end].strip()
            if piece:
                idx += 1
                chunks.append(
                    DocumentChunk(
                        doc_id=f"{stem}#{idx}",
                        source=source,
                        section=section_title,
                        content=f"【{section_title}】\n{piece}",
                    )
                )
            if end >= len(body):
                break
            start = max(0, end - overlap_chars)

    return chunks


def load_knowledge_base(directory: str | Path) -> list[DocumentChunk]:
    """Load and chunk all Markdown files in a knowledge base directory."""
    kb_dir = Path(directory)
    all_chunks: list[DocumentChunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(text, source=path.name))
    return all_chunks
