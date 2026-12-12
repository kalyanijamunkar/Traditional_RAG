from __future__ import annotations

"""
Phase 10: Multi-format document loading

Goal: support multiple file types without changing the rest of the RAG pipeline.

Common interface:
  load_document_units(path) -> list[PageText]

Even for non-PDF formats, we return `PageText` objects so downstream code
(chunking, embeddings, vector DB storage) stays the same.

How we handle "citations" for non-PDF:
- PDFs: location_label = "page N"
- TXT:  location_label = "file"
- MD:   location_label = "heading: <heading text>"

Why we don't use a heavy framework here:
- This is intentionally minimal so you can see the real transformations.
- Later, you can swap in better parsers without changing chunking/embeddings/retrieval.
"""

import re
from pathlib import Path

from pdf_rag.pdf_loader import PageText, extract_pages


def load_document_units(path: str | Path) -> list[PageText]:
    """
    Load a document and return a list of text units with location metadata.

    Supported formats (simple first versions):
      - .pdf -> one unit per page
      - .txt -> one unit for the whole file
      - .md  -> one unit per heading section

    Output contract:
      - Returns a list of PageText objects.
      - Each PageText has a `location_label` that we later use for citations.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()

    if ext == ".pdf":
        # PDF parsing lives in pdf_loader.py (pypdf).
        return extract_pages(path)

    if ext == ".txt":
        # TXT has no pages/headings by default, so we treat it as one unit.
        text = path.read_text(encoding="utf-8", errors="replace")
        return [
            PageText(
                source_path=str(path),
                source_type="txt",
                page_number=1,
                location_label="file",
                text=text,
            )
        ]

    if ext == ".md":
        # Markdown is split by headings so citations can say "heading: Annual Leave".
        raw = path.read_text(encoding="utf-8", errors="replace")
        return _split_markdown_by_headings(path, raw)

    raise ValueError(f"Unsupported file type: {ext} (supported: .pdf, .txt, .md)")


def _split_markdown_by_headings(path: Path, raw: str) -> list[PageText]:
    """
    Very simple Markdown splitter (structure-aware chunking is a later upgrade):
    - Each section starts with a heading line like '# Title' or '## Title'
    - The content until the next heading becomes one unit

    Why we keep it simple:
    - This is Phase 10 (introducing format support), not advanced parsing.
    """
    lines = raw.splitlines()
    units: list[PageText] = []

    # If the file starts without a heading, we treat it as "file" section.
    current_heading = "file"
    current_buf: list[str] = []

    def flush():
        nonlocal current_buf, current_heading
        text = "\n".join(current_buf).strip()
        if not text:
            current_buf = []
            return
        units.append(
            PageText(
                source_path=str(path),
                source_type="md",
                page_number=1,
                location_label=f"heading: {current_heading}",
                text=text,
            )
        )
        current_buf = []

    # NOTE: regex is `\s+` (whitespace). In a raw string that is r"\s+" (NOT r"\\s+").
    heading_re = re.compile(r"^(#{1,6})\s+(.*)$")
    # Walk line-by-line, starting a new unit whenever we see a heading.
    for line in lines:
        m = heading_re.match(line.strip())
        if m:
            # Start a new section
            flush()
            current_heading = m.group(2).strip() or "untitled"
        else:
            current_buf.append(line)

    flush()

    # If there were no headings and we didn't flush anything, treat the whole file as one unit.
    if not units and raw.strip():
        units.append(
            PageText(
                source_path=str(path),
                source_type="md",
                page_number=1,
                location_label="file",
                text=raw,
            )
        )

    return units

