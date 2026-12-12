from __future__ import annotations

import re
from dataclasses import dataclass

from pdf_rag.pdf_loader import PageText


@dataclass(frozen=True)
class Chunk:
    """
    One "chunk" = one small piece of text that we will later embed and store.

    Why we store metadata here:
      - `source_path` and `page_number` become citations later (Phase 8).
      - `chunk_index` lets us reference a specific chunk on a page.
      - `start_word`/`end_word` make debugging easier (we can see what portion
        of the page became this chunk).
    """

    source_path: str
    source_type: str
    # 1-indexed for PDFs; for non-PDF formats we use 1 as placeholder.
    page_number: int
    # Human-friendly location label for citations ("page 2", "heading: ...", "file").
    location_label: str
    chunk_index: int  # 0-indexed within a page
    start_word: int  # 0-indexed within the page's word list
    end_word: int  # exclusive end index
    text: str


def _words(text: str) -> list[str]:
    """
    Convert raw extracted page text into a list of "words".

    We use a very simple definition of a word here:
      - any sequence of non-whitespace characters (`\\S+`)

    Why:
      - This keeps Phase 2 simple.
      - Later we can switch to token-based chunking (closer to LLM tokens).
    """
    # NOTE: regex is `\S+` (one or more non-whitespace chars).
    # In a raw string, that is written as r"\S+" (NOT r"\\S+").
    return re.findall(r"\S+", text)


def chunk_pages(
    pages: list[PageText],
    *,
    chunk_size_words: int = 120,
    chunk_overlap_words: int = 30,
) -> list[Chunk]:
    """
    Split each page into overlapping word-based chunks.

    Inputs:
      - pages: output of Phase 1 (`extract_pages`), one PageText per page.
      - chunk_size_words: max words per chunk (approximately).
      - chunk_overlap_words: how many words to repeat between consecutive chunks.

    Output:
      - list[Chunk] with metadata preserved.

    Where this fits in the RAG pipeline:
      PDF -> extracted text (Phase 1) -> **chunks (Phase 2)** -> embeddings (Phase 3)

    Design decision (important!):
      - We chunk *within each page* and do NOT cross page boundaries.
      - Benefit: citations (page numbers) stay accurate and simple.
      - Limitation: if a sentence spans two pages, we won't create a chunk that
        includes both pages. We'll handle advanced cases later.
    """
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be > 0")
    if chunk_overlap_words < 0:
        raise ValueError("chunk_overlap_words must be >= 0")
    if chunk_overlap_words >= chunk_size_words:
        raise ValueError("chunk_overlap_words must be < chunk_size_words")

    all_chunks: list[Chunk] = []

    for page in pages:
        page_words = _words(page.text)

        # If the page has no extractable text (scanned image, etc.), produce no chunks.
        if not page_words:
            continue

        start = 0
        chunk_index = 0

        while start < len(page_words):
            end = min(start + chunk_size_words, len(page_words))

            # Reconstruct chunk text from words.
            chunk_text = " ".join(page_words[start:end])

            all_chunks.append(
                Chunk(
                    source_path=page.source_path,
                    source_type=page.source_type,
                    page_number=page.page_number,
                    location_label=page.location_label,
                    chunk_index=chunk_index,
                    start_word=start,
                    end_word=end,
                    text=chunk_text,
                )
            )

            chunk_index += 1

            # If we've reached the end of the page, stop.
            # Without this, overlap can cause the final window to repeat forever:
            #   end == len(page_words)
            #   start = end - overlap   (still < len)
            #   next iteration computes the same `end` again
            if end == len(page_words):
                break

            # Move start forward, but keep an overlap window so important context
            # near the boundary appears in both chunks.
            start = end - chunk_overlap_words

            # Safety: if overlap is 0, start=end. That's fine.
            # If overlap > 0, start moves backward a bit.
            # The validations above ensure we always progress.

    return all_chunks

