from __future__ import annotations

import argparse
from pathlib import Path

from pdf_rag.chunker import chunk_pages
from pdf_rag.pdf_loader import extract_pages


def main() -> int:
    """
    Phase 2 CLI demo: PDF -> extracted pages -> chunks (with overlap) -> print previews.

    This script makes chunking *visible* so you can learn by inspection:
      - how many chunks were created
      - where each chunk came from (page number)
      - how overlap repeats words between chunks
    """
    parser = argparse.ArgumentParser(
        description="Phase 2: chunk extracted PDF text into overlapping chunks."
    )
    parser.add_argument(
        "pdf_path",
        help="Path to a PDF file (example: documents/sample_policy.pdf)",
    )
    parser.add_argument(
        "--chunk-size-words",
        type=int,
        default=120,
        help="Max words per chunk (approx).",
    )
    parser.add_argument(
        "--chunk-overlap-words",
        type=int,
        default=30,
        help="Words to repeat between consecutive chunks.",
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=220,
        help="How many characters of each chunk to preview.",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Phase 1 output: per-page extracted text.
    pages = extract_pages(pdf_path)
    print(f"\n[parsed PDF] {pdf_path}")
    print(f"[page count] {len(pages)}")

    # Phase 2 output: chunks.
    chunks = chunk_pages(
        pages,
        chunk_size_words=args.chunk_size_words,
        chunk_overlap_words=args.chunk_overlap_words,
    )
    print(
        "[chunking settings] "
        f"chunk_size_words={args.chunk_size_words}, "
        f"chunk_overlap_words={args.chunk_overlap_words}"
    )
    print(f"[total chunks] {len(chunks)}")

    # Print a preview of each chunk with metadata.
    for c in chunks:
        preview = c.text[: args.preview_chars]
        print("\n---")
        print(f"location: {c.location_label}")
        print(f"chunk_index: {c.chunk_index}")
        print(f"word_range: [{c.start_word}, {c.end_word})")
        print(f"char_count: {len(c.text)}")
        print(f"preview: {preview!r}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

