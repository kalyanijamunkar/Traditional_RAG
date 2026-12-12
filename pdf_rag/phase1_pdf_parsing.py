from __future__ import annotations

import argparse
from pathlib import Path

from pdf_rag.pdf_loader import extract_pages


def main() -> int:
    """
    Phase 1 CLI program: PDF -> extracted text (per page) -> printed preview.

    We are NOT manually parsing a PDF ourselves.
    We call `extract_pages()` which uses the `pypdf` library internally
    (`PdfReader` + `page.extract_text()`).

    Why this function exists:
      - To verify PDF text extraction works *before* we do chunking/embeddings.
      - To make the data transformation visible: PDF -> page text records.

    Returns:
      - 0 on success (standard command-line convention).
    """
    # `argparse` lets you run this file as a simple command line tool:
    #   python -m pdf_rag.phase1_pdf_parsing documents/sample_policy.pdf
    #   python -m pdf_rag.phase1_pdf_parsing my.pdf --preview-chars 500
    parser = argparse.ArgumentParser(
        description="Phase 1: extract text (per page) from a PDF."
    )
    parser.add_argument(
        "pdf_path",
        help="Path to a PDF file (example: documents/company_policy.pdf)",
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=240,
        help="How many characters of each page to preview.",
    )

    # Convert raw command-line text into a Python object:
    # - args.pdf_path: str
    # - args.preview_chars: int
    args = parser.parse_args()

    # Turn the string path into a `Path` object so we can check it exists.
    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        # If the PDF isn't found, we stop here with a clear error message.
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # This is the Phase 1 "parsing" step:
    # PDF file -> list[PageText(page_number, text, source_path)]
    pages = extract_pages(pdf_path)

    # Show a small summary so you can confirm the parser read the PDF.
    print(f"\n[parsed PDF] {pdf_path}")
    print(f"[page count] {len(pages)}")

    for page in pages:
        # Extracted PDF text often contains lots of newlines/spaces.
        # Collapsing whitespace makes a one-line preview easier to read.
        cleaned = " ".join(page.text.split())

        # Only show the first N characters so output stays short.
        preview = cleaned[: args.preview_chars]

        # Print page metadata (location_label is critical for citations later).
        print("\n---")
        print(f"location: {page.location_label}")

        # If this is 0, the page might be scanned (image-only) or extraction failed.
        print(f"char_count: {len(page.text)}")
        print(f"preview: {preview!r}")

    return 0


if __name__ == "__main__":
    # Standard pattern: run main() only when invoked directly.
    raise SystemExit(main())

