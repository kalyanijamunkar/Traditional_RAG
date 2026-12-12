from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# We are using a real PDF parsing library:
# - `pypdf` reads the internal PDF objects (pages, content streams, fonts).
# - It provides `page.extract_text()` to *reconstruct* human-readable text.
from pypdf import PdfReader


@dataclass(frozen=True)
class PageText:
    """
    A simple container for extracted text + the metadata we care about now.

    We keep `page_number` so later we can produce citations like:
    "Source: company_policy.pdf, page 4".
    """

    source_path: str
    # What kind of source produced this text unit ("pdf", "txt", "md", ...).
    source_type: str
    # 1-indexed for PDFs. For non-PDF formats we can use 1 as a placeholder.
    page_number: int
    # Human-friendly location label for citations.
    # Examples: "page 3", "file", "heading: Benefits"
    location_label: str
    text: str


def extract_pages(pdf_path: str | Path) -> list[PageText]:
    """
    Extract plain text from each page of a PDF using `pypdf`.

    Input:
      - pdf_path: path to a local `.pdf` file.

    Output:
      - A list of `PageText` objects, one per page, in page order.

    What this function is for (in the RAG pipeline):
      - This is the **document parsing** step.
      - The output text becomes the input to **chunking** (Phase 2).
      - The page numbers we attach become **citations** later.

    Important limitation:
      - If a PDF page is a scanned image (no selectable text), `extract_text()`
        often returns `None` (we convert that to an empty string "").
    """
    # Convert to a Path object so we can reliably check existence and extension.
    pdf_path = Path(pdf_path)

    # Fail fast with clear errors. This is nicer than letting the PDF parser
    # crash later with a cryptic exception.
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {pdf_path.name}")

    # `PdfReader` parses the PDF file structure and exposes a `pages` list.
    # Internally, it reads the PDF objects and builds a representation we can query.
    reader = PdfReader(str(pdf_path))

    # We'll return one record per page so we preserve page-level metadata.
    pages: list[PageText] = []

    # `enumerate(..., start=1)` makes the first page number be 1 (human-friendly),
    # which matches how people refer to pages in a PDF viewer.
    for i, page in enumerate(reader.pages, start=1):
        # `page.extract_text()` is the core parsing call:
        # - PDFs store "draw text at coordinates" instructions, not plain paragraphs.
        # - `extract_text()` tries to reconstruct a readable string from those instructions.
        #
        # It can return:
        # - a string (normal selectable-text PDFs), OR
        # - None (often scanned/image-only pages, or very complex layouts).
        #
        # We convert None -> "" so our downstream pipeline can handle "no text"
        # as a normal case (and we can later decide to do OCR if needed).
        text = page.extract_text() or ""

        # Store the extracted text plus metadata we need later:
        # - source_path: which file did this come from?
        # - page_number: which page (for citations)?
        # - text: the extracted content for chunking and retrieval.
        pages.append(
            PageText(
                source_path=str(pdf_path),
                source_type="pdf",
                page_number=i,
                location_label=f"page {i}",
                text=text,
            )
        )

    # The caller gets a list like:
    # [
    #   PageText(source_path="...", page_number=1, text="..."),
    #   PageText(source_path="...", page_number=2, text="..."),
    # ]
    return pages

