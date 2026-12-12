from __future__ import annotations

import argparse
import os
from pathlib import Path

from pdf_rag.chunker import chunk_pages
from pdf_rag.embeddings import HashEmbedder, OpenAIEmbedder, cosine_similarity
from pdf_rag.pdf_loader import extract_pages


def _load_dotenv_if_available() -> None:
    """
    Loads environment variables from a local `.env` file if python-dotenv is installed.

    Why:
      - Beginners often prefer putting API keys in a `.env` file instead of exporting
        them in every terminal session.
    """
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        # If python-dotenv isn't available for any reason, we just skip it.
        # Environment variables can still be provided by the shell.
        pass


def main() -> int:
    """
    Phase 3 demo: PDF -> pages -> chunks -> embeddings -> cosine similarity experiments.

    You will see:
      - chunk text previews
      - embedding model name
      - embedding vector dimension
      - a short preview of the numeric vector
      - similarity scores between a question and chunk vectors
    """
    _load_dotenv_if_available()

    parser = argparse.ArgumentParser(
        description="Phase 3: generate embeddings for chunks and inspect vectors/similarity."
    )
    parser.add_argument(
        "pdf_path",
        help="Path to a PDF file (example: documents/sample_policy.pdf)",
    )
    parser.add_argument(
        "--provider",
        choices=["hash", "openai"],
        default="hash",
        help="Embedding provider. Use 'hash' (no key) for learning, 'openai' for real semantic embeddings.",
    )
    parser.add_argument(
        "--chunk-size-words",
        type=int,
        default=40,
        help="Max words per chunk (Phase 2 setting).",
    )
    parser.add_argument(
        "--chunk-overlap-words",
        type=int,
        default=10,
        help="Words to repeat between consecutive chunks (Phase 2 setting).",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=10,
        help="Limit number of chunks to embed (keeps output small/cost low).",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Phase 1: parse PDF -> per-page text
    pages = extract_pages(pdf_path)

    # Phase 2: chunk per-page text -> chunk records
    chunks = chunk_pages(
        pages,
        chunk_size_words=args.chunk_size_words,
        chunk_overlap_words=args.chunk_overlap_words,
    )
    chunks = chunks[: args.max_chunks]

    if not chunks:
        print("[no chunks] The PDF produced no extractable text chunks.")
        print("Possible reasons: scanned PDF (image-only) or extraction returned empty text.")
        return 0

    # Choose the embedding backend.
    if args.provider == "openai":
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        embedder = OpenAIEmbedder(model=model)
    else:
        embedder = HashEmbedder(dim=256)

    # Build the list of chunk texts to embed.
    chunk_texts = [c.text for c in chunks]

    print(f"\n[pdf] {pdf_path}")
    print(f"[chunks embedded] {len(chunk_texts)} (max-chunks={args.max_chunks})")
    print(
        "[chunking settings] "
        f"chunk_size_words={args.chunk_size_words}, "
        f"chunk_overlap_words={args.chunk_overlap_words}"
    )
    print(f"[embedding provider] {args.provider}")
    print(f"[embedding model] {embedder.model_name}")

    # Phase 3: text -> vectors
    vectors = embedder.embed_texts(chunk_texts)

    # Show what a single vector looks like (without printing thousands of numbers).
    dim = len(vectors[0])
    print(f"[vector dimension] {dim}")

    # Print a small preview for the first chunk.
    first_text = chunk_texts[0]
    first_vec = vectors[0]
    preview_vec = [round(x, 4) for x in first_vec[:8]]
    print("\n[first chunk text preview]")
    print(repr(first_text[:200]))
    print("[first chunk vector preview] (first 8 numbers)")
    print(preview_vec)
    # Many embedding vectors (especially our HashEmbedder) are sparse:
    # most dimensions are 0. To make the vector "feel real", show some non-zero entries.
    nonzero = [(i, round(x, 4)) for i, x in enumerate(first_vec) if x != 0.0]
    print(f"[first chunk vector non-zero dims] {len(nonzero)} out of {dim}")
    print("[first chunk vector sample non-zeros] (up to 8)")
    print(nonzero[:8])

    # ---- Similarity experiment ----
    #
    # We embed a question and compare it to each chunk embedding using cosine similarity.
    question = "How many days of annual leave can an employee take?"
    q_vec = embedder.embed_texts([question])[0]

    # Compute similarity scores chunk-by-chunk.
    scored = []
    for c, v in zip(chunks, vectors):
        score = cosine_similarity(q_vec, v)
        scored.append((score, c))

    scored.sort(key=lambda x: x[0], reverse=True)

    print("\n[question]")
    print(question)
    print("\n[top matches by cosine similarity]")
    for score, c in scored[:5]:
        print("---")
        print(f"score: {score:.4f}")
        print(f"source: {Path(c.source_path).name}, page {c.page_number}, chunk {c.chunk_index}")
        print(f"preview: {c.text[:180]!r}")

    # Extra tiny experiment: similar vs unrelated sentence comparisons.
    s1 = "Employees are entitled to 20 days of annual leave per year."
    s2 = "How many annual leave days do employees get each year?"
    s3 = "How do I reset my password using multi-factor authentication?"
    v1, v2, v3 = embedder.embed_texts([s1, s2, s3])
    print("\n[sentence similarity mini-experiment]")
    print(f"cos(s1, s2) (similar meaning): {cosine_similarity(v1, v2):.4f}")
    print(f"cos(s1, s3) (unrelated):       {cosine_similarity(v1, v3):.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

