from __future__ import annotations

import argparse
import os
from pathlib import Path

from pdf_rag.embeddings import HashEmbedder, OpenAIEmbedder
from pdf_rag.ingestion import ingest_pdf
from pdf_rag.vector_store import QdrantVectorStore


def _load_dotenv_if_available() -> None:
    """
    Loads `.env` if present (for OPENAI_API_KEY, etc.).
    """
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        pass


def main() -> int:
    """
    Phase 5 CLI: ingest (index) a PDF into the vector DB.

    This is the **Indexing process** in RAG:
      PDF -> pages -> chunks -> embeddings -> Qdrant collection

    Output:
      - prints the document_id, file hash, counts, and whether we skipped or deleted old chunks.
    """
    _load_dotenv_if_available()

    parser = argparse.ArgumentParser(description="Phase 5: ingest/index a PDF into Qdrant.")
    parser.add_argument("pdf_path", help="Path to a PDF to index.")
    parser.add_argument(
        "--provider",
        choices=["hash", "openai"],
        default="hash",
        help="Embedding provider to use for indexing.",
    )
    parser.add_argument(
        "--collection",
        default="rag_chunks",
        help="Qdrant collection name to store chunks in.",
    )
    parser.add_argument("--chunk-size-words", type=int, default=40)
    parser.add_argument("--chunk-overlap-words", type=int, default=10)
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=200,
        help="Safety limit for learning. Set to 0 to disable the limit.",
    )
    args = parser.parse_args()

    # Choose embedder.
    if args.provider == "openai":
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        embedder = OpenAIEmbedder(model=model)
    else:
        embedder = HashEmbedder(dim=256)

    store = QdrantVectorStore(path="qdrant_data")

    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Prepare the collection: the collection's vector dimension MUST match
    # the embedding model's output dimension.
    #
    # For HashEmbedder, we know it's 256.
    # For OpenAI embeddings, we probe the dimension once (by embedding a tiny string).
    expected_dim: int
    if args.provider == "hash":
        expected_dim = 256
    else:
        expected_dim = len(embedder.embed_texts(["dimension probe"])[0])

    # Create the collection if missing.
    try:
        existing_dim = store.get_vector_dim(collection=args.collection)
        if existing_dim != expected_dim:
            raise RuntimeError(
                f"Collection '{args.collection}' has vector_dim={existing_dim}, "
                f"but your embedder produces dim={expected_dim}. "
                "Use the same embedding provider/model as before, or recreate the collection."
            )
    except Exception:
        store.recreate_collection(name=args.collection, vector_dim=expected_dim, distance="cosine")

    max_chunks = None if args.max_chunks == 0 else args.max_chunks

    result = ingest_pdf(
        pdf_path=pdf_path,
        store=store,
        collection=args.collection,
        embedder=embedder,
        chunk_size_words=args.chunk_size_words,
        chunk_overlap_words=args.chunk_overlap_words,
        max_chunks=max_chunks,
    )

    print("\n[indexing result]")
    print(f"filename: {result.filename}")
    print(f"document_id: {result.document_id}")
    print(f"file_hash: {result.file_hash}")
    print(f"page_count: {result.page_count}")
    print(f"chunk_count: {result.chunk_count}")
    print(f"vector_dim: {result.vector_dim}")
    print(f"skipped_as_duplicate: {result.skipped_as_duplicate}")
    print(f"deleted_old_chunks: {result.deleted_old_chunks}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

