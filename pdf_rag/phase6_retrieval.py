from __future__ import annotations

import argparse
import os

from pdf_rag.embeddings import HashEmbedder, OpenAIEmbedder
from pdf_rag.retriever import retrieve
from pdf_rag.vector_store import QdrantVectorStore


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        pass


def main() -> int:
    """
    Phase 6 CLI: semantic retrieval.

    Input:
      - a question (string)

    Output:
      - top-k retrieved chunks with scores + citations metadata (filename/page)
    """
    _load_dotenv_if_available()

    parser = argparse.ArgumentParser(description="Phase 6: semantic retrieval (vector search).")
    parser.add_argument(
        "--collection",
        default="rag_chunks",
        help="Qdrant collection name that already contains indexed chunks.",
    )
    parser.add_argument(
        "--provider",
        choices=["hash", "openai"],
        default="hash",
        help="Embedding provider (MUST match what you used during ingestion).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="How many chunks to retrieve.",
    )
    parser.add_argument(
        "--filter-filename",
        default="",
        help="Optional: restrict retrieval to one filename (exact match), e.g. sample_policy.pdf",
    )
    parser.add_argument(
        "question",
        help="The user question to search for.",
    )
    args = parser.parse_args()

    # 0) Connect to the existing local Qdrant data
    store = QdrantVectorStore(path="qdrant_data")

    # 1) Choose embedder (must match ingestion)
    if args.provider == "openai":
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        embedder = OpenAIEmbedder(model=model)
        expected_dim = len(embedder.embed_texts(["dimension probe"])[0])
    else:
        embedder = HashEmbedder(dim=256)
        expected_dim = 256

    # 2) Sanity check: embedding dimension must match collection configuration
    collection_dim = store.get_vector_dim(collection=args.collection)
    if collection_dim != expected_dim:
        raise RuntimeError(
            f"Collection '{args.collection}' is configured for vector_dim={collection_dim}, "
            f"but provider '{args.provider}' produces dim={expected_dim}. "
            "Use the same provider/model as ingestion, or re-index into a new collection."
        )

    # 3) Optional metadata filter (common when multiple PDFs are indexed)
    metadata_filter = None
    if args.filter_filename.strip():
        metadata_filter = {"filename": args.filter_filename.strip()}

    # 4) Retrieve
    results = retrieve(
        question=args.question,
        store=store,
        collection=args.collection,
        embedder=embedder,
        top_k=args.top_k,
        metadata_filter=metadata_filter,
    )

    print("\n[retrieval]")
    print(f"collection: {args.collection}")
    print(f"provider: {args.provider}")
    print(f"top_k: {args.top_k}")
    if metadata_filter:
        print(f"filter: {metadata_filter}")
    print(f"question: {args.question!r}")

    if not results:
        print("\n[no results] Either nothing matched, or the collection is empty.")
        return 0

    print("\n[top matches]")
    for r in results:
        filename = r.metadata.get("filename")
        loc = r.metadata.get("location_label") or f"page {r.metadata.get('page_number')}"
        chunk_idx = r.metadata.get("chunk_index")
        print("---")
        print(f"score: {r.score:.4f}")
        print(f"source: {filename}, {loc}, chunk {chunk_idx}")
        print(f"preview: {r.text[:220]!r}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

