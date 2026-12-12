from __future__ import annotations

import argparse
import os

from pdf_rag.citations import format_context_for_llm, format_sources, make_citations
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
    Phase 8 CLI: show citations built from metadata (not invented).

    What this script does:
      - runs retrieval (Phase 6)
      - turns retrieved chunks into citations (Phase 8)
      - prints a "Sources" block

    Note:
      - It does NOT call an LLM to generate a final answer (that's Phase 7).
      - For now, think of this as: "evidence + citations are ready".
    """
    _load_dotenv_if_available()

    parser = argparse.ArgumentParser(description="Phase 8: citations demo (sources from metadata).")
    parser.add_argument("--collection", default="rag_chunks")
    parser.add_argument("--provider", choices=["hash", "openai"], default="hash")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-citations", type=int, default=3)
    parser.add_argument("--filter-filename", default="")
    parser.add_argument("question", help="Question to retrieve evidence for.")
    args = parser.parse_args()

    store = QdrantVectorStore(path="qdrant_data")

    # Embedder must match ingestion provider/model.
    if args.provider == "openai":
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        embedder = OpenAIEmbedder(model=model)
        expected_dim = len(embedder.embed_texts(["dimension probe"])[0])
    else:
        embedder = HashEmbedder(dim=256)
        expected_dim = 256

    collection_dim = store.get_vector_dim(collection=args.collection)
    if collection_dim != expected_dim:
        raise RuntimeError(
            f"Collection '{args.collection}' is dim={collection_dim}, but provider '{args.provider}' is dim={expected_dim}. "
            "Use the same provider as ingestion, or re-index into a new collection."
        )

    metadata_filter = None
    if args.filter_filename.strip():
        metadata_filter = {"filename": args.filter_filename.strip()}

    retrieved = retrieve(
        question=args.question,
        store=store,
        collection=args.collection,
        embedder=embedder,
        top_k=args.top_k,
        metadata_filter=metadata_filter,
    )

    citations = make_citations(retrieved, max_citations=args.max_citations)

    print("\n[citations demo]")
    print(f"question: {args.question!r}")
    print(f"collection: {args.collection}")
    print(f"provider: {args.provider}")
    if metadata_filter:
        print(f"filter: {metadata_filter}")

    if not citations:
        print("\n[no citations] No retrieved chunks.")
        return 0

    # What we will show to the user (sources with page numbers):
    print("\n[SOURCES]")
    print(format_sources(citations))

    # What we will give to the LLM in Phase 7:
    print("\n[CONTEXT-FOR-LLM] (this will be used in Phase 7 prompts)")
    print(format_context_for_llm(citations))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

