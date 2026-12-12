from __future__ import annotations

"""
Phase 9: Complete beginner-friendly CLI app

This file wires together:
  - Phase 5 ingestion (indexing)
  - Phase 6 retrieval
  - Phase 8 citations
  - (optional) LLM generation via OpenAI

User flows:
  1) Index a PDF:  python -m pdf_rag index documents/sample_policy.pdf
  2) Ask questions: python -m pdf_rag ask "What is the work from home policy?"

Demo tip:
- If you want to demonstrate *grounded answers*, use --provider openai and --generate-answer.
- If you want to demonstrate *how the pipeline works*, use --provider hash (no API key needed)
  and focus on the retrieved sources and citations.
"""

import argparse
import os
from pathlib import Path

from pdf_rag.citations import format_sources, make_citations
from pdf_rag.embeddings import HashEmbedder, OpenAIEmbedder, OllamaEmbedder
from pdf_rag.generator import generate_answer_openai, generate_answer_ollama
from pdf_rag.ingestion import ingest_pdf
from pdf_rag.retriever import retrieve
from pdf_rag.vector_store import QdrantVectorStore


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        pass


def _get_embedder(provider: str):
    """
    Create an embedder instance.
    IMPORTANT: Provider must match what was used when indexing the collection.
    """
    if provider == "openai":
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        return OpenAIEmbedder(model=model)
    if provider == "ollama":
        model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        return OllamaEmbedder(model=model)
    return HashEmbedder(dim=256)


def _expected_dim(provider: str, embedder) -> int:
    if provider == "hash":
        return 256
    return len(embedder.embed_texts(["dimension probe"])[0])


def cmd_index(args) -> int:
    store = QdrantVectorStore(path=args.db_path)
    embedder = _get_embedder(args.provider)
    expected_dim = _expected_dim(args.provider, embedder)

    # Collection schema sanity:
    # - Qdrant collections have a fixed vector dimension.
    # - The embedding model output dimension must match this.
    # - If it doesn't match, retrieval will be wrong or Qdrant will error.
    try:
        existing_dim = store.get_vector_dim(collection=args.collection)
        if existing_dim != expected_dim:
            if args.recreate_collection:
                store.recreate_collection(name=args.collection, vector_dim=expected_dim, distance="cosine")
            else:
                raise RuntimeError(
                    f"Collection '{args.collection}' has vector_dim={existing_dim} but provider '{args.provider}' "
                    f"produces dim={expected_dim}. Recreate the collection or use the original provider."
                )
    except Exception:
        store.recreate_collection(name=args.collection, vector_dim=expected_dim, distance="cosine")

    pdf_path = Path(args.pdf_path)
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

    print("\n[index]")
    print(f"collection: {args.collection}")
    print(f"provider: {args.provider}")
    print(f"filename: {result.filename}")
    print(f"document_id: {result.document_id}")
    print(f"file_hash: {result.file_hash}")
    print(f"pages: {result.page_count}")
    print(f"chunks_indexed: {result.chunk_count}")
    print(f"vector_dim: {result.vector_dim}")
    print(f"skipped_as_duplicate: {result.skipped_as_duplicate}")
    print(f"deleted_old_chunks: {result.deleted_old_chunks}")
    return 0


def cmd_ask(args) -> int:
    store = QdrantVectorStore(path=args.db_path)
    embedder = _get_embedder(args.provider)
    expected_dim = _expected_dim(args.provider, embedder)

    collection_dim = store.get_vector_dim(collection=args.collection)
    if collection_dim != expected_dim:
        raise RuntimeError(
            f"Collection '{args.collection}' is dim={collection_dim} but provider '{args.provider}' is dim={expected_dim}. "
            "Use the same provider you used during indexing."
        )

    metadata_filter = None
    if args.filter_filename:
        metadata_filter = {"filename": args.filter_filename}

    # Retrieval = evidence gathering. It returns chunk text + metadata + score.
    retrieved = retrieve(
        question=args.question,
        store=store,
        collection=args.collection,
        embedder=embedder,
        top_k=args.top_k,
        metadata_filter=metadata_filter,
    )
    # Citations = turn retrieved chunks into labeled sources (S1, S2, ...) using metadata.
    citations = make_citations(retrieved, max_citations=args.max_citations)

    print("\n[ask]")
    print(f"question: {args.question!r}")
    print(f"collection: {args.collection}")
    print(f"provider: {args.provider}")
    if metadata_filter:
        print(f"filter: {metadata_filter}")

    if not citations:
        print("\nNo relevant chunks found in the indexed documents.")
        return 0

    if args.generate_answer:
        # Optional Phase 7 behavior (LLM generation).
        if args.llm == "openai":
            gen = generate_answer_openai(question=args.question, citations=citations)
        else:
            gen = generate_answer_ollama(question=args.question, citations=citations)
        print("\n[answer]")
        print(gen.answer)
        if args.show_prompt:
            print("\n[prompt preview]")
            print(gen.prompt_preview)
        print(f"\n[llm model] {gen.model}")
    else:
        print("\n[answer]")
        print("(Phase 9 wiring complete. Answer generation is optional; rerun with --generate-answer to use an LLM.)")

    print("\n[sources]")
    print(format_sources(citations))
    return 0


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pdf_rag", description="PDF Vector RAG learning CLI.")
    parser.add_argument("--db-path", default="qdrant_data", help="Local Qdrant storage folder.")

    sub = parser.add_subparsers(dest="command", required=True)

    # index
    p_index = sub.add_parser("index", help="Index (ingest) a PDF into the vector DB.")
    p_index.add_argument("pdf_path", help="Path to a PDF file.")
    p_index.add_argument("--collection", default="rag_chunks", help="Qdrant collection name.")
    p_index.add_argument("--provider", choices=["hash", "openai", "ollama"], default="hash")
    p_index.add_argument("--chunk-size-words", type=int, default=40)
    p_index.add_argument("--chunk-overlap-words", type=int, default=10)
    p_index.add_argument("--max-chunks", type=int, default=200, help="0 = no limit")
    p_index.add_argument(
        "--recreate-collection",
        action="store_true",
        help="Drop and recreate the collection (deletes existing vectors).",
    )
    p_index.set_defaults(func=cmd_index)

    # ask
    p_ask = sub.add_parser("ask", help="Retrieve (and optionally answer) a question.")
    p_ask.add_argument("question", help="Question to ask.")
    p_ask.add_argument("--collection", default="rag_chunks")
    p_ask.add_argument("--provider", choices=["hash", "openai", "ollama"], default="hash")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--max-citations", type=int, default=3)
    p_ask.add_argument("--filter-filename", default="", help="Restrict to one filename (exact match).")
    p_ask.add_argument(
        "--generate-answer",
        action="store_true",
        help="Generate an answer grounded in retrieved sources (uses --llm).",
    )
    p_ask.add_argument(
        "--llm",
        choices=["openai", "ollama"],
        default="ollama",
        help="Which LLM to use when --generate-answer is provided.",
    )
    p_ask.add_argument("--show-prompt", action="store_true", help="Print the prompt preview (debug/learning).")
    p_ask.set_defaults(func=cmd_ask)

    return parser


def main() -> int:
    _load_dotenv_if_available()
    parser = build_cli()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

