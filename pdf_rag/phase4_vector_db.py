from __future__ import annotations

import argparse
import os
import hashlib
from pathlib import Path

from pdf_rag.chunker import chunk_pages
from pdf_rag.embeddings import HashEmbedder, OpenAIEmbedder
from pdf_rag.pdf_loader import extract_pages
from pdf_rag.vector_store import QdrantVectorStore, VectorRecord


def _load_dotenv_if_available() -> None:
    # Same helper as Phase 3, repeated here to keep each phase runnable standalone.
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        pass


def main() -> int:
    """
    Phase 4 demo: vector database basics (Qdrant local mode).

    We do TWO demos:
      A) Minimal "toy" demo with 3 tiny records (no PDF involved)
      B) Connect to our PDF chunks: chunks -> embeddings -> store -> query
    """
    _load_dotenv_if_available()

    parser = argparse.ArgumentParser(description="Phase 4: vector DB demo (Qdrant).")
    parser.add_argument(
        "pdf_path",
        nargs="?",
        default="documents/sample_policy.pdf",
        help="Optional PDF path for the PDF demo (default: documents/sample_policy.pdf)",
    )
    parser.add_argument(
        "--provider",
        choices=["hash", "openai"],
        default="hash",
        help="Embedding provider for the demo.",
    )
    parser.add_argument(
        "--collection",
        default="rag_demo",
        help="Qdrant collection name to use for the PDF demo.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="How many results to retrieve.",
    )
    parser.add_argument(
        "--print-points",
        type=int,
        default=0,
        help="If > 0, scroll and print this many stored points from the PDF collection (debug).",
    )
    args = parser.parse_args()

    # Choose embedder (same idea as Phase 3).
    if args.provider == "openai":
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        embedder = OpenAIEmbedder(model=model)
    else:
        embedder = HashEmbedder(dim=256)

    print(f"[embedding provider] {args.provider}")
    print(f"[embedding model] {embedder.model_name}")

    # -------------------------
    # A) Minimal 3-record demo
    # -------------------------
    #
    # We store 3 short texts and search with a query.
    demo_texts = [
        "Employees are entitled to 20 days of annual leave per year.",
        "Employees may work from home up to 2 days per week.",
        "Do not share your password. Use multi-factor authentication (MFA).",
    ]
    demo_vectors = embedder.embed_texts(demo_texts)
    dim = len(demo_vectors[0])

    store = QdrantVectorStore(path="qdrant_data")
    store.recreate_collection(name="phase4_toy", vector_dim=dim, distance="cosine")

    toy_records: list[VectorRecord] = []
    for i, (text, vec) in enumerate(zip(demo_texts, demo_vectors)):
        toy_records.append(
            VectorRecord(
                # Use integer IDs to keep Qdrant local-mode happy.
                id=i,
                vector=vec,
                payload={"text": text, "kind": "toy"},
            )
        )
    store.upsert(collection="phase4_toy", records=toy_records)

    toy_query = "What is the work from home policy?"
    toy_query_vec = embedder.embed_texts([toy_query])[0]
    toy_hits = store.search(collection="phase4_toy", query_vector=toy_query_vec, limit=3)

    print("\n[A) toy vector DB demo]")
    print(f"collection: phase4_toy (dim={dim})")
    print(f"query: {toy_query!r}")
    for hit in toy_hits:
        # Qdrant returns `score` where higher is "more similar" for cosine.
        print("---")
        print(f"id: {hit.id}")
        print(f"score: {hit.score:.4f}")
        print(f"payload.text: {hit.payload.get('text')!r}")

    # -------------------------
    # B) PDF chunks -> Qdrant
    # -------------------------
    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        print("\n[B) PDF demo skipped]")
        print(f"PDF not found: {pdf_path}")
        return 0

    pages = extract_pages(pdf_path)
    chunks = chunk_pages(pages, chunk_size_words=40, chunk_overlap_words=10)

    # Limit for demo speed/cost. You can remove this later.
    chunks = chunks[:50]

    chunk_texts = [c.text for c in chunks]
    chunk_vectors = embedder.embed_texts(chunk_texts)
    dim2 = len(chunk_vectors[0])

    store.recreate_collection(name=args.collection, vector_dim=dim2, distance="cosine")

    records: list[VectorRecord] = []
    for c, v in zip(chunks, chunk_vectors):
        # Create a stable integer ID from chunk identity.
        # (We avoid non-UUID strings for local mode.)
        id_source = f"{Path(c.source_path).name}|{c.page_number}|{c.chunk_index}".encode("utf-8")
        chunk_id = int.from_bytes(hashlib.sha256(id_source).digest()[:8], "big")
        records.append(
            VectorRecord(
                id=chunk_id,
                vector=v,
                payload={
                    # What we store:
                    # - text: needed later to show evidence and feed the LLM
                    # - filename + page_number: needed for citations
                    # - chunk_index: debugging and stable references
                    "text": c.text,
                    "filename": Path(c.source_path).name,
                    "source_type": c.source_type,
                    "page_number": c.page_number,
                    "location_label": c.location_label,
                    "chunk_index": c.chunk_index,
                },
            )
        )
    store.upsert(collection=args.collection, records=records)

    # Optional: print what's stored in the vector DB (ids + payload).
    # This reads FROM QDRANT (not from our in-memory `records` list).
    if args.print_points > 0:
        print("\n[debug: first stored points from Qdrant scroll()]")
        for rec in store.scroll(collection=args.collection, limit=args.print_points, with_vectors=False):
            payload = rec.payload or {}
            text_preview = (payload.get("text") or "")[:120]
            print("---")
            print(f"id: {rec.id}")
            print(f"filename: {payload.get('filename')}")
            print(f"location: {payload.get('location_label') or payload.get('page_number')}")
            print(f"chunk_index: {payload.get('chunk_index')}")
            print(f"text_preview: {text_preview!r}")

    question = "How many days of annual leave can an employee take?"
    q_vec = embedder.embed_texts([question])[0]
    hits = store.search(collection=args.collection, query_vector=q_vec, limit=args.top_k)

    print("\n[B) PDF chunks stored in vector DB]")
    print(f"collection: {args.collection} (dim={dim2})")
    print(f"chunks stored: {len(records)}")
    print(f"question: {question!r}")
    print(f"top_k: {args.top_k}")

    for hit in hits:
        payload = hit.payload or {}
        print("---")
        print(f"id: {hit.id}")
        print(f"score: {hit.score:.4f}")
        print(
            f"source: {payload.get('filename')}, page {payload.get('page_number')}, chunk {payload.get('chunk_index')}"
        )
        text_preview = (payload.get("text") or "")[:180]
        print(f"preview: {text_preview!r}")

    # Metadata filtering example (search only within this filename).
    filtered_hits = store.search(
        collection=args.collection,
        query_vector=q_vec,
        limit=args.top_k,
        metadata_filter={"filename": Path(pdf_path).name},
    )
    print("\n[metadata filter example]")
    print(f"filter: filename == {Path(pdf_path).name!r}")
    print(f"results: {len(filtered_hits)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

