from __future__ import annotations

"""
Phase 6: Semantic retrieval

This module answers the question:
  "Given a user question, which document chunks are most relevant?"

It does NOT generate a final natural-language answer (that's Phase 7).
It only retrieves evidence (chunks + metadata + scores).

Why we keep retrieval separate from generation:
- Retrieval is a search problem (find evidence).
- Generation is a writing problem (compose an answer).
- If answers are wrong, you must debug retrieval first.
"""

from dataclasses import dataclass
from typing import Any

from pdf_rag.embeddings import Embedder
from pdf_rag.vector_store import QdrantVectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    """
    What the retriever returns for each match.

    score:
      - similarity score from the vector DB (higher = more similar for cosine)

    metadata:
      - filename/page/chunk_index come from payload and are used for citations later
    """

    score: float
    text: str
    metadata: dict[str, Any]


def retrieve(
    *,
    question: str,
    store: QdrantVectorStore,
    collection: str,
    embedder: Embedder,
    top_k: int = 5,
    metadata_filter: dict[str, Any] | None = None,
) -> list[RetrievedChunk]:
    """
    Retrieve top-k most similar chunks for a question.

    Steps (this is the "online" retrieval pipeline):
      1) Embed the question -> query_vector
      2) Vector DB similarity search -> scored points
      3) Convert DB results into RetrievedChunk objects (text + metadata + score)
    """
    # Empty questions should not query the DB.
    if not question.strip():
        return []

    # 1) Question -> vector (must match the SAME embedding model used at indexing time)
    query_vector = embedder.embed_texts([question])[0]

    # 2) Vector DB search
    hits = store.search(
        collection=collection,
        query_vector=query_vector,
        limit=top_k,
        metadata_filter=metadata_filter,
    )

    # 3) Convert to a clean return structure
    results: list[RetrievedChunk] = []
    for h in hits:
        payload = h.payload or {}
        text = payload.get("text") or ""
        # Keep all payload as metadata except "text" (we expose text separately)
        meta = {k: v for k, v in payload.items() if k != "text"}
        results.append(RetrievedChunk(score=float(h.score), text=text, metadata=meta))

    return results

