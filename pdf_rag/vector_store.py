from __future__ import annotations

"""
Phase 4: Vector database

We use Qdrant via the `qdrant-client` Python library.

Important beginner note:
- Qdrant is usually run as a separate server process.
- But for learning, `qdrant-client` also supports a local embedded mode
  (it stores data in a local folder) so you don't need Docker yet.

What a vector DB stores (in one "point"/record):
- id: unique identifier
- vector: the embedding numbers
- payload: metadata (filename, page_number/location, text, etc.)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm


@dataclass(frozen=True)
class VectorRecord:
    """
    One record/point stored in the vector DB.

    Terms:
      - id: unique identifier (string or int)
      - vector: embedding vector (list[float]) with fixed dimension
      - payload: metadata (dict) stored alongside the vector
    """

    # Qdrant point IDs can be integers or UUIDs.
    # (In Qdrant "local mode", plain strings may be rejected unless they are valid UUID strings.)
    id: int | str
    vector: list[float]
    payload: dict[str, Any]


class QdrantVectorStore:
    """
    Minimal Qdrant wrapper for this learning project.

    Responsibilities:
      - create a collection with a fixed vector dimension + distance metric
      - upsert vectors with payload (metadata)
      - search top-k similar vectors

    This is intentionally small so you can see what's happening.

    Why we wrap the client:
    - Keeps Qdrant-specific code in one place
    - Makes it easier to swap vector DBs later (Chroma, Pinecone, etc.)
    """

    def __init__(self, *, path: str | Path = "qdrant_data") -> None:
        # Local Qdrant storage directory. This avoids running a separate server.
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

        # This creates a local-mode client backed by files in `path`.
        # (In production you'd typically use QdrantClient(url="http://...:6333").)
        self.client = QdrantClient(path=str(self.path))

    def recreate_collection(
        self,
        *,
        name: str,
        vector_dim: int,
        distance: str = "cosine",
    ) -> None:
        """
        Create (or reset) a collection.

        Why we need this:
          - The collection stores vectors of a single, fixed dimension.
          - We must decide a distance metric (cosine is common for embeddings).
        """
        distance_enum = {
            "cosine": qm.Distance.COSINE,
            "dot": qm.Distance.DOT,
            "euclid": qm.Distance.EUCLID,
        }.get(distance)
        if distance_enum is None:
            raise ValueError("distance must be one of: cosine, dot, euclid")

        self.client.recreate_collection(
            collection_name=name,
            vectors_config=qm.VectorParams(size=vector_dim, distance=distance_enum),
        )

    def get_vector_dim(self, *, collection: str) -> int:
        """
        Return the configured vector dimension for a collection.

        Why:
          - A Qdrant collection has a fixed vector size.
          - This must match your embedding model's output dimension.
        """
        info = self.client.get_collection(collection)
        return int(info.config.params.vectors.size)

    def upsert(self, *, collection: str, records: list[VectorRecord]) -> None:
        """
        Insert or update records into a collection.

        If a record with the same id exists, it is overwritten.
        """
        # Convert our simple VectorRecord objects into Qdrant PointStruct objects.
        points: list[qm.PointStruct] = []
        for r in records:
            points.append(qm.PointStruct(id=r.id, vector=r.vector, payload=r.payload))

        # Upsert = insert or overwrite by id.
        self.client.upsert(collection_name=collection, points=points)

    def search(
        self,
        *,
        collection: str,
        query_vector: list[float],
        limit: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[qm.ScoredPoint]:
        """
        Search for the top-k most similar records to a query vector.

        metadata_filter:
          - Optional payload filter, e.g. {"filename": "company_policy.pdf"}
          - Implemented as an exact-match filter for learning simplicity.
        """
        # Convert a simple dict filter into a Qdrant Filter (exact matches).
        q_filter: qm.Filter | None = None
        if metadata_filter:
            must_conditions: list[qm.FieldCondition] = []
            for key, value in metadata_filter.items():
                must_conditions.append(
                    qm.FieldCondition(
                        key=key,
                        match=qm.MatchValue(value=value),
                    )
                )
            q_filter = qm.Filter(must=must_conditions)

        return self.client.search(
            collection_name=collection,
            query_vector=query_vector,
            limit=limit,
            query_filter=q_filter,
            with_payload=True,
            with_vectors=False,
        )

    def scroll(
        self,
        *,
        collection: str,
        limit: int = 10,
        metadata_filter: dict[str, Any] | None = None,
        with_vectors: bool = False,
    ) -> list[qm.Record]:
        """
        Read records back from the vector DB (like "SELECT * LIMIT N").

        Why this exists:
          - To debug what's actually stored inside Qdrant (ids + payload).
          - Vector DBs are not printed directly; you query/scroll them.

        Notes:
          - `scroll` returns records in an arbitrary internal order.
          - For debugging, we usually set `with_vectors=False` because vectors can be huge.
        """
        # Optional payload filter (exact match) for debugging and duplicate checks.
        q_filter: qm.Filter | None = None
        if metadata_filter:
            must_conditions: list[qm.FieldCondition] = []
            for key, value in metadata_filter.items():
                must_conditions.append(
                    qm.FieldCondition(
                        key=key,
                        match=qm.MatchValue(value=value),
                    )
                )
            q_filter = qm.Filter(must=must_conditions)

        records, _next = self.client.scroll(
            collection_name=collection,
            scroll_filter=q_filter,
            limit=limit,
            with_payload=True,
            with_vectors=with_vectors,
        )
        return records

    def delete_by_filter(self, *, collection: str, metadata_filter: dict[str, Any]) -> None:
        """
        Delete points whose payload matches all key/value pairs in metadata_filter.

        Why:
          - When a document changes, we must delete its old chunks.
          - Otherwise the vector DB will contain stale chunks from the previous version.
        """
        must_conditions: list[qm.FieldCondition] = []
        for key, value in metadata_filter.items():
            must_conditions.append(
                qm.FieldCondition(
                    key=key,
                    match=qm.MatchValue(value=value),
                )
            )
        q_filter = qm.Filter(must=must_conditions)

        # `delete` accepts a filter selector, which deletes *all* matching points.
        self.client.delete(
            collection_name=collection,
            points_selector=qm.FilterSelector(filter=q_filter),
            wait=True,
        )

