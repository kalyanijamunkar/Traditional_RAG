from __future__ import annotations

"""
Phase 5: Document ingestion (indexing pipeline)

Indexing process (what this module automates):
  (any supported file) -> text units -> chunks -> embeddings -> vector DB records

This is the "offline" side of RAG:
- You do it once per document (or whenever the document changes).
- Then question answering (later phases) becomes fast.

Why this file is important for demos:
- This is the "one button" indexing pipeline.
- It makes every later query fast because chunk embeddings are precomputed.

Key design decisions (kept simple on purpose):
- Duplicate detection uses a file content hash (SHA-256).
- Updates are handled by deleting old chunks for the same filename.
  (prevents stale chunks from older versions remaining in the DB)
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from pdf_rag.chunker import chunk_pages
from pdf_rag.embeddings import Embedder
from pdf_rag.document_loader import load_document_units
from pdf_rag.vector_store import QdrantVectorStore, VectorRecord


def sha256_file(path: str | Path) -> str:
    """
    Compute a SHA-256 hash of the file bytes.

    Why:
      - This gives us a stable "fingerprint" of the *content*.
      - If two files are identical, they have the same hash.
      - If a file changes by even 1 byte, the hash changes.

    Input:
      - path: file path to read as bytes

    Output:
      - hex string (64 characters) like 'a3f1...'
    """
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_int_id(text: str) -> int:
    """
    Convert a string into a stable integer ID (using SHA-256).

    Why:
      - In Qdrant local mode, point IDs work well as integers.
      - We want IDs to be stable across re-runs for the same document+chunk.
    """
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")  # 64-bit int


@dataclass(frozen=True)
class IngestionResult:
    """
    Result of indexing a single PDF.
    """

    document_id: str
    file_hash: str
    filename: str
    page_count: int
    chunk_count: int
    vector_dim: int
    skipped_as_duplicate: bool
    deleted_old_chunks: bool


def ingest_pdf(
    *,
    pdf_path: str | Path,
    store: QdrantVectorStore,
    collection: str,
    embedder: Embedder,
    chunk_size_words: int = 40,
    chunk_overlap_words: int = 10,
    max_chunks: int | None = 200,
) -> IngestionResult:
    """
    Ingest (index) ONE document into the vector database.

    Despite the name `ingest_pdf`, we support PDF/TXT/MD because we call
    `load_document_units()` which selects the right parser by file extension.

    Steps:
      1) Compute file hash (duplicate detection)
      2) Parse document into text units with locations (Phase 1 / Phase 10)
      3) Chunk units into smaller pieces (Phase 2)
      4) Embed chunks into vectors (Phase 3)
      5) Store vectors + payload in Qdrant (Phase 4)
      6) If the same filename already exists with a different hash, delete old chunks (Phase 5)

    Important design choice:
      - We treat a file as "the same document" if the bytes are identical (same hash).
      - If the filename is the same but hash changed, we treat it as "updated"
        and we delete old chunks for that filename to prevent stale data.
    """
    # Normalize input into a Path and validate it exists.
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")

    # We store only the basename in metadata, so filtering is easy and consistent
    # regardless of where the file came from.
    filename = pdf_path.name

    # The file hash is our "content fingerprint".
    # Same bytes => same hash => we can safely skip re-indexing.
    file_hash = sha256_file(pdf_path)

    # A simple document_id derived from content.
    # (Same file bytes -> same doc_id)
    document_id = f"doc_{file_hash[:16]}"

    # ---- A) Duplicate detection (identical file) ----
    #
    # If this exact file hash is already in the collection, we can skip ingestion.
    existing_same_hash = store.scroll(
        collection=collection,
        limit=1,
        metadata_filter={"file_hash": file_hash},
        with_vectors=False,
    )
    if existing_same_hash:
        # Already indexed identical content.
        # We still return counts as best-effort (unknown without scanning),
        # so we compute them quickly from parsing/chunking only if you want.
        # We skip expensive steps (embedding + upsert),
        # but we still compute counts for a helpful CLI summary.
        pages = load_document_units(pdf_path)
        chunks = chunk_pages(
            pages, chunk_size_words=chunk_size_words, chunk_overlap_words=chunk_overlap_words
        )
        if max_chunks is not None:
            chunks = chunks[:max_chunks]
        # We don't embed/store because it's a duplicate.
        return IngestionResult(
            document_id=document_id,
            file_hash=file_hash,
            filename=filename,
            page_count=len(pages),
            chunk_count=len(chunks),
            # If collection exists, report its configured dimension.
            vector_dim=store.get_vector_dim(collection=collection),
            skipped_as_duplicate=True,
            deleted_old_chunks=False,
        )

    # ---- B) Update handling (same filename, different hash) ----
    #
    # If the user re-indexes a file with the same name but different content,
    # we delete old chunks for that filename to avoid mixing versions.
    existing_same_filename = store.scroll(
        collection=collection,
        limit=1,
        metadata_filter={"filename": filename},
        with_vectors=False,
    )
    deleted_old = False
    if existing_same_filename:
        # Delete all points for this filename, then insert the new version.
        # This prevents stale chunks from remaining in the DB.
        store.delete_by_filter(collection=collection, metadata_filter={"filename": filename})
        deleted_old = True

    # 1) Parse -> "document units" (pages for PDFs; headings for Markdown; whole file for TXT)
    pages = load_document_units(pdf_path)

    # 2) Chunk -> small overlapping pieces that are embedding-friendly.
    chunks = chunk_pages(pages, chunk_size_words=chunk_size_words, chunk_overlap_words=chunk_overlap_words)
    if max_chunks is not None:
        chunks = chunks[:max_chunks]

    if not chunks:
        # Nothing to store.
        return IngestionResult(
            document_id=document_id,
            file_hash=file_hash,
            filename=filename,
            page_count=len(pages),
            chunk_count=0,
            vector_dim=0,
            skipped_as_duplicate=False,
            deleted_old_chunks=deleted_old,
        )

    # 3) Embed -> convert each chunk text into a numeric vector.
    texts = [c.text for c in chunks]
    vectors = embedder.embed_texts(texts)
    vector_dim = len(vectors[0])

    # 4) Store -> upsert each vector + payload into Qdrant.
    # Payload fields are chosen so later phases can:
    # - filter by filename or document_id
    # - cite the location (page/heading)
    # - show the exact evidence text
    records: list[VectorRecord] = []
    for c, v in zip(chunks, vectors):
        # Stable chunk ID based on document_id + location + chunk_index.
        # We include location_label so Markdown/TXT chunks don't collide.
        point_id = stable_int_id(f"{document_id}|{c.location_label}|c{c.chunk_index}")
        records.append(
            VectorRecord(
                id=point_id,
                vector=v,
                payload={
                    # For citations + filtering later:
                    "document_id": document_id,
                    "file_hash": file_hash,
                    "filename": filename,
                    "source_type": c.source_type,
                    "page_number": c.page_number,
                    "location_label": c.location_label,
                    "chunk_index": c.chunk_index,
                    # For LLM context later:
                    "text": c.text,
                },
            )
        )

    store.upsert(collection=collection, records=records)

    return IngestionResult(
        document_id=document_id,
        file_hash=file_hash,
        filename=filename,
        page_count=len(pages),
        chunk_count=len(chunks),
        vector_dim=vector_dim,
        skipped_as_duplicate=False,
        deleted_old_chunks=deleted_old,
    )

