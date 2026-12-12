from __future__ import annotations

"""
Phase 3: Embeddings (text -> vector of numbers)

We provide two embedders:

1) OpenAIEmbedder (real semantic embeddings, needs an API key)
2) HashEmbedder (local, no network, purely for learning/debugging)

Important:
- Only a *real* embedding model produces strong semantic similarity.
- HashEmbedder is useful to understand vectors + cosine similarity and to run
  the pipeline without keys, but it is NOT "true semantic" embeddings.
"""

import hashlib
import math
import os
import re
from dataclasses import dataclass
from typing import Protocol
from urllib.request import Request, urlopen
import json
from urllib.error import HTTPError


class Embedder(Protocol):
    """
    Minimal interface so we can swap embedding backends later.
    """

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Input: list of text strings
        Output: list of vectors (same length as input), each vector is list[float]
        """

    @property
    def model_name(self) -> str: ...


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    Intuition:
      - Treat each vector as an arrow in high-dimensional space.
      - Cosine similarity measures the angle between them.
      - 1.0 means "same direction" (very similar),
        0.0 means "orthogonal" (unrelated),
       -1.0 means "opposite direction" (rare in embedding spaces).
    """
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")

    dot = 0.0
    a_norm = 0.0
    b_norm = 0.0
    for x, y in zip(a, b):
        dot += x * y
        a_norm += x * x
        b_norm += y * y

    if a_norm == 0.0 or b_norm == 0.0:
        return 0.0

    return dot / (math.sqrt(a_norm) * math.sqrt(b_norm))


def _l2_normalize(v: list[float]) -> list[float]:
    """
    Scale a vector so its length is 1.0.
    This makes cosine similarity easier to interpret and stable.
    """
    norm_sq = sum(x * x for x in v)
    if norm_sq == 0.0:
        return v
    norm = math.sqrt(norm_sq)
    return [x / norm for x in v]


@dataclass(frozen=True)
class HashEmbedder:
    """
    A simple local embedder for learning/debugging (NOT semantic).

    How it works (high level):
      - Split text into lowercase "tokens" (words)
      - Hash each token to pick a dimension index in [0, dim)
      - Add +1 into that index (a "bag-of-words" style vector)
      - L2-normalize the vector

    Why we include it:
      - It produces real numeric vectors with consistent dimensions
      - You can run Phase 3 without any API key
      - It helps you understand cosine similarity and the pipeline

    Limitations:
      - Similarity is mostly based on shared words, not meaning.
      - Synonyms ("vacation" vs "annual leave") won't match well.
    """

    dim: int = 256

    @property
    def model_name(self) -> str:
        return f"hash-embedder-dim{self.dim}"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = re.findall(r"[a-zA-Z0-9']+", text.lower())
            for tok in tokens:
                # Deterministic hash -> index
                h = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(h[:4], "big") % self.dim
                vec[idx] += 1.0
            vectors.append(_l2_normalize(vec))
        return vectors


@dataclass(frozen=True)
class OpenAIEmbedder:
    """
    Real semantic embeddings using OpenAI's embeddings API.

    Requirements:
      - `openai` Python package installed
      - `OPENAI_API_KEY` set in your environment or `.env`
    """

    model: str = "text-embedding-3-small"

    @property
    def model_name(self) -> str:
        return self.model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # Import inside the function so the project still runs even if you
        # haven't installed `openai` yet (though we include it in requirements).
        from openai import OpenAI  # type: ignore

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Create a `.env` file (see .env.example) "
                "or export OPENAI_API_KEY in your shell."
            )

        # The OpenAI client reads OPENAI_API_KEY from the environment as well,
        # but we keep the explicit check above for a clearer beginner error.
        client = OpenAI()

        # One request can embed a list of texts.
        # The API returns one embedding vector per input item.
        resp = client.embeddings.create(model=self.model, input=texts)

        # Convert response objects into plain Python lists of floats.
        return [item.embedding for item in resp.data]


@dataclass(frozen=True)
class OllamaEmbedder:
    """
    Local embeddings via Ollama (no API key).

    Requirements:
      - Ollama server running (default: http://127.0.0.1:11434)
      - An embedding model pulled into Ollama, recommended: `nomic-embed-text`

    API used (Ollama versions differ):
      Newer:
        POST /api/embed
        { "model": "...", "input": ["text1", "text2", ...] }
        -> { "embeddings": [[floats...], [floats...], ...] }

      Older:
        POST /api/embeddings
        { "model": "...", "prompt": "text" }
        -> { "embedding": [floats...] }
    """

    model: str = "nomic-embed-text"
    host: str | None = None  # if None, read from env OLLAMA_HOST

    @property
    def model_name(self) -> str:
        return f"ollama:{self.model}"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        host = (self.host or os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        url_embed = f"{host}/api/embed"
        url_embeddings = f"{host}/api/embeddings"

        def _post(url: str, payload: dict) -> dict:
            body = json.dumps(payload).encode("utf-8")
            req = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urlopen(req, timeout=120) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except HTTPError as e:
                # Ollama returns useful JSON error bodies (e.g. embeddings not enabled).
                try:
                    body_text = e.read().decode("utf-8", errors="replace")
                except Exception:
                    body_text = ""
                raise RuntimeError(f"HTTP {e.code} from Ollama endpoint {url}: {body_text}") from e

        # Prefer the newer /api/embed endpoint (batch support).
        try:
            data = _post(url_embed, {"model": self.model, "input": texts})
            embs = data.get("embeddings")
            if not isinstance(embs, list) or not embs:
                raise RuntimeError(f"Ollama returned no embeddings for model={self.model}")
            return [[float(x) for x in emb] for emb in embs]
        except Exception:
            # Fallback to older /api/embeddings endpoint (one-by-one).
            try:
                vectors: list[list[float]] = []
                for t in texts:
                    data = _post(url_embeddings, {"model": self.model, "prompt": t})
                    emb = data.get("embedding")
                    if not isinstance(emb, list) or not emb:
                        raise RuntimeError(f"Ollama returned no embedding for model={self.model}")
                    vectors.append([float(x) for x in emb])
                return vectors
            except Exception as e:
                msg = str(e)
                if "does not support embeddings" in msg and "--embeddings" in msg:
                    raise RuntimeError(
                        "Your Ollama server is running WITHOUT embeddings support.\n"
                        "Fix:\n"
                        "1) Stop the server (Ctrl+C)\n"
                        "2) Start it like this:\n"
                        "   ollama serve --embeddings\n"
                        "Then rerun the index command.\n"
                    ) from e
                raise RuntimeError(
                    "Ollama embeddings request failed.\n"
                    "Fix checklist:\n"
                    "- Is Ollama running? (ollama serve)\n"
                    "- Is OLLAMA_HOST correct? (default http://127.0.0.1:11434)\n"
                    f"- Is the embedding model pulled? (ollama pull {self.model})\n"
                    f"- Tried endpoints: {url_embed} and {url_embeddings}\n"
                ) from e

