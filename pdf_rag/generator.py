from __future__ import annotations

"""
Phase 7/9: Answer generation (LLM)

Retrieval (Phase 6) finds evidence.
Citations (Phase 8) structure that evidence + metadata.
This module uses an LLM to write a natural-language answer grounded in that evidence.

Important rules we enforce in the prompt:
- Use ONLY the provided sources.
- If evidence is insufficient, say so.
- Cite sources using [S1], [S2], ... (labels we generate, not the LLM).
"""

import os
from dataclasses import dataclass
import json
from urllib.request import Request, urlopen

from pdf_rag.citations import Citation, format_context_for_llm


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    prompt_preview: str
    model: str


def generate_answer_openai(*, question: str, citations: list[Citation]) -> GenerationResult:
    """
    Generate an answer using OpenAI chat completion.

    Inputs:
      - question: the user's question
      - citations: evidence blocks labeled S1..Sk (built from metadata)

    Output:
      - answer text + a prompt preview (for debugging/learning)
    """
    from openai import OpenAI  # type: ignore

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Create a `.env` file (see .env.example) "
            "or export OPENAI_API_KEY in your shell."
        )

    model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

    context = format_context_for_llm(citations)

    system = (
        "You are a helpful assistant answering questions using ONLY the provided sources.\n"
        "Rules:\n"
        "- Use only the SOURCE text. Do not use outside knowledge.\n"
        "- If the sources do not contain enough information, say: "
        "\"I could not find sufficient evidence in the provided documents.\"\n"
        "- When you make a claim, cite the supporting source label like [S1] or [S2].\n"
        "- Do not invent page numbers or filenames.\n"
    )
    user = (
        f"QUESTION:\n{question}\n\n"
        f"SOURCES:\n{context}\n\n"
        "Write a concise answer. Add citations like [S1]."
    )

    client = OpenAI()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
    )

    answer = (resp.choices[0].message.content or "").strip()

    prompt_preview = (
        "SYSTEM:\n"
        + system
        + "\nUSER:\n"
        + user[:1200]
        + ("..." if len(user) > 1200 else "")
    )

    return GenerationResult(answer=answer, prompt_preview=prompt_preview, model=model)


def generate_answer_ollama(*, question: str, citations: list[Citation]) -> GenerationResult:
    """
    Generate an answer using a local Ollama chat model (no API key).

    Requirements:
      - Ollama server running (default http://127.0.0.1:11434)
      - Chat model pulled, e.g. `ollama pull llama3.1`

    API used:
      POST /api/chat
      { "model": "...", "messages": [...], "stream": false }
      -> { "message": {"content": "..."} }
    """
    host = (os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    model = os.getenv("OLLAMA_CHAT_MODEL", "llama3.1:latest")
    url = f"{host}/api/chat"

    context = format_context_for_llm(citations)

    system = (
        "You are a helpful assistant answering questions using ONLY the provided sources.\n"
        "Rules:\n"
        "- Use only the SOURCE text. Do not use outside knowledge.\n"
        "- If the sources do not contain enough information, say: "
        "\"I could not find sufficient evidence in the provided documents.\"\n"
        "- When you make a claim, cite the supporting source label like [S1] or [S2].\n"
        "- Do not invent page numbers or filenames.\n"
    )
    user = (
        f"QUESTION:\n{question}\n\n"
        f"SOURCES:\n{context}\n\n"
        "Write a concise answer. Add citations like [S1]."
    )

    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }

    body = json.dumps(payload).encode("utf-8")
    req = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        raise RuntimeError(
            "Ollama chat request failed.\n"
            "Fix checklist:\n"
            "- Is Ollama running? (ollama serve)\n"
            "- Is OLLAMA_HOST correct? (default http://127.0.0.1:11434)\n"
            f"- Is the chat model pulled? (ollama pull {model})\n"
            f"- Endpoint used: {url}\n"
        ) from e

    answer = ((data.get("message") or {}).get("content") or "").strip()
    prompt_preview = (
        "SYSTEM:\n"
        + system
        + "\nUSER:\n"
        + user[:1200]
        + ("..." if len(user) > 1200 else "")
    )

    return GenerationResult(answer=answer, prompt_preview=prompt_preview, model=model)

