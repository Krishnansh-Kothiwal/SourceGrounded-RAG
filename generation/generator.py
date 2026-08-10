"""
generation/generator.py — Grounded Answer Generator

Wraps Gemini generation with:
  - Source-grounded prompting: LLM is instructed to cite retrieved chunks inline.
  - Refusal logic: returns a standard refusal when retrieval confidence is low.

Confidence is derived solely from the top vector similarity (cosine, 0–1 range)
returned by Qdrant. BM25, RRF, and reranker scores live in different numerical
ranges and must never be compared against MIN_RETRIEVAL_SCORE.

Refusal thresholds (configurable via .env):
  MIN_RETRIEVAL_SCORE  — minimum Qdrant cosine similarity of the top result
                         (default: 0.30). Only applied to non-summary queries.
  MIN_CHUNKS_REQUIRED  — kept for backward compat; refusal now triggers when
                         no chunks are retrieved at all regardless of this.

Summary queries (is_summary=True) bypass the score threshold but still require
at least one retrieved chunk to attempt generation.
"""

import os
from google import genai
from google.genai import errors, types
from dotenv import load_dotenv

load_dotenv()

GENERATION_MODEL: str = os.getenv("GENERATION_MODEL", "gemini-2.0-flash-lite")
MIN_RETRIEVAL_SCORE: float = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.30"))

REFUSAL_MESSAGE = "I cannot answer this reliably from the retrieved documents."

SYSTEM_INSTRUCTION = (
    "You are a precise document analyst. Answer questions using ONLY the context "
    "provided. For each factual claim, cite the source using the format "
    "[Source: <filename>, Page <n>] or [Source: <filename>] when no page is "
    "available. Do not draw on any knowledge outside the provided context. "
    f'If the context is insufficient, say exactly: "{REFUSAL_MESSAGE}"'
)

_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def _should_refuse(
    chunks: list[dict],
    best_vector_score: float,
    is_summary: bool = False,
) -> tuple[bool, str]:
    """
    Decide whether to refuse answering.

    Rules (applied in order):
      1. No chunks at all → always refuse. Summary queries are not exempt.
      2. Summary query   → bypass the score threshold.
      3. best_vector_score < MIN_RETRIEVAL_SCORE → refuse.

    Args:
        chunks:            Retrieved chunks passed to the LLM.
        best_vector_score: Qdrant cosine similarity of the top-ranked result
                           (0.0 is valid — do NOT treat as missing).
        is_summary:        True when the query was detected as a summary request.

    Returns:
        (should_refuse: bool, reason: str)
    """
    if not chunks:
        return True, "No document context was retrieved."

    if is_summary:
        # Summary queries retrieve a wider chunk set; a low per-chunk cosine
        # score does not mean the document is irrelevant to the query.
        return False, ""

    if best_vector_score < MIN_RETRIEVAL_SCORE:
        return (
            True,
            f"Top vector similarity {best_vector_score:.3f} is below the "
            f"confidence threshold {MIN_RETRIEVAL_SCORE:.3f}.",
        )

    return False, ""


def _format_context_block(chunks: list[dict]) -> str:
    """
    Build the context string passed to the LLM.

    Each chunk is prefixed with its source citation so the LLM can reproduce
    accurate inline citations in its answer.
    """
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "Unknown")
        page = chunk.get("page")
        citation = (
            f"[Source: {source}, Page {page}]" if page else f"[Source: {source}]"
        )
        parts.append(f"--- Chunk {i} {citation} ---\n{chunk['text']}")
    return "\n\n".join(parts)


def generate_answer(
    question: str,
    chunks: list[dict],
    best_vector_score: float,
    is_summary: bool = False,
) -> dict:
    """
    Generate a source-grounded answer from retrieved chunks.

    Args:
        question:          The user's question.
        chunks:            Ranked chunk dicts from retrieval or reranking.
        best_vector_score: Highest Qdrant cosine similarity from vector search.
                           Passed explicitly — never derived from chunk dicts.
        is_summary:        True for broad summary / overview queries.

    Returns:
        Dict with:
          answer          (str):       LLM answer or refusal message.
          refused         (bool):      True if refusal was triggered.
          refusal_reason  (str):       Human-readable reason (empty if not refused).
          context_block   (str):       Exact context string sent to the LLM.
          sources         (list[str]): Unique source document names cited.
    """
    should_refuse, reason = _should_refuse(chunks, best_vector_score, is_summary)

    if should_refuse:
        return {
            "answer":         REFUSAL_MESSAGE,
            "refused":        True,
            "refusal_reason": reason,
            "context_block":  "",
            "sources":        [],
        }

    context_block = _format_context_block(chunks)

    prompt = (
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer (cite each claim with [Source: ...] inline):"
    )

    try:
        response = _client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.1,        # Low temperature for factual, grounded answers.
                max_output_tokens=1024,
            ),
        )
    except errors.ClientError as exc:
        raise RuntimeError(f"Gemini request failed: {exc}") from exc
    except errors.ServerError as exc:
        raise RuntimeError(f"Gemini service error: {exc}") from exc
    except errors.APIError as exc:
        raise RuntimeError(f"Gemini API error: {exc}") from exc

    answer_text = response.text
    if not answer_text or not answer_text.strip():
        raise RuntimeError(
            "Gemini returned an empty response. This may be due to a safety filter "
            "or a model error. Try rephrasing your question."
        )

    sources = list({
        f"{c['source']} (Page {c['page']})" if c.get("page") else c.get("source")
        for c in chunks
        if c.get("source")
    })

    return {
        "answer":         answer_text.strip(),
        "refused":        False,
        "refusal_reason": "",
        "context_block":  context_block,
        "sources":        sources,
    }
