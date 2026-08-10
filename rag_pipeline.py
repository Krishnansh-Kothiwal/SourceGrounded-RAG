"""
rag_pipeline.py — Core Pipeline Orchestrator

Connects all components:

  INGESTION:
    File → Loader → Preprocessor → Chunker → Embedder → Vector Store + BM25 Index

  QUERYING:
    Question → Embed → Vector Search + BM25 Search → RRF Fusion
             → [Optional Reranker] → Grounded Generation → Answer

Two public functions:
  ingest_documents() — process one or more documents and replace both indexes atomically
  ingest_document()  — thin single-file wrapper around ingest_documents()
  ask()              — answer a question using all indexed documents

Ingestion consistency guarantee:
  Phase 1 (build): all files are loaded, chunked, and embedded into memory.
  Phase 2 (commit): only after phase 1 succeeds are the existing indexes replaced.
  If phase 1 raises (e.g. embed error), the old indexes are left untouched.
  If phase 2 raises mid-commit, indexes may be empty — this is preferable to
  a mixed state (true atomic rollback would require two Qdrant collections,
  which is out of scope for this architecture).
"""

import os
import re
import time
from pathlib import Path
from dotenv import load_dotenv

from ingestion.loaders import load_document
from ingestion.preprocessor import preprocess_pages
from ingestion.chunker import chunk_pages
from retrieval.embedder import embed
from retrieval.vector_store import (
    add_documents as vs_add,
    search as vs_search,
    reset_collection,
)
from retrieval.bm25_store import get_store as get_bm25
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.reranker import rerank, ENABLE_RERANKER, RERANK_TOP_N
from generation.generator import generate_answer

load_dotenv()

RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "10"))

# Summary query detection — intent keywords that signal a broad overview request.
# These queries retrieve additional candidates and bypass the cosine threshold.
_SUMMARY_RE = re.compile(
    r"\b(summari[sz]e|summary|overview|main\s+points?|key\s+points?)\b",
    re.IGNORECASE,
)


def _is_summary_query(question: str) -> bool:
    """Return True if question is a broad summary/overview request."""
    return bool(_SUMMARY_RE.search(question))


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def ingest_documents(
    file_pairs: list[tuple[str, str]],
    reset: bool = True,
) -> list[int]:
    """
    Full ingestion pipeline for one or more documents.

    Phase 1 — Build (no index is touched):
      For each (file_path, source_name): Load → Preprocess → Chunk → Embed.
      All data is collected in memory. If ANY file fails, this function raises
      and the existing indexes are left completely intact.

    Phase 2 — Commit (replace both indexes together):
      Clear Qdrant + BM25, then upsert all new chunks and embeddings.

    Args:
        file_pairs: List of (file_path, source_name) tuples.
        reset:      If True (default), replace existing indexes. If False,
                    append to existing indexes (use with caution — BM25 and
                    Qdrant will contain the union of old and new data).

    Returns:
        List of chunk counts, one per file (0 if a file was empty after preprocessing).
    """
    # ── Phase 1: Build corpus in memory ──────────────────────────────────────
    collected_chunks: list[dict] = []
    collected_vectors: list[list[float]] = []
    per_file_counts: list[int] = []

    for file_path, source_name in file_pairs:
        doc_type = Path(file_path).suffix.lstrip(".").lower()

        pages = load_document(file_path)
        if not pages:
            per_file_counts.append(0)
            continue

        pages = preprocess_pages(pages)
        if not pages:
            per_file_counts.append(0)
            continue

        chunks = chunk_pages(pages, source=source_name, doc_type=doc_type)
        if not chunks:
            per_file_counts.append(0)
            continue

        texts = [c["text"] for c in chunks]
        # embed() raises RuntimeError / ValueError on API or shape errors —
        # this will abort phase 1 and leave existing indexes untouched.
        vectors = embed(texts)

        collected_chunks.extend(chunks)
        collected_vectors.extend(vectors)
        per_file_counts.append(len(chunks))

    if not collected_chunks:
        return per_file_counts

    # ── Phase 2: Commit — replace both indexes together ──────────────────────
    if reset:
        reset_collection()
        get_bm25().reset()

    vs_add(collected_chunks, collected_vectors)
    get_bm25().add_documents(collected_chunks)

    return per_file_counts


def ingest_document(
    file_path: str,
    source_name: str | None = None,
    reset: bool = True,
) -> int:
    """
    Thin single-file wrapper around ingest_documents().

    Args:
        file_path:   Path to the document on disk.
        source_name: Display name for citations (defaults to filename).
        reset:       If True, clear existing indexes before ingesting.

    Returns:
        Number of chunks ingested (0 if empty after preprocessing).
    """
    if source_name is None:
        source_name = Path(file_path).name
    counts = ingest_documents([(file_path, source_name)], reset=reset)
    return counts[0] if counts else 0


# ---------------------------------------------------------------------------
# Querying
# ---------------------------------------------------------------------------

def ask(question: str, top_k: int = RETRIEVAL_TOP_K) -> tuple[str, list[str], dict]:
    """
    Full RAG query pipeline.

    Steps:
      1. Detect summary intent — retrieve top_k * 2 for broader coverage.
      2. Embed the question via HF API.
      3. Vector similarity search in Qdrant (top_k results).
      4. BM25 keyword search (top_k results).
      5. Reciprocal Rank Fusion — merge and deduplicate both result lists.
      6. [Optional] Cross-encoder reranking (if ENABLE_RERANKER=true).
      7. Grounded generation with refusal check.

    Args:
        question: The user's question.
        top_k:    Candidate chunks from each retriever before fusion.

    Returns:
        (answer, sources, diagnostics)

        answer:      Final answer text or refusal message (str).
        sources:     Unique source documents cited (list[str]).
        diagnostics: Dict with all observability fields:
          retrieval_ms       — time spent in steps 2–5 (ms)
          vector_hits        — number of Qdrant results
          bm25_hits          — number of BM25 results
          best_vector_score  — highest Qdrant cosine similarity (float, 0–1)
          is_summary         — True if query was classified as a summary request
          refused            — True if refusal was triggered
          refusal_reason     — human-readable reason (empty string if not refused)
          context_block      — exact context string sent to the LLM
          chunks             — final chunks passed to LLM, each with all scores
          vector_results     — raw Qdrant results (for observability)
          bm25_results       — raw BM25 results (for observability)
          reranker_enabled   — whether cross-encoder was active
    """
    is_summary = _is_summary_query(question)
    # Retrieve additional candidate chunks for broader summary coverage.
    effective_top_k = top_k * 2 if is_summary else top_k

    t0 = time.perf_counter()

    # Step 2: Embed the query.
    query_vector = embed([question])[0]

    # Step 3: Vector similarity search.
    vector_results = vs_search(query_vector, top_k=effective_top_k)

    # Step 4: BM25 keyword search (always uses base top_k — BM25 scoring is
    # already document-frequency weighted and benefits less from widening).
    bm25_results = get_bm25().search(question, top_k=top_k)

    # Step 5: Reciprocal Rank Fusion.
    fused = reciprocal_rank_fusion(vector_results, bm25_results, top_k=effective_top_k)

    retrieval_ms = (time.perf_counter() - t0) * 1000

    # Extract best vector similarity from Qdrant results before any reranking.
    # vector_score is always present in Qdrant results (0.0 is a valid score).
    best_vector_score: float = (
        vector_results[0]["vector_score"] if vector_results else 0.0
    )

    # Step 6: Optionally rerank with cross-encoder.
    if ENABLE_RERANKER and fused:
        chunks = rerank(question, fused, top_n=RERANK_TOP_N)
    else:
        chunks = fused

    # Step 7: Grounded generation with refusal check.
    gen_result = generate_answer(
        question,
        chunks,
        best_vector_score=best_vector_score,
        is_summary=is_summary,
    )

    diagnostics: dict = {
        "retrieval_ms":      round(retrieval_ms, 1),
        "vector_hits":       len(vector_results),
        "bm25_hits":         len(bm25_results),
        "best_vector_score": round(best_vector_score, 4),
        "is_summary":        is_summary,
        "refused":           gen_result["refused"],
        "refusal_reason":    gen_result["refusal_reason"],
        "context_block":     gen_result["context_block"],
        "chunks":            chunks,
        "vector_results":    vector_results,
        "bm25_results":      bm25_results,
        "reranker_enabled":  ENABLE_RERANKER,
    }

    return gen_result["answer"], gen_result["sources"], diagnostics
