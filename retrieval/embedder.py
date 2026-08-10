"""
retrieval/embedder.py — Hugging Face Embeddings

Calls the HuggingFace Inference API to generate 384-dimensional sentence
embeddings using sentence-transformers/all-MiniLM-L6-v2.

All embedding calls in this codebase go through embed() — the single
public function — so swapping the embedding backend only requires changing
this file.

Resilience features:
  - Chunked batching (EMBED_BATCH_SIZE, default 64) prevents oversized requests.
  - Connect and read timeouts prevent silent hangs on slow API responses.
  - Automatic retry with exponential backoff for transient errors:
    HTTP 429, 500, 502, 503, 504, connection errors, and timeouts.
  - Non-retriable errors (400, 401, 403) raise immediately without retry.
  - Response shape is validated: count and dimension are checked.
"""

import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

HF_API_URL = (
    "https://router.huggingface.co/hf-inference/models/"
    "sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"
)

VECTOR_DIM = 384          # all-MiniLM-L6-v2 output dimension
EMBED_BATCH_SIZE: int = int(os.getenv("EMBED_BATCH_SIZE", "64"))

# Retry configuration
_MAX_RETRIES = 3
_BACKOFF_BASE_S = 1.0    # seconds; doubles each retry: 1, 2, 4
_TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}
_CONNECT_TIMEOUT_S = 10  # seconds to establish connection
_READ_TIMEOUT_S = 60     # seconds to wait for response data


def _call_api_with_retry(texts: list[str]) -> list[list[float]]:
    """
    Make one API call for a single batch. Retries on transient errors only.

    Non-retriable: 400 (bad request), 401 (auth), 403 (forbidden).
    Retriable: 429 (rate limit), 500/502/503/504 (server errors),
               connection errors, read timeouts.
    """
    token = os.getenv("HF_TOKEN")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    last_exc: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            response = requests.post(
                HF_API_URL,
                headers=headers,
                json={"inputs": texts},
                timeout=(_CONNECT_TIMEOUT_S, _READ_TIMEOUT_S),
            )

            # Fail fast on permanent client errors — do not retry.
            if response.status_code in (400, 401, 403):
                raise RuntimeError(
                    f"HuggingFace Embedding API returned {response.status_code} "
                    f"(not retrying): {response.text[:200]}"
                )

            if response.status_code in _TRANSIENT_HTTP_CODES:
                wait = _BACKOFF_BASE_S * (2 ** (attempt - 1))
                if attempt < _MAX_RETRIES:
                    time.sleep(wait)
                    continue
                raise RuntimeError(
                    f"HuggingFace Embedding API returned {response.status_code} "
                    f"after {_MAX_RETRIES} attempts: {response.text[:200]}"
                )

            if response.status_code != 200:
                raise RuntimeError(
                    f"HuggingFace Embedding API unexpected status "
                    f"{response.status_code}: {response.text[:200]}"
                )

            return response.json()

        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            wait = _BACKOFF_BASE_S * (2 ** (attempt - 1))
            if attempt < _MAX_RETRIES:
                time.sleep(wait)
            continue

    raise RuntimeError(
        f"HuggingFace Embedding API unreachable after {_MAX_RETRIES} attempts. "
        f"Last error: {last_exc}"
    )


def _normalise(data: object, batch_size: int) -> list[list[float]]:
    """
    Normalise API response shape:
      - Single vector (list[float])  → wraps in a list.
      - List of vectors              → returned as-is.
    Then validates count and dimension.
    """
    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], float):
        vectors = [data]
    else:
        vectors = data  # type: ignore[assignment]

    # Count validation
    if len(vectors) != batch_size:
        raise ValueError(
            f"HuggingFace API returned {len(vectors)} embedding(s) "
            f"but {batch_size} were requested. The API response may be malformed."
        )

    # Dimension validation on every vector
    for i, vec in enumerate(vectors):
        if len(vec) != VECTOR_DIM:
            raise ValueError(
                f"Embedding {i} has dimension {len(vec)} but expected {VECTOR_DIM}. "
                f"Check that the model endpoint matches the configured VECTOR_DIM."
            )

    return vectors


def embed(texts: list[str]) -> list[list[float]]:
    """
    Convert text strings into 384-dimensional embedding vectors via HF API.

    Sends texts in batches of EMBED_BATCH_SIZE (default 64) to avoid
    oversized HTTP requests. Each batch is retried independently.

    Args:
        texts: List of text strings to embed.

    Returns:
        List of embedding vectors — each a list of 384 floats.
        Order matches the input list exactly.

    Raises:
        RuntimeError: Non-retriable API errors (auth, bad request, exhausted retries).
        ValueError:   Response shape does not match request (count or dimension mismatch).
    """
    if not texts:
        return []

    all_vectors: list[list[float]] = []

    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        raw = _call_api_with_retry(batch)
        vectors = _normalise(raw, len(batch))
        all_vectors.extend(vectors)

    return all_vectors
