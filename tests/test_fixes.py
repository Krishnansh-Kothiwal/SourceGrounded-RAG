"""
tests/test_fixes.py

Focused tests for the 5-priority targeted fixes applied to SourceGrounded-RAG.
All external I/O (HF API, Gemini, Qdrant, filesystem) is mocked.

Run:
    .venv\\Scripts\\python -m pytest tests/test_fixes.py -v
"""

import sys
import time
import types
import unittest
from unittest.mock import MagicMock, patch, call

# ---------------------------------------------------------------------------
# Test 1 & 2 & 3 & 4 — generator._should_refuse
# ---------------------------------------------------------------------------
class TestShouldRefuse(unittest.TestCase):
    """Tests for the corrected _should_refuse() confidence logic."""

    def setUp(self):
        # Import after patching so google.genai client init doesn't fail.
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key", "HF_TOKEN": "test"}):
            with patch("google.genai.Client"):
                from generation.generator import _should_refuse, MIN_RETRIEVAL_SCORE
                self._should_refuse = _should_refuse
                self._threshold = MIN_RETRIEVAL_SCORE

    # Test 1: best_vector_score=0.0 is compared directly to threshold — no fallthrough
    def test_zero_vector_score_triggers_refusal(self):
        """0.0 is a valid cosine score and must be compared, not treated as missing."""
        chunks = [{"text": "some text", "source": "doc.pdf", "page": 1}]
        should_refuse, reason = self._should_refuse(
            chunks, best_vector_score=0.0, is_summary=False
        )
        self.assertTrue(should_refuse)
        self.assertIn("Top vector similarity", reason)
        self.assertIn("0.000", reason)
        # Confirm 0.0 < MIN_RETRIEVAL_SCORE (0.30) is what triggered it
        self.assertLess(0.0, self._threshold)

    # Test 2: RRF score cannot affect refusal — only best_vector_score is passed in
    def test_rrf_score_cannot_affect_refusal(self):
        """The function signature takes best_vector_score explicitly.
        RRF scores are never seen by _should_refuse."""
        chunks = [{"text": "x", "source": "doc.pdf", "rrf_score": 0.999, "page": None}]
        # Pass a low vector score — refusal should fire regardless of rrf_score in chunk.
        should_refuse, reason = self._should_refuse(
            chunks, best_vector_score=0.05, is_summary=False
        )
        self.assertTrue(should_refuse)
        # Should NOT mention rrf_score in the reason
        self.assertNotIn("rrf", reason.lower())
        self.assertIn("vector similarity", reason.lower())

    # Test 3: Summary query with chunks bypasses score threshold
    def test_summary_with_chunks_bypasses_threshold(self):
        """is_summary=True skips the cosine threshold when chunks are present."""
        chunks = [{"text": "x", "source": "doc.pdf", "page": 1}]
        # Even with a very low score, summary should not be refused.
        should_refuse, reason = self._should_refuse(
            chunks, best_vector_score=0.01, is_summary=True
        )
        self.assertFalse(should_refuse)
        self.assertEqual(reason, "")

    # Test 4: Summary query with NO chunks still refuses
    def test_summary_with_no_chunks_still_refuses(self):
        """Summary bypass does not apply when no chunks at all were retrieved."""
        should_refuse, reason = self._should_refuse(
            [], best_vector_score=0.0, is_summary=True
        )
        self.assertTrue(should_refuse)
        self.assertIn("No document context", reason)


# ---------------------------------------------------------------------------
# Test 5 & 6 & 7 — embedder.embed (retry and validation)
# ---------------------------------------------------------------------------
class TestEmbedder(unittest.TestCase):
    """Tests for retry logic and validation in retrieval/embedder.py."""

    def _make_response(self, status_code: int, json_data=None, text=""):
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = json_data if json_data is not None else []
        resp.text = text
        return resp

    def _fake_vectors(self, n: int, dim: int = 384):
        return [[0.1] * dim for _ in range(n)]

    # Test 5: HF 429 retried; succeeds on 3rd attempt
    def test_429_retried_succeeds_on_third(self):
        """A 429 response causes retry. Succeeds when 3rd attempt returns 200."""
        from retrieval.embedder import embed, VECTOR_DIM

        vectors = self._fake_vectors(2, VECTOR_DIM)
        with patch("retrieval.embedder.time.sleep") as mock_sleep, \
             patch("retrieval.embedder.requests.post") as mock_post:
            mock_post.side_effect = [
                self._make_response(429, text="rate limited"),
                self._make_response(429, text="rate limited"),
                self._make_response(200, json_data=vectors),
            ]
            result = embed(["hello", "world"])
            self.assertEqual(len(result), 2)
            self.assertEqual(mock_post.call_count, 3)
            # Sleep must have been called twice (between attempt 1→2 and 2→3)
            self.assertEqual(mock_sleep.call_count, 2)

    # Test 6: HF 401 fails immediately, not retried
    def test_401_fails_immediately_no_retry(self):
        """A 401 response is a permanent auth error and must NOT be retried."""
        from retrieval.embedder import embed

        with patch("retrieval.embedder.requests.post") as mock_post:
            mock_post.return_value = self._make_response(401, text="Unauthorized")
            with self.assertRaises(RuntimeError) as ctx:
                embed(["hello"])
            self.assertIn("401", str(ctx.exception))
            # Called exactly once — no retry
            self.assertEqual(mock_post.call_count, 1)

    # Test 7: Embedding count mismatch raises ValueError
    def test_embedding_count_mismatch_raises(self):
        """If API returns fewer embeddings than inputs, ValueError is raised."""
        from retrieval.embedder import embed, VECTOR_DIM

        # 3 inputs but only 2 vectors returned
        vectors = self._fake_vectors(2, VECTOR_DIM)
        with patch("retrieval.embedder.requests.post") as mock_post:
            mock_post.return_value = self._make_response(200, json_data=vectors)
            with self.assertRaises(ValueError) as ctx:
                embed(["a", "b", "c"])
            self.assertIn("2", str(ctx.exception))
            self.assertIn("3", str(ctx.exception))


# ---------------------------------------------------------------------------
# Test 8 — rag_pipeline ingestion atomicity
# ---------------------------------------------------------------------------
class TestIngestionAtomicity(unittest.TestCase):
    """Failed phase-1 ingestion must leave existing indexes untouched."""

    def test_embed_failure_preserves_existing_corpus(self):
        """If embed() raises during phase 1, reset_collection and BM25.reset
        must NOT be called — the existing indexes stay intact."""
        import retrieval.vector_store as rvs
        import retrieval.bm25_store as rbs
        from ingestion.loaders import load_document
        from ingestion.preprocessor import preprocess_pages
        from ingestion.chunker import chunk_pages

        mock_pages = [{"text": "Hello world.", "page": 1}]
        mock_preprocessed = [{"text": "Hello world.", "page": 1, "is_table": False}]
        mock_chunks = [{"text": "Hello world.", "page": 1, "source": "test.txt",
                        "doc_type": "txt", "chunk_index": 0, "is_table": False,
                        "token_count": 3}]

        with patch("rag_pipeline.load_document", return_value=mock_pages), \
             patch("rag_pipeline.preprocess_pages", return_value=mock_preprocessed), \
             patch("rag_pipeline.chunk_pages", return_value=mock_chunks), \
             patch("rag_pipeline.embed", side_effect=RuntimeError("HF API down")), \
             patch("rag_pipeline.reset_collection") as mock_reset, \
             patch.object(rbs._store, "reset") as mock_bm25_reset:

            from rag_pipeline import ingest_documents
            with self.assertRaises(RuntimeError):
                ingest_documents([("/fake/test.txt", "test.txt")])

            # Phase 2 (commit) must NOT have been triggered
            mock_reset.assert_not_called()
            mock_bm25_reset.assert_not_called()


if __name__ == "__main__":
    unittest.main()
