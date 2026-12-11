"""Unit tests for BM25 sparse encoding, hybrid RRF retrieval, and filters."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from qdrant_client.models import Fusion, FusionQuery, Prefetch, SearchParams, SparseVector

from enterprise_search.config import Settings
from enterprise_search.retrieval import build_source_filter, retrieve
from enterprise_search.sparse import BM25SparseEncoder, token_to_index, tokenize_bm25


class _FakeEmbedder:
    def __init__(self, vec: list[float] | None = None) -> None:
        self.vec = vec or [0.1, 0.2, 0.3]
        self.calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.vec for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return self.vec


class _FakeQdrantClient:
    def __init__(self, named: bool = True) -> None:
        self.named = named
        self.calls: list[dict] = []

    def get_collection(self, collection_name: str):
        vectors = {"dense": object()} if self.named else object()
        return SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors=vectors))
        )

    def query_points(self, **kwargs):
        self.calls.append(kwargs)
        point = SimpleNamespace(
            score=0.95,
            payload={
                "doc_id": "doc_1",
                "chunk_index": 0,
                "source_type": "jira",
                "title": "ENG-412 outage",
                "text": "ENG-412 dsp-6-us-east error",
                "section": "description",
                "chunking_strategy": "source_aware",
                "metadata": {},
            },
        )
        return SimpleNamespace(points=[point])


def _make_settings(collection: str = "enterprise_search_slice3") -> Settings:
    return Settings(
        gemini_api_key="test-key",
        qdrant_collection=collection,
        rrf_prefetch_limit=30,
    )


class TestBM25SparseEncoder(unittest.TestCase):
    """Verify tokenization, determinism, sorting, and BM25 TF weighting."""

    def test_tokenization_preserves_identifiers_and_subparts(self) -> None:
        tokens = tokenize_bm25("Investigate ENG-412 on dsp-6-us-east with max_tokens=2048.")
        self.assertIn("eng-412", tokens)
        self.assertIn("eng", tokens)
        self.assertIn("412", tokens)
        self.assertIn("dsp-6-us-east", tokens)
        self.assertIn("dsp", tokens)
        self.assertIn("east", tokens)
        self.assertIn("max_tokens", tokens)
        self.assertIn("max", tokens)
        self.assertIn("tokens", tokens)
        self.assertNotIn("on", tokens)
        self.assertNotIn("with", tokens)

    def test_encode_document_and_query_deterministic_sorted_positive(self) -> None:
        enc = BM25SparseEncoder(avgdl=100.0)
        v1 = enc.encode_document("ENG-412 ENG-412 timeout on dsp-6-us-east")
        v2 = enc.encode_document("ENG-412 ENG-412 timeout on dsp-6-us-east")
        self.assertEqual(v1.indices, v2.indices)
        self.assertEqual(v1.values, v2.values)
        self.assertEqual(v1.indices, sorted(set(v1.indices)))
        self.assertTrue(all(val > 0.0 for val in v1.values))

        # Repeated term ENG-412 should have higher BM25 TF weight than single term timeout
        idx_eng = token_to_index("eng-412")
        idx_timeout = token_to_index("timeout")
        weights = dict(zip(v1.indices, v1.values, strict=True))
        self.assertGreater(weights[idx_eng], weights[idx_timeout])

        q = enc.encode_query("ENG-412 ENG-412 timeout")
        q_weights = dict(zip(q.indices, q.values, strict=True))
        self.assertEqual(q_weights[idx_eng], 2.0)
        self.assertEqual(q_weights[idx_timeout], 1.0)

    def test_empty_or_stopword_only_returns_empty_sparse_vector(self) -> None:
        enc = BM25SparseEncoder()
        self.assertEqual(enc.encode_document("").indices, [])
        self.assertEqual(enc.encode_query("the and of").indices, [])


class TestHybridRetrieval(unittest.TestCase):
    """Verify dense, sparse, hybrid RRF, filtering, hnsw_ef, and legacy fallback."""

    def test_dense_mode_uses_named_dense_vector_and_hnsw_ef(self) -> None:
        qdrant = _FakeQdrantClient(named=True)
        embedder = _FakeEmbedder()
        settings = _make_settings()

        chunks, _, _ = retrieve(
            query="What caused ENG-412?",
            top_k=5,
            embedder=embedder,
            qdrant_client=qdrant,
            settings=settings,
            retrieval_mode="dense",
            source_types=["jira"],
            hnsw_ef=128,
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(len(embedder.calls), 1)
        call = qdrant.calls[0]
        self.assertEqual(call["using"], "dense")
        self.assertEqual(call["search_params"], SearchParams(hnsw_ef=128))
        self.assertEqual(call["query_filter"], build_source_filter(["jira"]))

    def test_sparse_mode_skips_dense_embedder(self) -> None:
        qdrant = _FakeQdrantClient(named=True)
        embedder = _FakeEmbedder()
        settings = _make_settings()

        chunks, _, _ = retrieve(
            query="ENG-412 dsp-6-us-east",
            top_k=5,
            embedder=embedder,
            qdrant_client=qdrant,
            settings=settings,
            retrieval_mode="sparse",
            source_types=["jira", "slack"],
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(embedder.calls, [])
        call = qdrant.calls[0]
        self.assertEqual(call["using"], "sparse")
        self.assertIsInstance(call["query"], SparseVector)
        self.assertEqual(call["query_filter"], build_source_filter(["jira", "slack"]))

    def test_hybrid_mode_uses_rrf_prefetch_with_filters_inside_prefetch(self) -> None:
        qdrant = _FakeQdrantClient(named=True)
        embedder = _FakeEmbedder()
        settings = _make_settings()

        chunks, _, _ = retrieve(
            query="ENG-412 dsp-6-us-east",
            top_k=5,
            embedder=embedder,
            qdrant_client=qdrant,
            settings=settings,
            retrieval_mode="hybrid",
            source_types=["jira"],
            hnsw_ef=64,
        )
        self.assertEqual(len(chunks), 1)
        call = qdrant.calls[0]
        self.assertEqual(call["query"], FusionQuery(fusion=Fusion.RRF))
        prefetches = call["prefetch"]
        self.assertEqual(len(prefetches), 2)
        self.assertIsInstance(prefetches[0], Prefetch)
        self.assertEqual(prefetches[0].using, "dense")
        self.assertEqual(prefetches[0].limit, 30)
        self.assertEqual(prefetches[0].params, SearchParams(hnsw_ef=64))
        self.assertEqual(prefetches[0].filter, build_source_filter(["jira"]))
        self.assertEqual(prefetches[1].using, "sparse")
        self.assertEqual(prefetches[1].limit, 30)
        self.assertEqual(prefetches[1].filter, build_source_filter(["jira"]))

    def test_hybrid_empty_sparse_falls_back_to_dense(self) -> None:
        qdrant = _FakeQdrantClient(named=True)
        embedder = _FakeEmbedder()
        settings = _make_settings()

        retrieve(
            query="the and of",
            top_k=5,
            embedder=embedder,
            qdrant_client=qdrant,
            settings=settings,
            retrieval_mode="hybrid",
        )
        call = qdrant.calls[0]
        self.assertEqual(call["using"], "dense")
        self.assertNotIn("prefetch", call)

    def test_legacy_unnamed_collection_supports_dense_and_rejects_hybrid(self) -> None:
        qdrant = _FakeQdrantClient(named=False)
        embedder = _FakeEmbedder()
        settings = _make_settings("enterprise_search_slice2")

        retrieve(
            query="test query",
            top_k=5,
            embedder=embedder,
            qdrant_client=qdrant,
            settings=settings,
            retrieval_mode="dense",
        )
        self.assertIsNone(qdrant.calls[0]["using"])

        with self.assertRaises(ValueError):
            retrieve(
                query="test query",
                top_k=5,
                embedder=embedder,
                qdrant_client=qdrant,
                settings=settings,
                retrieval_mode="hybrid",
            )


if __name__ == "__main__":
    unittest.main()
