"""Unit tests for Amazon Bedrock Cohere Rerank and two-stage RAGPipeline retrieval."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from botocore.exceptions import ClientError

from enterprise_search.config import Settings
from enterprise_search.pipeline import RAGPipeline
from enterprise_search.reranking import BedrockReranker
from enterprise_search.schemas import (
    Citation,
    CitationVerification,
    GenerationResult,
    RetrievedChunk,
)


def _make_chunk(doc_id: str, text: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        doc_id=doc_id,
        chunk_index=0,
        source_type="confluence",
        title=f"Title {doc_id}",
        text=text,
        score=score,
        chunking_strategy="source_aware",
    )


class _FakeBedrockClient:
    def __init__(self, responses: list[dict | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def rerank(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class _FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class _FakeQdrantClient:
    def __init__(self, num_points: int = 30) -> None:
        self.num_points = num_points
        self.calls: list[dict] = []

    def collection_exists(self, collection_name: str) -> bool:
        return True

    def get_collection(self, collection_name: str):
        return SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors={"dense": object()}))
        )

    def query_points(self, **kwargs):
        self.calls.append(kwargs)
        limit = kwargs.get("limit", 5)
        points = [
            SimpleNamespace(
                score=round(1.0 - idx * 0.01, 4),
                payload={
                    "doc_id": f"doc_{idx}",
                    "chunk_index": 0,
                    "source_type": "jira",
                    "title": f"Ticket {idx}",
                    "text": f"Candidate chunk {idx}",
                    "section": "description",
                    "chunking_strategy": "source_aware",
                    "metadata": {},
                },
            )
            for idx in range(min(limit, self.num_points))
        ]
        return SimpleNamespace(points=points)


class _RecordingReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> tuple[list[RetrievedChunk], float]:
        self.calls.append((query, len(chunks), top_k))
        selected = [
            chunk.model_copy(
                update={
                    "retrieval_score": chunk.score,
                    "rerank_score": 0.99 - i * 0.05,
                    "score": 0.99 - i * 0.05,
                }
            )
            for i, chunk in enumerate(reversed(chunks[:top_k]))
        ]
        return selected, 12.5


def _make_settings(**overrides) -> Settings:
    base = {
        "gemini_api_key": "test-key",
        "qdrant_collection": "enterprise_search_slice3",
        "top_k": 5,
        "rerank_enabled": True,
        "rerank_candidates": 30,
        "aws_region": "us-east-1",
        "bedrock_rerank_model": "cohere.rerank-v3-5:0",
    }
    base.update(overrides)
    return Settings(**base)


class TestBedrockReranker(unittest.TestCase):
    """Tests for BedrockReranker payload construction, scoring, and retries."""

    def test_arn_construction(self) -> None:
        r1 = BedrockReranker(region_name="us-east-1", model_id="cohere.rerank-v3-5:0")
        self.assertEqual(
            r1.model_arn,
            "arn:aws:bedrock:us-east-1::foundation-model/cohere.rerank-v3-5:0",
        )
        custom_arn = "arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0"
        r2 = BedrockReranker(region_name="us-west-2", model_id=custom_arn)
        self.assertEqual(r2.model_arn, custom_arn)

    def test_rerank_payload_ordering_and_scores(self) -> None:
        chunks = [
            _make_chunk("doc_0", "Irrelevant note", score=0.91),
            _make_chunk("doc_1", "   ", score=0.82),
            _make_chunk("doc_2", "Exact outage root cause", score=0.65),
        ]
        fake_client = _FakeBedrockClient(
            responses=[
                {
                    "results": [
                        {"index": 0, "relevanceScore": 0.12},
                        {"index": 2, "relevanceScore": 0.94},
                    ]
                }
            ]
        )
        reranker = BedrockReranker(client=fake_client)
        out, latency_ms = reranker.rerank("What caused the outage?", chunks, top_k=2)

        self.assertGreaterEqual(latency_ms, 0.0)
        self.assertEqual([c.doc_id for c in out], ["doc_2", "doc_0"])
        self.assertEqual(out[0].retrieval_score, 0.65)
        self.assertEqual(out[0].rerank_score, 0.94)
        self.assertEqual(out[0].score, 0.94)
        self.assertEqual(out[1].retrieval_score, 0.91)
        self.assertEqual(out[1].rerank_score, 0.12)

        req = fake_client.calls[0]
        self.assertEqual(req["queries"], [{"type": "TEXT", "textQuery": {"text": "What caused the outage?"}}])
        self.assertEqual(len(req["sources"]), 3)
        self.assertEqual(
            req["sources"][1]["inlineDocumentSource"]["textDocument"]["text"],
            " ",
        )
        cfg = req["rerankingConfiguration"]["bedrockRerankingConfiguration"]
        self.assertEqual(cfg["numberOfResults"], 2)
        self.assertEqual(
            cfg["modelConfiguration"]["modelArn"],
            "arn:aws:bedrock:us-east-1::foundation-model/cohere.rerank-v3-5:0",
        )

    def test_empty_chunks_or_zero_top_k_skips_client(self) -> None:
        fake_client = _FakeBedrockClient(responses=[])
        reranker = BedrockReranker(client=fake_client)
        self.assertEqual(reranker.rerank("q", [], top_k=5), ([], 0.0))
        self.assertEqual(reranker.rerank("q", [_make_chunk("d1", "text")], top_k=0), ([], 0.0))
        self.assertEqual(fake_client.calls, [])

    def test_retries_on_throttling_exception(self) -> None:
        throttle = ClientError(
            error_response={"Error": {"Code": "ThrottlingException", "Message": "Slow down"}},
            operation_name="Rerank",
        )
        fake_client = _FakeBedrockClient(
            responses=[throttle, {"results": [{"index": 0, "relevanceScore": 0.88}]}]
        )
        reranker = BedrockReranker(client=fake_client, max_attempts=3, base_delay=0.0)
        out, _ = reranker.rerank("query", [_make_chunk("d1", "text", score=0.4)], top_k=1)
        self.assertEqual(len(fake_client.calls), 2)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].rerank_score, 0.88)


class TestTwoStagePipeline(unittest.TestCase):
    """Tests for two-stage retrieval + reranking orchestration in RAGPipeline."""

    def _build_pipeline(self, reranker: _RecordingReranker) -> tuple[RAGPipeline, _FakeQdrantClient]:
        settings = _make_settings()
        fake_qdrant = _FakeQdrantClient(num_points=50)
        with (
            patch("enterprise_search.pipeline.get_genai_client", return_value=object()),
            patch("enterprise_search.pipeline.get_qdrant_client", return_value=fake_qdrant),
        ):
            pipeline = RAGPipeline(settings=settings, reranker=reranker)
        pipeline.embedder = _FakeEmbedder()  # type: ignore[assignment]
        return pipeline, fake_qdrant

    def test_two_stage_fetches_candidates_and_reranks_to_top_k(self) -> None:
        reranker = _RecordingReranker()
        pipeline, fake_qdrant = self._build_pipeline(reranker)

        fake_citation = Citation(
            chunk_num=1,
            doc_id="doc_4",
            title="Ticket 4",
            source_type="jira",
            chunk_index=0,
            snippet="Candidate chunk 4",
        )
        with patch(
            "enterprise_search.pipeline.generate_answer",
            return_value=GenerationResult(
                answer="Answer [1]",
                citations=[fake_citation],
                abstained=False,
                verification=CitationVerification(is_valid=True, attempts=1, retried=False),
                generate_ms=25.0,
                verify_ms=0.2,
            ),
        ):
            resp = pipeline.query("Why did ENG-412 fail?", top_k=5, rerank_candidates=40)

        self.assertEqual(fake_qdrant.calls[0]["limit"], 40)
        self.assertEqual(reranker.calls, [("Why did ENG-412 fail?", 40, 5)])
        self.assertEqual(len(resp.retrieved_chunks), 5)
        self.assertTrue(resp.rerank_enabled)
        self.assertEqual(resp.rerank_candidates, 40)
        self.assertEqual(resp.latency.rerank_ms, 12.5)

    def test_use_rerank_false_skips_reranker_and_fetches_top_k(self) -> None:
        reranker = _RecordingReranker()
        pipeline, fake_qdrant = self._build_pipeline(reranker)

        with patch(
            "enterprise_search.pipeline.generate_answer",
            return_value=GenerationResult(
                answer="No docs contain this.",
                citations=[],
                abstained=True,
                abstention_reason="Missing info.",
                verification=CitationVerification(is_valid=True, attempts=1, retried=False),
                generate_ms=18.0,
                verify_ms=0.1,
            ),
        ):
            resp = pipeline.query("Why did ENG-412 fail?", top_k=5, use_rerank=False)

        self.assertEqual(fake_qdrant.calls[0]["limit"], 5)
        self.assertEqual(reranker.calls, [])
        self.assertFalse(resp.rerank_enabled)
        self.assertIsNone(resp.rerank_candidates)
        self.assertEqual(resp.latency.rerank_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
