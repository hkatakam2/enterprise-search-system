"""Stage-2 cross-encoder reranking via Amazon Bedrock (Cohere Rerank 3.5)."""

from __future__ import annotations

import logging
import time
from typing import Any, Protocol

import boto3
from botocore.exceptions import ClientError

from enterprise_search.schemas import RetrievedChunk
from enterprise_search.tracing import get_tracer

logger = logging.getLogger(__name__)

_RETRYABLE_ERROR_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
}


class Reranker(Protocol):
    """Protocol for Stage-2 reranking backends."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> tuple[list[RetrievedChunk], float]:
        """Rerank candidate chunks for a query and return (reranked_chunks, rerank_ms)."""
        ...


class BedrockReranker:
    """Reranker backed by Amazon Bedrock Runtime (`bedrock-agent-runtime` `rerank` API)."""

    def __init__(
        self,
        region_name: str = "us-east-1",
        model_id: str = "cohere.rerank-v3-5:0",
        client: Any | None = None,
        max_attempts: int = 5,
        base_delay: float = 1.0,
    ) -> None:
        self.region_name = region_name
        self.model_id = model_id
        self._client = client
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self.model_arn = (
            model_id
            if model_id.startswith("arn:")
            else f"arn:aws:bedrock:{region_name}::foundation-model/{model_id}"
        )

    @property
    def client(self) -> Any:
        """Lazily construct the bedrock-agent-runtime boto3 client."""
        if self._client is None:
            self._client = boto3.client("bedrock-agent-runtime", region_name=self.region_name)
        return self._client

    def _call_with_retry(self, request_kwargs: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self.client.rerank(**request_kwargs)
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code not in _RETRYABLE_ERROR_CODES or attempt == self._max_attempts:
                    raise
                delay = self._base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "Transient Bedrock rerank error (%s, attempt %d/%d). Retrying in %.1fs...",
                    code,
                    attempt,
                    self._max_attempts,
                    delay,
                )
                time.sleep(delay)
        raise RuntimeError("Unreachable retry loop termination")

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> tuple[list[RetrievedChunk], float]:
        """Score and reorder candidate chunks using Bedrock Rerank, returning top_k chunks and latency."""
        if not chunks or top_k <= 0:
            return [], 0.0

        num_results = min(top_k, len(chunks))
        sources = [
            {
                "type": "INLINE",
                "inlineDocumentSource": {
                    "type": "TEXT",
                    "textDocument": {"text": chunk.text.strip() or " "},
                },
            }
            for chunk in chunks
        ]
        request_kwargs = {
            "queries": [{"type": "TEXT", "textQuery": {"text": query}}],
            "sources": sources,
            "rerankingConfiguration": {
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "numberOfResults": num_results,
                    "modelConfiguration": {
                        "modelArn": self.model_arn,
                    },
                },
            },
        }

        tracer = get_tracer()
        with tracer.start_as_current_span("rag.rerank") as span:
            span.set_attribute("rerank.provider", "aws_bedrock")
            span.set_attribute("rerank.model_id", self.model_id)
            span.set_attribute("rerank.region", self.region_name)
            span.set_attribute("rerank.candidates_in", len(chunks))
            span.set_attribute("rerank.top_k", num_results)

            t0 = time.perf_counter()
            response = self._call_with_retry(request_kwargs)
            rerank_ms = (time.perf_counter() - t0) * 1000.0

            raw_results = sorted(
                response.get("results", []),
                key=lambda item: float(item.get("relevanceScore", 0.0)),
                reverse=True,
            )

            reranked: list[RetrievedChunk] = []
            for item in raw_results[:num_results]:
                idx = int(item["index"])
                if idx < 0 or idx >= len(chunks):
                    continue
                rel_score = float(item["relevanceScore"])
                orig = chunks[idx]
                reranked.append(
                    orig.model_copy(
                        update={
                            "retrieval_score": orig.score,
                            "rerank_score": rel_score,
                            "score": rel_score,
                        }
                    )
                )

            span.set_attribute("rerank.results_out", len(reranked))
            span.set_attribute("rerank.latency_ms", round(rerank_ms, 2))
            return reranked, rerank_ms
