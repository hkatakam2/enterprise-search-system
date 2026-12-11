"""End-to-end RAG pipeline orchestrating hybrid retrieval and generation."""

from __future__ import annotations

import time
from functools import lru_cache

from enterprise_search.clients import GeminiEmbedder, get_genai_client, get_qdrant_client
from enterprise_search.config import Settings, get_settings
from enterprise_search.generation import generate_answer
from enterprise_search.reranking import BedrockReranker, Reranker
from enterprise_search.retrieval import collection_uses_named_vectors, retrieve
from enterprise_search.schemas import LatencyBreakdown, QueryResponse, RetrievalMode
from enterprise_search.sparse import BM25SparseEncoder
from enterprise_search.tracing import get_tracer


class RAGPipeline:
    """Two-stage (hybrid dense+sparse RRF -> Bedrock Cohere Rerank) + Gemini generation pipeline."""

    def __init__(
        self,
        settings: Settings | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.genai_client = get_genai_client(self.settings)
        self.embedder = GeminiEmbedder(
            client=self.genai_client,
            model=self.settings.embedding_model,
            dim=self.settings.embedding_dim,
        )
        self.qdrant_client = get_qdrant_client(self.settings)
        self.sparse_encoder = BM25SparseEncoder()
        self._reranker: Reranker | None = reranker
        self._named_vectors: bool | None = None
        try:
            if self.qdrant_client.collection_exists(self.settings.qdrant_collection):
                self._named_vectors = collection_uses_named_vectors(
                    self.qdrant_client, self.settings.qdrant_collection
                )
        except Exception:
            self._named_vectors = None

    def _get_reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = BedrockReranker(
                region_name=self.settings.aws_region,
                model_id=self.settings.bedrock_rerank_model,
            )
        return self._reranker

    def query(
        self,
        question: str,
        top_k: int | None = None,
        retrieval_mode: RetrievalMode | None = None,
        source_types: list[str] | None = None,
        hnsw_ef: int | None = None,
        use_rerank: bool | None = None,
        rerank_candidates: int | None = None,
    ) -> QueryResponse:
        """Run retrieval, optional Bedrock reranking, and generation for a single user question."""
        resolved_mode: RetrievalMode = retrieval_mode or self.settings.retrieval_mode
        final_k = top_k or self.settings.top_k
        should_rerank = self.settings.rerank_enabled if use_rerank is None else use_rerank
        candidate_k = (
            max(rerank_candidates or self.settings.rerank_candidates, final_k)
            if should_rerank
            else final_k
        )

        tracer = get_tracer()
        with tracer.start_as_current_span("rag.query") as span:
            span.set_attribute("rag.question_length", len(question))
            span.set_attribute("rag.retrieval_mode", resolved_mode)
            span.set_attribute("rag.rerank_enabled", should_rerank)
            if should_rerank:
                span.set_attribute("rag.rerank_candidates", candidate_k)
            t_start = time.perf_counter()

            chunks, embed_ms, search_ms = retrieve(
                query=question,
                top_k=candidate_k,
                embedder=self.embedder,
                qdrant_client=self.qdrant_client,
                settings=self.settings,
                retrieval_mode=resolved_mode,
                source_types=source_types,
                hnsw_ef=hnsw_ef,
                sparse_encoder=self.sparse_encoder,
                named_vectors=self._named_vectors,
            )
            retrieval_ms = embed_ms + search_ms

            if should_rerank and chunks:
                chunks, rerank_ms = self._get_reranker().rerank(
                    query=question,
                    chunks=chunks,
                    top_k=final_k,
                )
            else:
                rerank_ms = 0.0

            gen = generate_answer(
                query=question,
                chunks=chunks,
                genai_client=self.genai_client,
                settings=self.settings,
            )
            total_ms = (time.perf_counter() - t_start) * 1000.0

            span.set_attribute("rag.embed_ms", round(embed_ms, 2))
            span.set_attribute("rag.search_ms", round(search_ms, 2))
            span.set_attribute("rag.retrieval_ms", round(retrieval_ms, 2))
            span.set_attribute("rag.rerank_ms", round(rerank_ms, 2))
            span.set_attribute("rag.generate_ms", round(gen.generate_ms, 2))
            span.set_attribute("rag.verify_ms", round(gen.verify_ms, 2))
            span.set_attribute("rag.total_ms", round(total_ms, 2))
            span.set_attribute("rag.num_citations", len(gen.citations))
            span.set_attribute("rag.abstained", gen.abstained)
            span.set_attribute("rag.verification_valid", gen.verification.is_valid)
            span.set_attribute("rag.citation_attempts", gen.verification.attempts)

            return QueryResponse(
                question=question,
                answer=gen.answer,
                citations=gen.citations,
                abstained=gen.abstained,
                abstention_reason=gen.abstention_reason,
                verification=gen.verification,
                retrieved_chunks=chunks,
                latency=LatencyBreakdown(
                    embed_ms=round(embed_ms, 2),
                    search_ms=round(search_ms, 2),
                    retrieval_ms=round(retrieval_ms, 2),
                    rerank_ms=round(rerank_ms, 2),
                    generate_ms=round(gen.generate_ms, 2),
                    verify_ms=round(gen.verify_ms, 2),
                    total_ms=round(total_ms, 2),
                ),
                retrieval_mode=resolved_mode,
                source_types=source_types,
                rerank_enabled=should_rerank,
                rerank_candidates=candidate_k if should_rerank else None,
            )


@lru_cache
def get_pipeline() -> RAGPipeline:
    """Return a cached RAGPipeline instance."""
    return RAGPipeline(get_settings())


def run_rag_pipeline(
    question: str,
    top_k: int | None = None,
    retrieval_mode: RetrievalMode | None = None,
    source_types: list[str] | None = None,
    hnsw_ef: int | None = None,
    use_rerank: bool | None = None,
    rerank_candidates: int | None = None,
) -> QueryResponse:
    """Convenience entrypoint using the cached RAGPipeline."""
    return get_pipeline().query(
        question=question,
        top_k=top_k,
        retrieval_mode=retrieval_mode,
        source_types=source_types,
        hnsw_ef=hnsw_ef,
        use_rerank=use_rerank,
        rerank_candidates=rerank_candidates,
    )
