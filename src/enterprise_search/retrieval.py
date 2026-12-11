"""Dense, sparse (BM25), and hybrid (RRF) vector retrieval from Qdrant."""

from __future__ import annotations

import time

from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    Prefetch,
    SearchParams,
)

from enterprise_search.clients import Embedder
from enterprise_search.config import Settings
from enterprise_search.schemas import RetrievalMode, RetrievedChunk
from enterprise_search.sparse import BM25SparseEncoder
from enterprise_search.tracing import get_tracer


def build_source_filter(source_types: list[str] | None) -> Filter | None:
    """Build a Qdrant payload filter restricting results to specific source_type values."""
    if not source_types:
        return None
    cleaned = [s.strip() for s in source_types if s and s.strip()]
    if not cleaned:
        return None
    return Filter(
        must=[FieldCondition(key="source_type", match=MatchAny(any=cleaned))]
    )


def collection_uses_named_vectors(qdrant_client: QdrantClient, collection_name: str) -> bool:
    """Return True if the target Qdrant collection uses named vectors (Slice 3+)."""
    info = qdrant_client.get_collection(collection_name)
    return isinstance(info.config.params.vectors, dict)


def _points_to_chunks(points) -> list[RetrievedChunk]:
    """Convert Qdrant ScoredPoint records into RetrievedChunk models."""
    chunks: list[RetrievedChunk] = []
    for point in points:
        payload = point.payload or {}
        raw_meta = payload.get("metadata")
        chunks.append(
            RetrievedChunk(
                doc_id=str(payload.get("doc_id", "")),
                chunk_index=int(payload.get("chunk_index", 0)),
                source_type=str(payload.get("source_type", "")),
                title=str(payload.get("title", "")),
                text=str(payload.get("text", "")),
                score=float(point.score),
                section=payload.get("section"),
                author=payload.get("author"),
                timestamp=payload.get("timestamp"),
                chunking_strategy=str(payload.get("chunking_strategy", "fixed")),
                metadata=dict(raw_meta) if isinstance(raw_meta, dict) else {},
            )
        )
    return chunks


def retrieve(
    query: str,
    top_k: int | None,
    embedder: Embedder,
    qdrant_client: QdrantClient,
    settings: Settings,
    retrieval_mode: RetrievalMode | None = None,
    source_types: list[str] | None = None,
    hnsw_ef: int | None = None,
    sparse_encoder: BM25SparseEncoder | None = None,
    named_vectors: bool | None = None,
) -> tuple[list[RetrievedChunk], float, float]:
    """Embed/encode a query and retrieve top-k matches from Qdrant (dense, sparse, or hybrid RRF)."""
    k = top_k or settings.top_k
    mode: RetrievalMode = retrieval_mode or settings.retrieval_mode
    ef = hnsw_ef if hnsw_ef is not None else settings.hnsw_ef
    search_params = SearchParams(hnsw_ef=ef) if ef is not None else None
    qfilter = build_source_filter(source_types)
    prefetch_limit = max(settings.rrf_prefetch_limit, k)

    is_named = (
        named_vectors
        if named_vectors is not None
        else collection_uses_named_vectors(qdrant_client, settings.qdrant_collection)
    )
    if mode in ("sparse", "hybrid") and not is_named:
        raise ValueError(
            f"Collection '{settings.qdrant_collection}' does not use named dense/sparse vectors "
            f"(required for retrieval_mode='{mode}'). Use retrieval_mode='dense' or ingest with --hybrid."
        )

    encoder = sparse_encoder or BM25SparseEncoder()
    tracer = get_tracer()

    with tracer.start_as_current_span("rag.retrieve") as span:
        span.set_attribute("retrieval.top_k", k)
        span.set_attribute("retrieval.collection", settings.qdrant_collection)
        span.set_attribute("retrieval.mode", mode)
        span.set_attribute("retrieval.prefetch_limit", prefetch_limit)
        if source_types:
            span.set_attribute("retrieval.source_types", ",".join(source_types))
        if ef is not None:
            span.set_attribute("retrieval.hnsw_ef", ef)

        embed_ms = 0.0
        search_ms = 0.0
        dense_vec: list[float] | None = None
        sparse_vec = None

        t0 = time.perf_counter()
        if mode in ("dense", "hybrid"):
            dense_vec = embedder.embed_query(query)
        if mode in ("sparse", "hybrid"):
            sparse_vec = encoder.encode_query(query)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        if mode == "sparse":
            assert sparse_vec is not None
            if not sparse_vec.indices:
                span.set_attribute("retrieval.embed_ms", round(embed_ms, 2))
                span.set_attribute("retrieval.search_ms", 0.0)
                span.set_attribute("retrieval.num_results", 0)
                return [], embed_ms, 0.0

            t1 = time.perf_counter()
            response = qdrant_client.query_points(
                collection_name=settings.qdrant_collection,
                query=sparse_vec,
                using="sparse",
                query_filter=qfilter,
                limit=k,
                with_payload=True,
            )
            search_ms = (time.perf_counter() - t1) * 1000.0
        elif mode == "dense" or (mode == "hybrid" and sparse_vec is not None and not sparse_vec.indices):
            assert dense_vec is not None
            t1 = time.perf_counter()
            response = qdrant_client.query_points(
                collection_name=settings.qdrant_collection,
                query=dense_vec,
                using="dense" if is_named else None,
                query_filter=qfilter,
                search_params=search_params,
                limit=k,
                with_payload=True,
            )
            search_ms = (time.perf_counter() - t1) * 1000.0
        else:
            assert dense_vec is not None and sparse_vec is not None
            t1 = time.perf_counter()
            response = qdrant_client.query_points(
                collection_name=settings.qdrant_collection,
                prefetch=[
                    Prefetch(
                        query=dense_vec,
                        using="dense",
                        filter=qfilter,
                        params=search_params,
                        limit=prefetch_limit,
                    ),
                    Prefetch(
                        query=sparse_vec,
                        using="sparse",
                        filter=qfilter,
                        limit=prefetch_limit,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=k,
                with_payload=True,
            )
            search_ms = (time.perf_counter() - t1) * 1000.0

        chunks = _points_to_chunks(response.points)
        span.set_attribute("retrieval.embed_ms", round(embed_ms, 2))
        span.set_attribute("retrieval.search_ms", round(search_ms, 2))
        span.set_attribute("retrieval.num_results", len(chunks))
        return chunks, embed_ms, search_ms
