"""FastAPI service exposing /health and /query endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from enterprise_search.config import get_settings
from enterprise_search.pipeline import get_pipeline
from enterprise_search.schemas import QueryRequest, QueryResponse
from enterprise_search.tracing import init_tracing


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize Phoenix tracing and pipeline clients on startup."""
    settings = get_settings()
    init_tracing(settings, project_name=settings.phoenix_project_name)
    get_pipeline()
    yield


app = FastAPI(
    title="Enterprise Search System",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Verify Qdrant connectivity and report indexed chunk count and vector capabilities."""
    settings = get_settings()
    pipeline = get_pipeline()
    try:
        exists = pipeline.qdrant_client.collection_exists(settings.qdrant_collection)
        if not exists:
            return {
                "status": "degraded",
                "qdrant_collection": settings.qdrant_collection,
                "indexed_chunks": 0,
                "retrieval_mode": settings.retrieval_mode,
                "has_sparse_vectors": False,
                "rerank_enabled": settings.rerank_enabled,
                "bedrock_rerank_model": settings.bedrock_rerank_model,
                "rerank_candidates": settings.rerank_candidates,
                "citation_max_retries": settings.citation_max_retries,
            }
        info = pipeline.qdrant_client.get_collection(settings.qdrant_collection)
        sparse_cfg = getattr(info.config.params, "sparse_vectors", None)
        has_sparse = bool(isinstance(sparse_cfg, dict) and "sparse" in sparse_cfg)
        return {
            "status": "ok",
            "qdrant_collection": settings.qdrant_collection,
            "indexed_chunks": int(info.points_count or 0),
            "retrieval_mode": settings.retrieval_mode,
            "has_sparse_vectors": has_sparse,
            "rerank_enabled": settings.rerank_enabled,
            "bedrock_rerank_model": settings.bedrock_rerank_model,
            "rerank_candidates": settings.rerank_candidates,
            "citation_max_retries": settings.citation_max_retries,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Qdrant healthcheck failed: {exc}") from exc


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """Answer a question using two-stage (hybrid Qdrant + Bedrock Rerank) retrieval and Gemini generation."""
    pipeline = get_pipeline()
    return pipeline.query(
        question=request.question,
        top_k=request.top_k,
        retrieval_mode=request.retrieval_mode,
        source_types=request.source_types,
        use_rerank=request.use_rerank,
        rerank_candidates=request.rerank_candidates,
    )
