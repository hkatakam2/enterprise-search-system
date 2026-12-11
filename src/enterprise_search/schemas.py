"""Pydantic schemas for documents, chunks, retrieval, citations, and API responses."""

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["dense", "sparse", "hybrid"]


class Document(BaseModel):
    """Raw enterprise document from EnterpriseRAG-Bench."""

    doc_id: str
    source_type: str
    title: str
    content: str


class Chunk(BaseModel):
    """Text chunk derived from a Document with optional source-aware metadata."""

    doc_id: str
    chunk_index: int
    source_type: str
    title: str
    text: str
    section: str | None = None
    author: str | None = None
    timestamp: str | None = None
    chunking_strategy: str = "fixed"
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Chunk returned from vector search with its similarity score."""

    doc_id: str
    chunk_index: int
    source_type: str
    title: str
    text: str
    score: float
    retrieval_score: float | None = None
    rerank_score: float | None = None
    section: str | None = None
    author: str | None = None
    timestamp: str | None = None
    chunking_strategy: str = "fixed"
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """Source citation mapped from a cited chunk in the generated answer."""

    chunk_num: int
    doc_id: str
    title: str
    source_type: str
    chunk_index: int
    snippet: str
    section: str | None = None


class StructuredGeneration(BaseModel):
    """Structured LLM response schema enforcing inline citations and explicit abstention."""

    answer: str = Field(
        ...,
        description="Grounded answer with inline [N] citations, or a clear abstention statement when abstained=true.",
    )
    cited_chunk_nums: list[int] = Field(
        default_factory=list,
        description="1-based chunk numbers referenced inline in answer (must be empty when abstained=true).",
    )
    abstained: bool = Field(
        ...,
        description="True when the provided context lacks enough information to answer the question.",
    )
    abstention_reason: str | None = Field(
        default=None,
        description="Brief explanation of what is missing when abstained=true; null otherwise.",
    )


class CitationVerification(BaseModel):
    """Outcome of deterministic Python verification on a structured generation."""

    is_valid: bool
    attempts: int = 1
    retried: bool = False
    violations: list[str] = Field(default_factory=list)
    invalid_chunk_nums: list[int] = Field(default_factory=list)
    fallback_abstained: bool = False


class GenerationResult(BaseModel):
    """Complete result returned by the generate -> verify -> retry loop."""

    answer: str
    citations: list[Citation]
    abstained: bool
    abstention_reason: str | None = None
    verification: CitationVerification
    generate_ms: float
    verify_ms: float = 0.0


class LatencyBreakdown(BaseModel):
    """Per-stage latency measurements in milliseconds."""

    embed_ms: float
    search_ms: float
    retrieval_ms: float
    rerank_ms: float = 0.0
    generate_ms: float
    verify_ms: float = 0.0
    total_ms: float


class QueryRequest(BaseModel):
    """Request body for POST /query."""

    question: str = Field(..., min_length=1, description="User question to answer.")
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Optional override for number of retrieved chunks.",
    )
    retrieval_mode: RetrievalMode | None = Field(
        default=None,
        description="Optional override: dense, sparse, or hybrid.",
    )
    source_types: list[str] | None = Field(
        default=None,
        description="Optional metadata filter on source_type.",
    )
    use_rerank: bool | None = Field(
        default=None,
        description="Optional override to enable or disable Stage-2 Bedrock reranking.",
    )
    rerank_candidates: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Optional override for Stage-1 candidate pool size passed to reranker.",
    )


class QueryResponse(BaseModel):
    """Response body for POST /query."""

    question: str
    answer: str
    citations: list[Citation]
    abstained: bool = False
    abstention_reason: str | None = None
    verification: CitationVerification | None = None
    retrieved_chunks: list[RetrievedChunk]
    latency: LatencyBreakdown
    retrieval_mode: str = "hybrid"
    source_types: list[str] | None = None
    rerank_enabled: bool = False
    rerank_candidates: int | None = None
