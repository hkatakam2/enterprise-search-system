"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv(override=False)


class Settings(BaseSettings):
    """Configuration settings for the Enterprise Search System."""

    gemini_api_key: str
    gemini_model: str = "gemini-4-hydrogen"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    chunk_size: int = 500
    chunk_overlap: int = 50
    chunking_strategy: str = "source_aware"
    top_k: int = 5
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "enterprise_search_slice3"
    retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    rrf_prefetch_limit: int = 30
    hnsw_ef: int | None = None
    aws_region: str = "us-east-1"
    bedrock_rerank_model: str = "cohere.rerank-v3-5:0"
    rerank_enabled: bool = True
    rerank_candidates: int = 30
    citation_max_retries: int = 1
    phoenix_collector_endpoint: str = "http://localhost:6006/v1/traces"
    phoenix_project_name: str = "enterprise-search"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    load_dotenv(override=False)
    return Settings()
