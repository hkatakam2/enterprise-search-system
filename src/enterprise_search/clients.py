"""Clients for Google Gemini LLM, Gemini embeddings, and Qdrant."""

import logging
import re
import time
from typing import Protocol

from google import genai
from google.genai import types
from google.genai.errors import APIError
from qdrant_client import QdrantClient

from enterprise_search.config import Settings

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Protocol for text embedding providers so backends can be swapped cleanly."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document chunks."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        ...


def get_genai_client(settings: Settings) -> genai.Client:
    """Create a Google GenAI SDK client."""
    return genai.Client(api_key=settings.gemini_api_key)


def get_qdrant_client(settings: Settings) -> QdrantClient:
    """Create a Qdrant client."""
    return QdrantClient(url=settings.qdrant_url)


_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


def _compute_retry_delay(exc: Exception, attempt: int, base_delay: float) -> float:
    """Respect server-suggested retry delay when present, otherwise use exponential backoff."""
    exp_delay = base_delay * (2 ** (attempt - 1))
    match = _RETRY_IN_RE.search(str(exc))
    if match:
        return max(exp_delay, float(match.group(1)) + 2.0)
    return exp_delay


def retry_on_transient_error(
    func,
    *,
    max_attempts: int = 6,
    base_delay: float = 2.0,
):
    """Retry a callable with exponential backoff on transient Gemini API errors."""
    for attempt in range(1, max_attempts + 1):
        try:
            return func()
        except APIError as exc:
            status = getattr(exc, "code", None)
            is_retryable = status in {429, 500, 502, 503, 504} or (
                status is None and ("429" in str(exc) or "503" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc))
            )
            if not is_retryable or attempt == max_attempts:
                raise
            delay = _compute_retry_delay(exc, attempt, base_delay)
            logger.warning(
                "Transient Gemini API error (status=%s, attempt %d/%d). Retrying in %.1fs...",
                status,
                attempt,
                max_attempts,
                delay,
            )
            time.sleep(delay)
        except Exception as exc:
            if attempt == max_attempts:
                raise
            if any(code in str(exc) for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "timed out")):
                delay = _compute_retry_delay(exc, attempt, base_delay)
                logger.warning(
                    "Transient error (%s, attempt %d/%d). Retrying in %.1fs...",
                    exc,
                    attempt,
                    max_attempts,
                    delay,
                )
                time.sleep(delay)
            else:
                raise


class GeminiEmbedder:
    """Embedding wrapper around google-genai supporting batched document and query embeddings."""

    def __init__(
        self,
        client: genai.Client,
        model: str = "gemini-embedding-001",
        dim: int = 768,
        batch_size: int = 64,
    ) -> None:
        self._client = client
        self._model = model
        self._dim = dim
        self._batch_size = batch_size

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._dim,
        )
        response = retry_on_transient_error(
            lambda: self._client.models.embed_content(
                model=self._model,
                contents=texts,
                config=config,
            )
        )
        return [list(emb.values) for emb in response.embeddings]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts in batches using RETRIEVAL_DOCUMENT task type."""
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query using RETRIEVAL_QUERY task type."""
        return self._embed_batch([text], task_type="RETRIEVAL_QUERY")[0]
