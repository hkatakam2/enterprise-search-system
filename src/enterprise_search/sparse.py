"""Pure-Python BM25 sparse vector encoder for Qdrant hybrid search (IDF applied server-side)."""

from __future__ import annotations

import re
import zlib
from collections import Counter

from qdrant_client.models import SparseVector

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "she",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_SPLIT_RE = re.compile(r"[-_./]")


def _keep_token(tok: str) -> bool:
    """Keep non-stopword tokens with length >= 2 (plus compound tokens)."""
    if tok in STOPWORDS:
        return False
    return len(tok) >= 2


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize text while preserving identifiers (e.g. ENG-412, dsp-6-us-east, max_tokens).

    For compound tokens containing '-', '_', '.', or '/', both the full compound
    token and its non-stopword alphanumeric sub-parts are emitted so exact
    identifiers and natural-language queries both match.
    """
    if not text:
        return []

    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if any(sep in raw for sep in ("-", "_", ".", "/")):
            if _keep_token(raw):
                tokens.append(raw)
            for part in _SPLIT_RE.split(raw):
                if _keep_token(part):
                    tokens.append(part)
        elif _keep_token(raw):
            tokens.append(raw)
    return tokens


def token_to_index(token: str) -> int:
    """Map a token deterministically to a 31-bit non-negative integer index."""
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


class BM25SparseEncoder:
    """Deterministic BM25 term-frequency encoder paired with Qdrant Modifier.IDF."""

    def __init__(self, k1: float = 1.2, b: float = 0.75, avgdl: float = 220.0) -> None:
        self.k1 = k1
        self.b = b
        self.avgdl = max(avgdl, 1.0)

    def encode_document(self, text: str) -> SparseVector:
        """Encode a document chunk into a BM25 TF-weighted SparseVector."""
        tokens = tokenize_bm25(text)
        if not tokens:
            return SparseVector(indices=[], values=[])

        dl = len(tokens)
        counts: Counter[int] = Counter(token_to_index(tok) for tok in tokens)
        norm = 1.0 - self.b + self.b * (dl / self.avgdl)

        indices = sorted(counts)
        values = [
            float((counts[idx] * (self.k1 + 1.0)) / (counts[idx] + self.k1 * norm))
            for idx in indices
        ]
        return SparseVector(indices=indices, values=values)

    def encode_query(self, text: str) -> SparseVector:
        """Encode a search query into a TF SparseVector (corpus IDF applied by Qdrant)."""
        tokens = tokenize_bm25(text)
        if not tokens:
            return SparseVector(indices=[], values=[])

        counts: Counter[int] = Counter(token_to_index(tok) for tok in tokens)
        indices = sorted(counts)
        values = [float(counts[idx]) for idx in indices]
        return SparseVector(indices=indices, values=values)
