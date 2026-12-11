"""Chunking and ingestion pipeline into Qdrant (fixed/source-aware, dense or hybrid)."""

from __future__ import annotations

import argparse
import math
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    ScalarQuantization,
    ScalarQuantizationConfig,
    ScalarType,
    SparseVectorParams,
    VectorParams,
)
from tqdm import tqdm

from enterprise_search.chunking import ChunkingStrategy, chunk_document, count_tokens, get_encoding
from enterprise_search.clients import GeminiEmbedder, get_genai_client, get_qdrant_client
from enterprise_search.config import get_settings
from enterprise_search.schemas import Chunk, Document
from enterprise_search.sparse import BM25SparseEncoder, tokenize_bm25

DEFAULT_CORPUS_PATH = Path("data/processed/corpus_subset.parquet")
QuantizationMode = Literal["none", "int8"]


def build_chunks(
    corpus_path: Path,
    chunk_size: int,
    chunk_overlap: int,
    strategy: ChunkingStrategy = "source_aware",
    limit: int | None = None,
) -> list[Chunk]:
    """Load corpus parquet and split each document into chunks using the chosen strategy."""
    table = pq.read_table(corpus_path, columns=["doc_id", "source_type", "title", "content"])
    rows = table.to_pylist()
    if limit is not None:
        rows = rows[:limit]

    encoding = get_encoding()
    all_chunks: list[Chunk] = []

    for row in tqdm(rows, desc=f"Chunking documents ({strategy})", unit="doc"):
        doc = Document(
            doc_id=str(row["doc_id"]),
            source_type=str(row.get("source_type") or "unknown"),
            title=str(row.get("title") or "").strip(),
            content=str(row.get("content") or "").strip(),
        )
        all_chunks.extend(
            chunk_document(
                doc=doc,
                strategy=strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                encoding=encoding,
            )
        )
    return all_chunks


def print_dry_run_summary(chunks: list[Chunk], encoding: tiktoken.Encoding | None = None) -> None:
    """Print per-source chunk counts and token-length distribution."""
    enc = get_encoding(encoding)
    by_source: dict[str, list[Chunk]] = defaultdict(list)
    docs_by_source: dict[str, set[str]] = defaultdict(set)
    for chunk in chunks:
        by_source[chunk.source_type].append(chunk)
        docs_by_source[chunk.source_type].add(chunk.doc_id)

    print("\n=== CHUNKING DRY-RUN SUMMARY ===")
    print("| source_type | docs | chunks | avg_tokens | p95_tokens | max_tokens |")
    print("|---|---:|---:|---:|---:|---:|")
    all_lengths: list[int] = []
    all_docs: set[str] = set()
    for src in sorted(by_source):
        src_chunks = by_source[src]
        lengths = [count_tokens(c.text, enc) for c in src_chunks]
        all_lengths.extend(lengths)
        all_docs.update(docs_by_source[src])
        arr = np.array(lengths, dtype=float)
        print(
            f"| {src} | {len(docs_by_source[src])} | {len(src_chunks)} | "
            f"{np.mean(arr):.1f} | {np.percentile(arr, 95):.0f} | {int(np.max(arr))} |"
        )
    if all_lengths:
        arr = np.array(all_lengths, dtype=float)
        print(
            f"| **TOTAL** | **{len(all_docs)}** | **{len(chunks)}** | "
            f"**{np.mean(arr):.1f}** | **{np.percentile(arr, 95):.0f}** | **{int(np.max(arr))}** |"
        )


def point_id_for_chunk(doc_id: str, chunk_index: int) -> str:
    """Generate a deterministic UUID5 point ID for idempotent Qdrant upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}::{chunk_index}"))


def truncate_and_normalize(vec: list[float], target_dim: int) -> list[float]:
    """Slice a Matryoshka dense vector to target_dim and L2-normalize it."""
    sliced = vec[:target_dim]
    norm = math.sqrt(sum(v * v for v in sliced))
    if norm <= 0.0:
        return sliced
    return [v / norm for v in sliced]


def _build_hnsw_config(
    hnsw_m: int | None,
    hnsw_ef_construct: int | None,
) -> HnswConfigDiff | None:
    if hnsw_m is None and hnsw_ef_construct is None:
        return None
    return HnswConfigDiff(m=hnsw_m, ef_construct=hnsw_ef_construct)


def _build_quantization_config(quantization: QuantizationMode) -> ScalarQuantization | None:
    if quantization != "int8":
        return None
    return ScalarQuantization(
        scalar=ScalarQuantizationConfig(
            type=ScalarType.INT8,
            quantile=0.99,
            always_ram=True,
        )
    )


def create_hybrid_collection(
    qdrant: QdrantClient,
    collection: str,
    embedding_dim: int,
    hnsw_m: int | None = None,
    hnsw_ef_construct: int | None = None,
    quantization: QuantizationMode = "none",
) -> None:
    """Create a Qdrant collection with named dense + IDF sparse vectors and payload indexes."""
    print(
        f"Creating hybrid Qdrant collection '{collection}' "
        f"(dense={embedding_dim}d COSINE, sparse=BM25 IDF, "
        f"hnsw_m={hnsw_m}, ef_construct={hnsw_ef_construct}, quantization={quantization})..."
    )
    qdrant.create_collection(
        collection_name=collection,
        vectors_config={
            "dense": VectorParams(
                size=embedding_dim,
                distance=Distance.COSINE,
                hnsw_config=_build_hnsw_config(hnsw_m, hnsw_ef_construct),
                quantization_config=_build_quantization_config(quantization),
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(modifier=Modifier.IDF),
        },
    )
    for field_name in ("source_type", "doc_id"):
        qdrant.create_payload_index(
            collection_name=collection,
            field_name=field_name,
            field_schema=PayloadSchemaType.KEYWORD,
        )


def compute_avgdl(texts: list[str]) -> float:
    """Compute average BM25 token length across texts (falling back to 220.0 if empty)."""
    if not texts:
        return 220.0
    total_tokens = sum(len(tokenize_bm25(t)) for t in texts)
    return max(total_tokens / len(texts), 1.0)


def ingest_chunks(
    chunks: list[Chunk],
    recreate: bool = False,
    collection_name: str | None = None,
    embed_batch_size: int = 64,
    upsert_batch_size: int = 100,
    hybrid: bool = True,
    embedding_dim: int | None = None,
    hnsw_m: int | None = None,
    hnsw_ef_construct: int | None = None,
    quantization: QuantizationMode = "none",
) -> int:
    """Embed chunks with Gemini (and optional BM25 sparse vectors) and upsert into Qdrant."""
    settings = get_settings()
    dim = embedding_dim or settings.embedding_dim
    genai_client = get_genai_client(settings)
    embedder = GeminiEmbedder(
        client=genai_client,
        model=settings.embedding_model,
        dim=dim,
        batch_size=embed_batch_size,
    )
    qdrant = get_qdrant_client(settings)

    collection = collection_name or settings.qdrant_collection
    exists = qdrant.collection_exists(collection)
    if recreate and exists:
        print(f"Recreating Qdrant collection '{collection}'...")
        qdrant.delete_collection(collection)
        exists = False

    if not exists:
        if hybrid:
            create_hybrid_collection(
                qdrant=qdrant,
                collection=collection,
                embedding_dim=dim,
                hnsw_m=hnsw_m,
                hnsw_ef_construct=hnsw_ef_construct,
                quantization=quantization,
            )
        else:
            print(
                f"Creating Qdrant collection '{collection}' "
                f"(dim={dim}, distance=COSINE)..."
            )
            qdrant.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(
                    size=dim,
                    distance=Distance.COSINE,
                    hnsw_config=_build_hnsw_config(hnsw_m, hnsw_ef_construct),
                    quantization_config=_build_quantization_config(quantization),
                ),
            )

    sparse_encoder = (
        BM25SparseEncoder(avgdl=compute_avgdl([c.text for c in chunks]))
        if hybrid
        else None
    )

    for start in tqdm(range(0, len(chunks), embed_batch_size), desc="Embedding & upserting", unit="batch"):
        batch_chunks = chunks[start : start + embed_batch_size]
        batch_vectors = embedder.embed_documents([c.text for c in batch_chunks])
        batch_points: list[PointStruct] = []
        for chunk, vec in zip(batch_chunks, batch_vectors, strict=True):
            vector_field: dict | list[float]
            if sparse_encoder is not None:
                vector_field = {
                    "dense": vec,
                    "sparse": sparse_encoder.encode_document(chunk.text),
                }
            else:
                vector_field = vec
            batch_points.append(
                PointStruct(
                    id=point_id_for_chunk(chunk.doc_id, chunk.chunk_index),
                    vector=vector_field,
                    payload={
                        "doc_id": chunk.doc_id,
                        "chunk_index": chunk.chunk_index,
                        "source_type": chunk.source_type,
                        "title": chunk.title,
                        "text": chunk.text,
                        "section": chunk.section,
                        "author": chunk.author,
                        "timestamp": chunk.timestamp,
                        "chunking_strategy": chunk.chunking_strategy,
                        "metadata": chunk.metadata,
                    },
                )
            )
        for up_start in range(0, len(batch_points), upsert_batch_size):
            qdrant.upsert(
                collection_name=collection,
                points=batch_points[up_start : up_start + upsert_batch_size],
                wait=True,
            )

    info = qdrant.get_collection(collection)
    return int(info.points_count or 0)


def migrate_to_hybrid_collection(
    source_collection: str,
    target_collection: str,
    recreate: bool = False,
    embedding_dim: int | None = None,
    hnsw_m: int | None = None,
    hnsw_ef_construct: int | None = None,
    quantization: QuantizationMode = "none",
    upsert_batch_size: int = 200,
) -> int:
    """Copy dense vectors and payloads from an existing collection and add BM25 sparse vectors."""
    settings = get_settings()
    qdrant = get_qdrant_client(settings)

    if not qdrant.collection_exists(source_collection):
        raise ValueError(f"Source Qdrant collection '{source_collection}' does not exist.")

    print(f"Scrolling points from '{source_collection}'...")
    records = []
    offset = None
    while True:
        batch, next_offset = qdrant.scroll(
            collection_name=source_collection,
            limit=500,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        records.extend(batch)
        if next_offset is None:
            break
        offset = next_offset

    if not records:
        raise ValueError(f"Source collection '{source_collection}' has 0 points.")

    first_vec = records[0].vector
    if isinstance(first_vec, dict):
        src_dim = len(first_vec["dense"])
    else:
        assert first_vec is not None
        src_dim = len(first_vec)

    target_dim = embedding_dim or src_dim
    if target_dim > src_dim:
        raise ValueError(
            f"Requested embedding_dim={target_dim} exceeds source vector dim={src_dim}."
        )

    texts = [str((r.payload or {}).get("text", "")) for r in records]
    avgdl = compute_avgdl(texts)
    sparse_encoder = BM25SparseEncoder(avgdl=avgdl)
    print(f"Loaded {len(records):,} points from '{source_collection}' (src_dim={src_dim}, avgdl={avgdl:.1f} tokens).")

    exists = qdrant.collection_exists(target_collection)
    if recreate and exists:
        print(f"Recreating Qdrant collection '{target_collection}'...")
        qdrant.delete_collection(target_collection)
        exists = False

    if not exists:
        create_hybrid_collection(
            qdrant=qdrant,
            collection=target_collection,
            embedding_dim=target_dim,
            hnsw_m=hnsw_m,
            hnsw_ef_construct=hnsw_ef_construct,
            quantization=quantization,
        )

    for start in tqdm(range(0, len(records), upsert_batch_size), desc="Migrating to hybrid", unit="batch"):
        batch_recs = records[start : start + upsert_batch_size]
        points: list[PointStruct] = []
        for rec in batch_recs:
            raw_vec = rec.vector["dense"] if isinstance(rec.vector, dict) else rec.vector
            assert raw_vec is not None
            dense_vec = (
                truncate_and_normalize(list(raw_vec), target_dim)
                if target_dim < src_dim
                else list(raw_vec)
            )
            text = str((rec.payload or {}).get("text", ""))
            points.append(
                PointStruct(
                    id=rec.id,
                    vector={
                        "dense": dense_vec,
                        "sparse": sparse_encoder.encode_document(text),
                    },
                    payload=rec.payload or {},
                )
            )
        qdrant.upsert(collection_name=target_collection, points=points, wait=True)

    info = qdrant.get_collection(target_collection)
    return int(info.points_count or 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk and ingest EnterpriseRAG-Bench into Qdrant.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH, help="Path to corpus parquet.")
    parser.add_argument(
        "--strategy",
        choices=["fixed", "source_aware"],
        default="source_aware",
        help="Chunking strategy to apply.",
    )
    parser.add_argument("--collection", type=str, default=None, help="Target Qdrant collection name override.")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate the Qdrant collection.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of documents.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chunk the corpus and print per-source statistics without calling Gemini or Qdrant.",
    )
    parser.add_argument(
        "--hybrid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create hybrid collection with named dense + BM25 sparse vectors and payload indexes.",
    )
    parser.add_argument(
        "--from-collection",
        type=str,
        default=None,
        help="Migrate existing dense vectors & payloads from this collection instead of re-embedding.",
    )
    parser.add_argument("--embedding-dim", type=int, default=None, help="Override dense embedding dimension.")
    parser.add_argument("--hnsw-m", type=int, default=None, help="Optional HNSW m parameter.")
    parser.add_argument("--hnsw-ef-construct", type=int, default=None, help="Optional HNSW ef_construct parameter.")
    parser.add_argument(
        "--quantization",
        choices=["none", "int8"],
        default="none",
        help="Optional dense vector scalar quantization mode.",
    )
    args = parser.parse_args()

    settings = get_settings()
    target_collection = args.collection or settings.qdrant_collection

    if args.from_collection:
        total_points = migrate_to_hybrid_collection(
            source_collection=args.from_collection,
            target_collection=target_collection,
            recreate=args.recreate,
            embedding_dim=args.embedding_dim,
            hnsw_m=args.hnsw_m,
            hnsw_ef_construct=args.hnsw_ef_construct,
            quantization=args.quantization,
        )
        print(f"Qdrant collection '{target_collection}' now has {total_points:,} indexed chunks.")
        return

    chunks = build_chunks(
        corpus_path=args.corpus,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        strategy=args.strategy,
        limit=args.limit,
    )
    print(
        f"Prepared {len(chunks):,} chunks "
        f"(strategy={args.strategy}, chunk_size={settings.chunk_size}, overlap={settings.chunk_overlap})."
    )

    if args.dry_run:
        print_dry_run_summary(chunks)
        return

    total_points = ingest_chunks(
        chunks,
        recreate=args.recreate,
        collection_name=target_collection,
        hybrid=args.hybrid,
        embedding_dim=args.embedding_dim,
        hnsw_m=args.hnsw_m,
        hnsw_ef_construct=args.hnsw_ef_construct,
        quantization=args.quantization,
    )
    print(f"Qdrant collection '{target_collection}' now has {total_points:,} indexed chunks.")


if __name__ == "__main__":
    main()
