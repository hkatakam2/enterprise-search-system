"""Reproducible Qdrant hybrid & parameter-tuning benchmark over dev questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from enterprise_search.clients import Embedder, GeminiEmbedder, get_genai_client, get_qdrant_client
from enterprise_search.config import get_settings
from enterprise_search.retrieval import retrieve
from enterprise_search.schemas import RetrievalMode
from enterprise_search.sparse import BM25SparseEncoder
from scripts.evaluate import compute_retrieval_metrics, load_questions, percentile_summary
from scripts.ingest import migrate_to_hybrid_collection, truncate_and_normalize

DEFAULT_DEV_PATH = Path("data/processed/dev_questions.jsonl")
DEFAULT_OUTPUT_PATH = Path("eval_results/slice3_qdrant_tuning.json")


class CachedEmbedder(Embedder):
    """In-memory query embedding cache supporting optional Matryoshka truncation."""

    def __init__(self, query_vectors: dict[str, list[float]], target_dim: int | None = None) -> None:
        self._vectors = query_vectors
        self._target_dim = target_dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("CachedEmbedder only supports query embeddings.")

    def embed_query(self, text: str) -> list[float]:
        vec = self._vectors[text]
        if self._target_dim is not None and self._target_dim < len(vec):
            return truncate_and_normalize(vec, self._target_dim)
        return vec


def evaluate_variant(
    label: str,
    collection: str,
    mode: RetrievalMode,
    questions: list[dict],
    embedder: Embedder,
    qdrant_client,
    settings,
    sparse_encoder: BM25SparseEncoder,
    top_k: int = 5,
    hnsw_ef: int | None = None,
    source_types: list[str] | None = None,
) -> dict:
    """Run retrieval-only evaluation for one Qdrant configuration."""
    recalls: list[float] = []
    precisions: list[float] = []
    search_ms_list: list[float] = []
    total_ms_list: list[float] = []
    per_question: dict[str, dict] = {}
    filter_violations = 0

    local_settings = settings.model_copy(
        update={"qdrant_collection": collection, "retrieval_mode": mode}
    )

    for q in questions:
        chunks, embed_ms, search_ms = retrieve(
            query=q["question"],
            top_k=top_k,
            embedder=embedder,
            qdrant_client=qdrant_client,
            settings=local_settings,
            retrieval_mode=mode,
            source_types=source_types,
            hnsw_ef=hnsw_ef,
            sparse_encoder=sparse_encoder,
            named_vectors=True,
        )
        if source_types:
            allowed = set(source_types)
            for c in chunks:
                if c.source_type not in allowed:
                    filter_violations += 1

        retrieved_ids = [c.doc_id for c in chunks]
        expected_ids = q.get("expected_doc_ids") or []
        recall, precision = compute_retrieval_metrics(retrieved_ids, expected_ids)
        if recall is not None and precision is not None:
            recalls.append(recall)
            precisions.append(precision)

        search_ms_list.append(search_ms)
        total_ms_list.append(embed_ms + search_ms)
        per_question[q["question_id"]] = {
            "question": q["question"],
            "expected_doc_ids": expected_ids,
            "retrieved_doc_ids": retrieved_ids,
            "context_recall": round(recall, 4) if recall is not None else None,
            "context_precision": round(precision, 4) if precision is not None else None,
            "search_ms": round(search_ms, 2),
        }

    search_lat = percentile_summary(search_ms_list)
    return {
        "label": label,
        "collection": collection,
        "mode": mode,
        "hnsw_ef": hnsw_ef,
        "source_types": source_types,
        "context_recall": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        "context_precision": round(float(np.mean(precisions)), 4) if precisions else 0.0,
        "search_ms": search_lat,
        "filter_violations": filter_violations,
        "per_question": per_question,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Qdrant hybrid retrieval and tuning knobs.")
    parser.add_argument("--dev-path", type=Path, default=DEFAULT_DEV_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--base-collection", type=str, default="enterprise_search_slice3")
    parser.add_argument("--source-collection", type=str, default="enterprise_search_slice2")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--keep-collections",
        action="store_true",
        help="Keep temporary dim256 and int8 collections after benchmarking.",
    )
    args = parser.parse_args()

    settings = get_settings()
    genai_client = get_genai_client(settings)
    raw_embedder = GeminiEmbedder(
        client=genai_client,
        model=settings.embedding_model,
        dim=settings.embedding_dim,
    )
    qdrant = get_qdrant_client(settings)
    sparse_encoder = BM25SparseEncoder()
    questions = load_questions(args.dev_path)

    print(f"Caching {len(questions)} query embeddings (dim={settings.embedding_dim})...")
    cached_vecs: dict[str, list[float]] = {}
    for q in tqdm(questions, desc="Embedding queries", unit="q"):
        text = q["question"]
        if text not in cached_vecs:
            cached_vecs[text] = raw_embedder.embed_query(text)

    embedder_768 = CachedEmbedder(cached_vecs)
    embedder_256 = CachedEmbedder(cached_vecs, target_dim=256)

    temp_dim256 = f"{args.base_collection}_dim256"
    temp_int8 = f"{args.base_collection}_int8"

    try:
        print(f"\nBuilding temporary Matryoshka 256d collection '{temp_dim256}'...")
        migrate_to_hybrid_collection(
            source_collection=args.source_collection,
            target_collection=temp_dim256,
            recreate=True,
            embedding_dim=256,
        )
        print(f"\nBuilding temporary scalar-quantized int8 collection '{temp_int8}'...")
        migrate_to_hybrid_collection(
            source_collection=args.source_collection,
            target_collection=temp_int8,
            recreate=True,
            quantization="int8",
        )

        # Warm up Qdrant HNSW + sparse caches briefly
        for mode in ("dense", "sparse", "hybrid"):
            retrieve(
                query=questions[0]["question"],
                top_k=args.top_k,
                embedder=embedder_768,
                qdrant_client=qdrant,
                settings=settings.model_copy(update={"qdrant_collection": args.base_collection}),
                retrieval_mode=mode,
                sparse_encoder=sparse_encoder,
                named_vectors=True,
            )

        # 1. Retrieval mode ablation
        mode_results = [
            evaluate_variant("Dense-only (768d)", args.base_collection, "dense", questions, embedder_768, qdrant, settings, sparse_encoder, top_k=args.top_k),
            evaluate_variant("Sparse-only (BM25 IDF)", args.base_collection, "sparse", questions, embedder_768, qdrant, settings, sparse_encoder, top_k=args.top_k),
            evaluate_variant("Hybrid (RRF)", args.base_collection, "hybrid", questions, embedder_768, qdrant, settings, sparse_encoder, top_k=args.top_k),
        ]

        # 2. HNSW query-time ef sweep
        ef_results = []
        for ef in (32, 128, 256):
            ef_results.append(
                evaluate_variant(f"Dense (ef={ef})", args.base_collection, "dense", questions, embedder_768, qdrant, settings, sparse_encoder, top_k=args.top_k, hnsw_ef=ef)
            )
            ef_results.append(
                evaluate_variant(f"Hybrid (ef={ef})", args.base_collection, "hybrid", questions, embedder_768, qdrant, settings, sparse_encoder, top_k=args.top_k, hnsw_ef=ef)
            )

        # 3. Matryoshka dim=256 vs 768 + int8 quantization
        tuning_results = [
            mode_results[0],
            mode_results[2],
            evaluate_variant("Matryoshka 256d (Dense)", temp_dim256, "dense", questions, embedder_256, qdrant, settings, sparse_encoder, top_k=args.top_k),
            evaluate_variant("Matryoshka 256d (Hybrid)", temp_dim256, "hybrid", questions, embedder_256, qdrant, settings, sparse_encoder, top_k=args.top_k),
            evaluate_variant("Scalar int8 (Dense)", temp_int8, "dense", questions, embedder_768, qdrant, settings, sparse_encoder, top_k=args.top_k),
            evaluate_variant("Scalar int8 (Hybrid)", temp_int8, "hybrid", questions, embedder_768, qdrant, settings, sparse_encoder, top_k=args.top_k),
        ]

        # 4. Payload index filter verification
        filter_results = [
            evaluate_variant("Hybrid filter=['jira']", args.base_collection, "hybrid", questions, embedder_768, qdrant, settings, sparse_encoder, top_k=args.top_k, source_types=["jira"]),
            evaluate_variant("Hybrid filter=['slack','gmail']", args.base_collection, "hybrid", questions, embedder_768, qdrant, settings, sparse_encoder, top_k=args.top_k, source_types=["slack", "gmail"]),
        ]

        # Identify concrete examples where Hybrid beat Dense-only
        dense_pq = mode_results[0]["per_question"]
        hybrid_pq = mode_results[2]["per_question"]
        hybrid_wins = []
        for qid, h_item in hybrid_pq.items():
            d_item = dense_pq[qid]
            if (
                h_item["context_recall"] is not None
                and d_item["context_recall"] is not None
                and h_item["context_recall"] > d_item["context_recall"]
            ):
                hybrid_wins.append(
                    {
                        "question_id": qid,
                        "question": h_item["question"],
                        "dense_recall": d_item["context_recall"],
                        "hybrid_recall": h_item["context_recall"],
                    }
                )

        # Theoretical dense vector RAM per 15,741 points
        num_points = int(qdrant.get_collection(args.base_collection).points_count or 15741)
        ram_mb_768_fp32 = round(num_points * 768 * 4 / (1024 * 1024), 2)
        ram_mb_256_fp32 = round(num_points * 256 * 4 / (1024 * 1024), 2)
        ram_mb_768_int8 = round(num_points * 768 * 1 / (1024 * 1024), 2)

        # Print clean Markdown tables
        print("\n=== RETRIEVAL MODE ABLATION (Top-5, 50 Dev Questions) ===")
        print("| Mode | Context Recall@5 | Context Precision@5 | Qdrant Search P50 | Qdrant Search P95 |")
        print("|---|---:|---:|---:|---:|")
        for r in mode_results:
            print(
                f"| {r['label']} | {r['context_recall']:.2%} | {r['context_precision']:.2%} | "
                f"{r['search_ms']['p50']:.2f} ms | {r['search_ms']['p95']:.2f} ms |"
            )

        print("\n=== QDRANT HNSW QUERY-TIME `ef` SWEEP ===")
        print("| Variant | Context Recall@5 | Context Precision@5 | Qdrant Search P50 | Qdrant Search P95 |")
        print("|---|---:|---:|---:|---:|")
        for r in ef_results:
            print(
                f"| {r['label']} | {r['context_recall']:.2%} | {r['context_precision']:.2%} | "
                f"{r['search_ms']['p50']:.2f} ms | {r['search_ms']['p95']:.2f} ms |"
            )

        print("\n=== QDRANT MEMORY & COMPRESSION TUNING (Matryoshka 256d & int8) ===")
        print(
            f"Dense Vector Footprint ({num_points:,} chunks): "
            f"768d fp32={ram_mb_768_fp32} MB | 256d fp32={ram_mb_256_fp32} MB (3.0x smaller) | "
            f"768d int8={ram_mb_768_int8} MB (4.0x smaller)"
        )
        print("| Variant | Context Recall@5 | Context Precision@5 | Qdrant Search P50 | Qdrant Search P95 |")
        print("|---|---:|---:|---:|---:|")
        for r in tuning_results:
            print(
                f"| {r['label']} | {r['context_recall']:.2%} | {r['context_precision']:.2%} | "
                f"{r['search_ms']['p50']:.2f} ms | {r['search_ms']['p95']:.2f} ms |"
            )

        print("\n=== PAYLOAD INDEX FILTER VERIFICATION ===")
        print("| Filter | Violations | Qdrant Search P50 | Qdrant Search P95 |")
        print("|---|---:|---:|---:|")
        for r in filter_results:
            print(
                f"| {r['label']} | {r['filter_violations']} | "
                f"{r['search_ms']['p50']:.2f} ms | {r['search_ms']['p95']:.2f} ms |"
            )

        if hybrid_wins:
            print(f"\n=== QUERIES WHERE HYBRID BEAT DENSE-ONLY ({len(hybrid_wins)}) ===")
            for w in hybrid_wins:
                print(
                    f"- {w['question_id']}: dense={w['dense_recall']:.0%} -> hybrid={w['hybrid_recall']:.0%} | "
                    f"{w['question']}"
                )

        def _strip_pq(r: dict) -> dict:
            return {k: v for k, v in r.items() if k != "per_question"}

        report = {
            "num_questions": len(questions),
            "num_points": num_points,
            "dense_ram_mb": {
                "768d_fp32": ram_mb_768_fp32,
                "256d_fp32": ram_mb_256_fp32,
                "768d_int8": ram_mb_768_int8,
            },
            "retrieval_modes": [_strip_pq(r) for r in mode_results],
            "hnsw_ef_sweep": [_strip_pq(r) for r in ef_results],
            "tuning_comparison": [_strip_pq(r) for r in tuning_results],
            "payload_filters": [_strip_pq(r) for r in filter_results],
            "hybrid_wins_over_dense": hybrid_wins,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved Qdrant tuning report -> {args.output}")
    finally:
        if not args.keep_collections:
            for col in (temp_dim256, temp_int8):
                if qdrant.collection_exists(col):
                    qdrant.delete_collection(col)
                    print(f"Cleaned up temporary collection '{col}'.")


if __name__ == "__main__":
    main()
