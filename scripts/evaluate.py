"""Evaluation harness for Enterprise Search: Retrieval, Factuality (LLM-as-a-Judge), and Latency."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from google.genai import types
from pydantic import BaseModel, Field
from tqdm import tqdm

from enterprise_search.clients import retry_on_transient_error
from enterprise_search.config import Settings, get_settings
from enterprise_search.pipeline import RAGPipeline
from enterprise_search.retrieval import retrieve
from enterprise_search.schemas import RetrievalMode
from enterprise_search.tracing import get_tracer, init_tracing

DEFAULT_DEV_PATH = Path("data/processed/dev_questions.jsonl")
DEFAULT_CORPUS_PATH = Path("data/processed/corpus_subset.parquet")
DEFAULT_OUTPUT_PATH = Path("eval_results/slice5_citations.json")


class JudgeVerdict(BaseModel):
    """Structured LLM-as-a-Judge evaluation verdict."""

    supported_facts_count: int = Field(..., ge=0)
    total_facts_count: int = Field(..., ge=0)
    is_faithful: bool = Field(
        ...,
        description="True if answer makes no unsupported/contradictory claims (or abstains properly for info_not_found).",
    )
    is_correct: bool = Field(
        ...,
        description="True if the generated answer accurately answers the question compared to gold_answer.",
    )
    reasoning: str


JUDGE_SYSTEM_PROMPT = """You are a strict RAG evaluation judge. Compare a system's Generated Answer against the Question, Gold Answer, Expected Facts, and Retrieved Context.

Rules:
1. If question_type is "info_not_found":
   - If the system correctly abstains (states that the provided documents do not contain the answer / does not guess), set is_faithful=true, is_correct=true, supported_facts_count=0, total_facts_count=0.
   - If the system invents or guesses an answer, set is_faithful=false, is_correct=false.
2. For all other question_types:
   - total_facts_count must equal the number of items in answer_facts (or 1 if answer_facts is empty and gold_answer exists).
   - supported_facts_count is how many of those expected facts are clearly supported by the Generated Answer (0 <= supported_facts_count <= total_facts_count).
   - is_faithful is true ONLY if the Generated Answer contains no fabricated facts or contradictions against the Retrieved Context / Gold Answer. (Abstaining honestly when context lacks the answer is faithful, though is_correct=false.)
   - is_correct is true if the Generated Answer captures the core correct answer matching gold_answer without material errors.
Keep reasoning concise (1-2 sentences)."""


def load_questions(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_doc_source_map(corpus_path: Path | None) -> dict[str, str]:
    """Load doc_id -> source_type mapping from the corpus parquet if available."""
    if corpus_path is None or not corpus_path.exists():
        return {}
    table = pq.read_table(corpus_path, columns=["doc_id", "source_type"])
    return {
        str(row["doc_id"]): str(row.get("source_type") or "unknown")
        for row in table.to_pylist()
    }


def compute_retrieval_metrics(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
) -> tuple[float | None, float | None]:
    """Compute Context Recall@K and Context Precision@K for a single question."""
    if not expected_doc_ids:
        return None, None
    expected_set = set(expected_doc_ids)
    unique_retrieved = set(retrieved_doc_ids)
    recall = len(unique_retrieved & expected_set) / len(expected_set)
    if not retrieved_doc_ids:
        precision = 0.0
    else:
        relevant_chunks = sum(1 for doc_id in retrieved_doc_ids if doc_id in expected_set)
        precision = relevant_chunks / len(retrieved_doc_ids)
    return recall, precision


def judge_answer(
    pipeline: RAGPipeline,
    settings: Settings,
    question_record: dict,
    generated_answer: str,
    retrieved_snippets: list[str],
) -> JudgeVerdict:
    """Use Gemini as a structured LLM-as-a-Judge for factuality and correctness."""
    tracer = get_tracer()
    with tracer.start_as_current_span("eval.judge") as span:
        span.set_attribute("eval.question_id", question_record["question_id"])
        answer_facts = question_record.get("answer_facts") or []
        prompt = json.dumps(
            {
                "question_type": question_record.get("question_type"),
                "question": question_record["question"],
                "gold_answer": question_record.get("gold_answer", ""),
                "answer_facts": answer_facts,
                "generated_answer": generated_answer,
                "retrieved_context_excerpts": retrieved_snippets,
            },
            ensure_ascii=False,
            indent=2,
        )

        response = retry_on_transient_error(
            lambda: pipeline.genai_client.models.generate_content(
                model=settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=JUDGE_SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=JudgeVerdict,
                ),
            )
        )
        verdict = JudgeVerdict.model_validate_json(response.text)
        expected_total = len(answer_facts)
        if expected_total > 0:
            verdict.total_facts_count = expected_total
            verdict.supported_facts_count = min(verdict.supported_facts_count, expected_total)
        elif question_record.get("question_type") == "info_not_found":
            verdict.total_facts_count = 0
            verdict.supported_facts_count = 0
        return verdict


def percentile_summary(values: list[float]) -> dict[str, float]:
    """Compute P50, P95, P99, and mean for a list of latency values."""
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    arr = np.array(values, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
    }


def _compute_by_source(results: list[dict], doc_source_map: dict[str, str], retrieval_only: bool = False) -> dict[str, dict]:
    """Aggregate retrieval and factuality metrics grouped by expected gold document source_type."""
    if not doc_source_map:
        return {}
    by_src: dict[str, list[dict]] = defaultdict(list)
    for rec in results:
        expected_ids = rec.get("expected_doc_ids") or []
        if not expected_ids:
            continue
        sources = {doc_source_map.get(doc_id, "unknown") for doc_id in expected_ids}
        for src in sources:
            by_src[src].append(rec)

    breakdown: dict[str, dict] = {}
    for src, items in sorted(by_src.items()):
        recalls = [x["context_recall"] for x in items if x["context_recall"] is not None]
        precs = [x["context_precision"] for x in items if x["context_precision"] is not None]
        entry: dict = {
            "count": len(items),
            "context_recall": round(float(np.mean(recalls)), 4) if recalls else None,
            "context_precision": round(float(np.mean(precs)), 4) if precs else None,
            "factuality_rate": None,
            "correctness_rate": None,
        }
        if not retrieval_only:
            entry["factuality_rate"] = round(float(np.mean([x["judge"]["is_faithful"] for x in items])), 4)
            entry["correctness_rate"] = round(float(np.mean([x["judge"]["is_correct"] for x in items])), 4)
        breakdown[src] = entry
    return breakdown


def run_evaluation(
    dev_path: Path,
    output_path: Path,
    collection: str | None = None,
    slice_name: str | None = None,
    corpus_path: Path | None = DEFAULT_CORPUS_PATH,
    limit: int | None = None,
    top_k: int | None = None,
    retrieval_mode: RetrievalMode | None = None,
    hnsw_ef: int | None = None,
    retrieval_only: bool = False,
    use_rerank: bool | None = None,
    rerank_candidates: int | None = None,
) -> dict:
    """Run evaluation over dev questions against a Qdrant collection and save JSON report."""
    base_settings = get_settings()
    updates: dict = {}
    if collection:
        updates["qdrant_collection"] = collection
    if retrieval_mode:
        updates["retrieval_mode"] = retrieval_mode
    if hnsw_ef is not None:
        updates["hnsw_ef"] = hnsw_ef
    if use_rerank is not None:
        updates["rerank_enabled"] = use_rerank
    if rerank_candidates is not None:
        updates["rerank_candidates"] = rerank_candidates
    settings = base_settings.model_copy(update=updates) if updates else base_settings

    resolved_mode: RetrievalMode = retrieval_mode or settings.retrieval_mode
    should_rerank = settings.rerank_enabled if use_rerank is None else use_rerank
    resolved_candidates = rerank_candidates or settings.rerank_candidates
    resolved_slice = slice_name or output_path.stem
    init_tracing(settings, project_name=f"enterprise-search-{resolved_slice}")
    pipeline = RAGPipeline(settings)

    questions = load_questions(dev_path)
    if limit is not None:
        questions = questions[:limit]
    doc_source_map = load_doc_source_map(corpus_path)

    k = top_k or settings.top_k
    candidate_k = max(resolved_candidates, k) if should_rerank else k
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path.with_suffix(".checkpoint.jsonl")

    completed_by_id: dict[str, dict] = {}
    if not retrieval_only and checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed_by_id[rec["question_id"]] = rec
        if completed_by_id:
            print(f"Resuming from {len(completed_by_id)} cached evaluations in {checkpoint_path}...")

    results: list[dict] = []

    recalls: list[float] = []
    precisions: list[float] = []
    faithful_flags: list[float] = []
    correct_flags: list[float] = []
    fact_coverages: list[float] = []

    total_latencies: list[float] = []
    retrieval_latencies: list[float] = []
    search_latencies: list[float] = []
    rerank_latencies: list[float] = []
    generate_latencies: list[float] = []
    verify_latencies: list[float] = []

    citation_valid_flags: list[float] = []
    citation_retry_flags: list[float] = []
    abstained_flags: list[float] = []
    abstention_acc_flags: list[float] = []
    inf_abstained_flags: list[float] = []
    non_inf_abstained_flags: list[float] = []

    by_type: dict[str, list[dict]] = defaultdict(list)

    for q in tqdm(questions, desc=f"Evaluating ({resolved_slice})", unit="q"):
        qid = q["question_id"]
        if not retrieval_only and qid in completed_by_id:
            record = completed_by_id[qid]
        elif retrieval_only:
            chunks, embed_ms, search_ms = retrieve(
                query=q["question"],
                top_k=candidate_k,
                embedder=pipeline.embedder,
                qdrant_client=pipeline.qdrant_client,
                settings=settings,
                retrieval_mode=resolved_mode,
                hnsw_ef=hnsw_ef,
                sparse_encoder=pipeline.sparse_encoder,
                named_vectors=pipeline._named_vectors,
            )
            rerank_ms = 0.0
            if should_rerank and chunks:
                chunks, rerank_ms = pipeline._get_reranker().rerank(
                    query=q["question"],
                    chunks=chunks,
                    top_k=k,
                )
            retrieved_doc_ids = [c.doc_id for c in chunks]
            expected_doc_ids = q.get("expected_doc_ids") or []
            recall, precision = compute_retrieval_metrics(retrieved_doc_ids, expected_doc_ids)
            retrieval_ms = embed_ms + search_ms
            total_ms = retrieval_ms + rerank_ms
            record = {
                "question_id": qid,
                "question_type": q["question_type"],
                "question": q["question"],
                "expected_doc_ids": expected_doc_ids,
                "expected_sources": sorted({doc_source_map[d] for d in expected_doc_ids if d in doc_source_map}),
                "retrieved_doc_ids": retrieved_doc_ids,
                "context_recall": round(recall, 4) if recall is not None else None,
                "context_precision": round(precision, 4) if precision is not None else None,
                "judge": None,
                "fact_coverage": None,
                "latency": {
                    "embed_ms": round(embed_ms, 2),
                    "search_ms": round(search_ms, 2),
                    "retrieval_ms": round(retrieval_ms, 2),
                    "rerank_ms": round(rerank_ms, 2),
                    "generate_ms": 0.0,
                    "total_ms": round(total_ms, 2),
                },
            }
        else:
            rag_resp = pipeline.query(
                question=q["question"],
                top_k=k,
                retrieval_mode=resolved_mode,
                hnsw_ef=hnsw_ef,
                use_rerank=should_rerank,
                rerank_candidates=resolved_candidates,
            )
            retrieved_doc_ids = [c.doc_id for c in rag_resp.retrieved_chunks]
            expected_doc_ids = q.get("expected_doc_ids") or []

            recall, precision = compute_retrieval_metrics(retrieved_doc_ids, expected_doc_ids)

            snippets = [
                f"[{i}] ({c.doc_id} | {c.source_type} | {c.title}): {c.text}"
                for i, c in enumerate(rag_resp.retrieved_chunks, start=1)
            ]
            verdict = judge_answer(pipeline, settings, q, rag_resp.answer, snippets)

            fact_cov: float | None = None
            if verdict.total_facts_count > 0:
                fact_cov = verdict.supported_facts_count / verdict.total_facts_count

            record = {
                "question_id": qid,
                "question_type": q["question_type"],
                "question": q["question"],
                "expected_doc_ids": expected_doc_ids,
                "expected_sources": sorted({doc_source_map[d] for d in expected_doc_ids if d in doc_source_map}),
                "retrieved_doc_ids": retrieved_doc_ids,
                "context_recall": round(recall, 4) if recall is not None else None,
                "context_precision": round(precision, 4) if precision is not None else None,
                "generated_answer": rag_resp.answer,
                "gold_answer": q.get("gold_answer", ""),
                "citations": [c.model_dump() for c in rag_resp.citations],
                "abstained": rag_resp.abstained,
                "abstention_reason": rag_resp.abstention_reason,
                "verification": rag_resp.verification.model_dump() if rag_resp.verification else None,
                "judge": verdict.model_dump(),
                "fact_coverage": round(fact_cov, 4) if fact_cov is not None else None,
                "latency": rag_resp.latency.model_dump(),
            }
            with checkpoint_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(record, ensure_ascii=False) + "\n")

        if record["context_recall"] is not None and record["context_precision"] is not None:
            recalls.append(record["context_recall"])
            precisions.append(record["context_precision"])
        if record.get("judge") is not None:
            faithful_flags.append(1.0 if record["judge"]["is_faithful"] else 0.0)
            correct_flags.append(1.0 if record["judge"]["is_correct"] else 0.0)
        if record.get("fact_coverage") is not None:
            fact_coverages.append(record["fact_coverage"])
        if record.get("verification") is not None:
            citation_valid_flags.append(1.0 if record["verification"]["is_valid"] else 0.0)
            citation_retry_flags.append(1.0 if record["verification"]["retried"] else 0.0)
        if "abstained" in record:
            is_abs = bool(record["abstained"])
            is_inf = record["question_type"] == "info_not_found"
            abstained_flags.append(1.0 if is_abs else 0.0)
            abstention_acc_flags.append(1.0 if is_abs == is_inf else 0.0)
            if is_inf:
                inf_abstained_flags.append(1.0 if is_abs else 0.0)
            else:
                non_inf_abstained_flags.append(1.0 if is_abs else 0.0)

        total_latencies.append(record["latency"]["total_ms"])
        retrieval_latencies.append(record["latency"]["retrieval_ms"])
        if "search_ms" in record["latency"]:
            search_latencies.append(record["latency"]["search_ms"])
        rerank_latencies.append(record["latency"].get("rerank_ms", 0.0))
        generate_latencies.append(record["latency"]["generate_ms"])
        verify_latencies.append(record["latency"].get("verify_ms", 0.0))

        results.append(record)
        by_type[record["question_type"]].append(record)

    type_breakdown: dict[str, dict] = {}
    for qtype, items in sorted(by_type.items()):
        t_recalls = [x["context_recall"] for x in items if x["context_recall"] is not None]
        t_precs = [x["context_precision"] for x in items if x["context_precision"] is not None]
        t_covs = [x["fact_coverage"] for x in items if x.get("fact_coverage") is not None]
        type_entry: dict = {
            "count": len(items),
            "context_recall": round(float(np.mean(t_recalls)), 4) if t_recalls else None,
            "context_precision": round(float(np.mean(t_precs)), 4) if t_precs else None,
            "factuality_rate": None,
            "correctness_rate": None,
            "fact_coverage": round(float(np.mean(t_covs)), 4) if t_covs else None,
        }
        if not retrieval_only:
            type_entry["factuality_rate"] = round(float(np.mean([x["judge"]["is_faithful"] for x in items])), 4)
            type_entry["correctness_rate"] = round(float(np.mean([x["judge"]["is_correct"] for x in items])), 4)
        type_breakdown[qtype] = type_entry

    source_breakdown = _compute_by_source(results, doc_source_map, retrieval_only=retrieval_only)

    summary = {
        "slice": resolved_slice,
        "retrieval_only": retrieval_only,
        "num_questions": len(results),
        "num_with_expected_docs": len(recalls),
        "config": {
            "gemini_model": settings.gemini_model,
            "embedding_model": settings.embedding_model,
            "embedding_dim": settings.embedding_dim,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "top_k": k,
            "collection": settings.qdrant_collection,
            "retrieval_mode": resolved_mode,
            "hnsw_ef": hnsw_ef if hnsw_ef is not None else settings.hnsw_ef,
            "rerank_enabled": should_rerank,
            "rerank_candidates": candidate_k if should_rerank else None,
            "bedrock_rerank_model": settings.bedrock_rerank_model if should_rerank else None,
            "citation_max_retries": settings.citation_max_retries,
        },
        "metrics": {
            f"context_recall@{k}": round(float(np.mean(recalls)), 4) if recalls else 0.0,
            f"context_precision@{k}": round(float(np.mean(precisions)), 4) if precisions else 0.0,
            "factuality_rate": round(float(np.mean(faithful_flags)), 4) if faithful_flags else None,
            "correctness_rate": round(float(np.mean(correct_flags)), 4) if correct_flags else None,
            "fact_coverage": round(float(np.mean(fact_coverages)), 4) if fact_coverages else None,
            "citation_validity_rate": round(float(np.mean(citation_valid_flags)), 4) if citation_valid_flags else None,
            "citation_retry_rate": round(float(np.mean(citation_retry_flags)), 4) if citation_retry_flags else None,
            "abstention_rate": round(float(np.mean(abstained_flags)), 4) if abstained_flags else None,
            "abstention_accuracy": round(float(np.mean(abstention_acc_flags)), 4) if abstention_acc_flags else None,
            "info_not_found_abstention_recall": round(float(np.mean(inf_abstained_flags)), 4) if inf_abstained_flags else None,
            "false_abstention_rate": round(float(np.mean(non_inf_abstained_flags)), 4) if non_inf_abstained_flags else None,
        },
        "latency_ms": {
            "total": percentile_summary(total_latencies),
            "retrieval": percentile_summary(retrieval_latencies),
            "search": percentile_summary(search_latencies),
            "rerank": percentile_summary(rerank_latencies),
            "generate": percentile_summary(generate_latencies),
            "verify": percentile_summary(verify_latencies),
        },
        "by_question_type": type_breakdown,
        "by_source_type": source_breakdown,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"summary": summary, "results": results}
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _fmt_pct(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}%}"


def print_scorecard(summary: dict) -> None:
    """Print a clean Markdown scorecard table."""
    m = summary["metrics"]
    lat = summary["latency_ms"]
    k = summary["config"]["top_k"]
    title = summary["slice"].upper().replace("_", " ")

    rerank_cfg = (
        f", rerank={summary['config'].get('bedrock_rerank_model')}@{summary['config'].get('rerank_candidates')}"
        if summary["config"].get("rerank_enabled")
        else ", rerank=off"
    )
    print(f"\n=== {title} SCORECARD ({summary['config']['collection']}) ===")
    print(
        f"Questions evaluated: {summary['num_questions']} "
        f"(with gold docs: {summary['num_with_expected_docs']}, "
        f"mode={summary['config'].get('retrieval_mode', 'dense')}, "
        f"hnsw_ef={summary['config'].get('hnsw_ef')}{rerank_cfg})"
    )
    print()
    print("| Metric | Value |")
    print("|---|---|")
    print(f"| Context Recall@{k} | {m[f'context_recall@{k}']:.2%} |")
    print(f"| Context Precision@{k} | {m[f'context_precision@{k}']:.2%} |")
    if not summary.get("retrieval_only"):
        print(f"| Factuality (Faithful) | {_fmt_pct(m['factuality_rate'])} |")
        print(f"| Answer Correctness | {_fmt_pct(m['correctness_rate'])} |")
        print(f"| Fact Coverage | {_fmt_pct(m['fact_coverage'])} |")
        print(f"| Citation Validity Rate | {_fmt_pct(m.get('citation_validity_rate'))} |")
        print(f"| Citation Retry Rate | {_fmt_pct(m.get('citation_retry_rate'))} |")
        print(f"| Abstention Accuracy | {_fmt_pct(m.get('abstention_accuracy'))} |")
        print(f"| Info-Not-Found Abstention Recall | {_fmt_pct(m.get('info_not_found_abstention_recall'))} |")
        print(f"| False Abstention Rate | {_fmt_pct(m.get('false_abstention_rate'))} |")
        print(f"| Total Latency P50 / P95 / P99 | {lat['total']['p50']} ms / {lat['total']['p95']} ms / {lat['total']['p99']} ms |")
    print(f"| Retrieval Latency P50 / P95 | {lat['retrieval']['p50']} ms / {lat['retrieval']['p95']} ms |")
    if "search" in lat and lat["search"]["p50"] > 0:
        print(f"| Qdrant Search P50 / P95 | {lat['search']['p50']} ms / {lat['search']['p95']} ms |")
    if summary["config"].get("rerank_enabled") and "rerank" in lat:
        print(
            f"| Rerank Latency P50 / P95 / P99 | "
            f"{lat['rerank']['p50']} ms / {lat['rerank']['p95']} ms / {lat['rerank']['p99']} ms |"
        )
    if not summary.get("retrieval_only"):
        print(f"| Generation Latency P50 / P95 | {lat['generate']['p50']} ms / {lat['generate']['p95']} ms |")
        if "verify" in lat:
            print(f"| Verification Latency P50 / P95 | {lat['verify']['p50']} ms / {lat['verify']['p95']} ms |")
    print()
    print("| Question Type | Count | Recall | Precision | Factuality | Correctness |")
    print("|---|---:|---:|---:|---:|---:|")
    for qtype, row in summary["by_question_type"].items():
        print(
            f"| {qtype} | {row['count']} | {_fmt_pct(row['context_recall'], 0)} | "
            f"{_fmt_pct(row['context_precision'], 0)} | "
            f"{_fmt_pct(row['factuality_rate'], 0)} | {_fmt_pct(row['correctness_rate'], 0)} |"
        )

    if summary.get("by_source_type"):
        print()
        print("| Expected Source | Count | Recall | Precision | Factuality | Correctness |")
        print("|---|---:|---:|---:|---:|---:|")
        for src, row in summary["by_source_type"].items():
            print(
                f"| {src} | {row['count']} | {_fmt_pct(row['context_recall'], 0)} | "
                f"{_fmt_pct(row['context_precision'], 0)} | "
                f"{_fmt_pct(row['factuality_rate'], 0)} | {_fmt_pct(row['correctness_rate'], 0)} |"
            )


def print_comparison(baseline_path: Path, current_summary: dict) -> None:
    """Print a side-by-side comparison table with deltas."""
    baseline_report = json.loads(baseline_path.read_text(encoding="utf-8"))
    base = baseline_report["summary"]
    base_m = base["metrics"]
    curr_m = current_summary["metrics"]
    k = current_summary["config"]["top_k"]
    base_k = base["config"]["top_k"]

    print(f"\n=== COMPARISON: {base['slice']} vs. {current_summary['slice']} ===")
    print("| Metric | Baseline | Current | Delta |")
    print("|---|---:|---:|---:|")
    metric_rows = [
        (f"Context Recall@{k}", base_m.get(f"context_recall@{base_k}"), curr_m.get(f"context_recall@{k}")),
        (f"Context Precision@{k}", base_m.get(f"context_precision@{base_k}"), curr_m.get(f"context_precision@{k}")),
        ("Factuality (Faithful)", base_m.get("factuality_rate"), curr_m.get("factuality_rate")),
        ("Answer Correctness", base_m.get("correctness_rate"), curr_m.get("correctness_rate")),
        ("Fact Coverage", base_m.get("fact_coverage"), curr_m.get("fact_coverage")),
        ("Citation Validity Rate", base_m.get("citation_validity_rate"), curr_m.get("citation_validity_rate")),
        ("Citation Retry Rate", base_m.get("citation_retry_rate"), curr_m.get("citation_retry_rate")),
        ("Abstention Accuracy", base_m.get("abstention_accuracy"), curr_m.get("abstention_accuracy")),
        ("False Abstention Rate", base_m.get("false_abstention_rate"), curr_m.get("false_abstention_rate")),
    ]
    for label, b_val, c_val in metric_rows:
        if b_val is None or c_val is None:
            print(f"| {label} | {_fmt_pct(b_val)} | {_fmt_pct(c_val)} | N/A |")
            continue
        delta = (c_val - b_val) * 100.0
        sign = "+" if delta >= 0 else ""
        print(f"| {label} | {b_val:.2%} | {c_val:.2%} | {sign}{delta:.2f} pp |")

    base_lat = base["latency_ms"]["total"]
    curr_lat = current_summary["latency_ms"]["total"]
    for pct in ("p50", "p95", "p99"):
        b_ms = base_lat[pct]
        c_ms = curr_lat[pct]
        d_ms = c_ms - b_ms
        sign = "+" if d_ms >= 0 else ""
        print(f"| Total Latency {pct.upper()} | {b_ms:.1f} ms | {c_ms:.1f} ms | {sign}{d_ms:.1f} ms |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Enterprise Search RAG pipeline on dev questions.")
    parser.add_argument("--dev-path", type=Path, default=DEFAULT_DEV_PATH)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--collection", type=str, default=None, help="Qdrant collection name override.")
    parser.add_argument("--slice-name", type=str, default=None, help="Label for this evaluation run.")
    parser.add_argument("--compare", type=Path, default=None, help="Optional baseline JSON report to compare against.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions.")
    parser.add_argument("--top-k", type=int, default=None, help="Override top_k retrieval count.")
    parser.add_argument(
        "--retrieval-mode",
        choices=["dense", "sparse", "hybrid"],
        default=None,
        help="Override retrieval mode (dense, sparse, or hybrid).",
    )
    parser.add_argument("--hnsw-ef", type=int, default=None, help="Override HNSW query-time ef parameter.")
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable Stage-2 Bedrock reranking (defaults to config).",
    )
    parser.add_argument(
        "--rerank-candidates",
        type=int,
        default=None,
        help="Number of Stage-1 candidates passed to the reranker.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip LLM generation and LLM-as-a-Judge for fast retrieval ablations.",
    )
    args = parser.parse_args()

    report = run_evaluation(
        dev_path=args.dev_path,
        output_path=args.output,
        collection=args.collection,
        slice_name=args.slice_name,
        corpus_path=args.corpus,
        limit=args.limit,
        top_k=args.top_k,
        retrieval_mode=args.retrieval_mode,
        hnsw_ef=args.hnsw_ef,
        retrieval_only=args.retrieval_only,
        use_rerank=args.rerank,
        rerank_candidates=args.rerank_candidates,
    )
    print_scorecard(report["summary"])
    if args.compare is not None:
        if args.compare.exists():
            print_comparison(args.compare, report["summary"])
        else:
            print(f"\nWarning: comparison file not found at {args.compare}")
    print(f"\nSaved full evaluation report -> {args.output}")


if __name__ == "__main__":
    main()
