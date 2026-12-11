# Enterprise Search System — Visual & Functional Showcase

A production-oriented hybrid RAG question-answering system built over **EnterpriseRAG-Bench** (9 enterprise sources: Slack, Gmail, Jira, Confluence, Google Drive, GitHub, Linear, HubSpot, and Fireflies) with **source-aware chunking**, **Qdrant dense + BM25 IDF hybrid retrieval**, **Amazon Bedrock Cohere Rerank v3.5**, **deterministic citation verification**, and **Arize Phoenix OpenTelemetry observability**.

---

## Headline Results (Unseen Held-Out Test Split, `n=50`)

Measured on a held-out 50-question test split (`data/processed/test_questions.jsonl`) with zero tuning on this split (`eval_results/slice6_heldout_test.json`):

| Metric | Value | Notes |
|---|---:|---|
| **Context Recall@5** | **91.84%** | +19.59 pp over dense baseline (`72.25%`) |
| **Context Precision@5** | **61.28%** | +20.43 pp over dense baseline (`40.85%`) |
| **Factuality Rate** | **100.00%** | 0.00 pp drop from dev (`100.00%`) |
| **Answer Correctness** | **80.00%** | 0.00 pp drop from dev (`80.00%`) |
| **Citation Validity** | **100.00%** | `0.00%` retry rate; `0.05 ms` mean verify time |
| **Abstention Recall (`info_not_found`)** | **100.00%** | `94.00%` overall abstention accuracy |
| **Qdrant Hybrid Search Latency (P50 / P95)** | **19.4 ms / 33.8 ms** | Over `15,741` indexed chunks (`768d` + BM25 IDF) |
| **Bedrock Rerank Latency (P50 / P95)** | **323.9 ms / 493.7 ms** | `cohere.rerank-v3-5:0` (`N=30` → `top 5`) |

---

## 1. System Architecture

![Enterprise Search System Architecture](assets/08_architecture_overview.png)

- **Offline Indexing (`scripts/ingest.py`):** Source-aware chunking preserves Slack conversation turns, email headers, Markdown/Confluence headings, and structured tickets while prepending compact `[SOURCE | Title | Section]` headers (`+7.54 pp` Recall@5 over fixed 500-token windows). Chunks are indexed idempotently (UUID5 IDs) into Qdrant with both `gemini-embedding-001` (`768d`) dense vectors and BM25 IDF sparse vectors.
- **Online Two-Stage Pipeline (`POST /query`):** Stage 1 retrieves top `30` candidates via Qdrant Hybrid RRF fusion (`33.8 ms` P95), Stage 2 reranks via AWS Bedrock `cohere.rerank-v3-5:0` to top `5` (`493.7 ms` P95), and Gemini generates structured JSON (`StructuredGeneration`) with inline `[N]` citations verified deterministically in Python (`0.11 ms` P95, max 1 retry with explicit violation feedback, safe abstention fallback).

---

## 2. Live API Showcase

### Interactive Swagger UI Execution (`POST /query`)

![Live Swagger UI POST /query Execution](assets/01_swagger_api_query.png)

Real HTTP responses captured from the running FastAPI service (all payloads saved under [`docs/examples/`](examples/)):

### Example A — Grounded Incident Analysis with Verified Citations ([`query_cited.json`](examples/query_cited.json))
- **Question:** *"What caused the brief p99 latency jump on the hosted text generation endpoint in us-west-2, and what mitigation was applied to bring it back down?"*
- **Answer (excerpt):**
  > In us-west-2 (on serving-pool-gpu-03), the 99th-percentile token latency spike from ~120ms to ~260ms was caused by scheduler-induced batch reshaping combined with an insufficiently discriminative kernel cache key, which caused the runtime to mark an existing compiled kernel as incompatible and trigger repeated fallback to a safe path and recompilations under load **[1]**. To bring latency back down, engineers first rolled back the scheduler policy to the previous default (runtime-2.3.0 behavior) on a canary subset and then completed a full rollback to pre-2.3.1 scheduler behavior... **[1]**
- **Verification & Latency:** `abstained: false`, `verification.is_valid: true` (`attempts: 1`, `retried: false`), citation `[1]` → `linear` (`dsid_e25bd193a30949bab1c03a466ecbae5a`, section `timeline`), `search_ms: 12.9`, `rerank_ms: 670.01`, `verify_ms: 0.06`.

### Example B — Metadata-Filtered Retrieval (`source_types: ["github"]`) ([`query_filtered.json`](examples/query_filtered.json))
- **Question:** *"What are the default size limits for file uploads and total request size for the new multipart upload support on the OpenAI-compatible API endpoints?"*
- **Answer:**
  > For the new multipart/form-data support on the OpenAI-compatible API endpoints, the default limits are 10MiB per file (`max_file_size`) and 50MiB per total request (`max_total_request_size`) **[1], [2]**.
- **Verification & Latency:** Both citations `[1]` (`release_notes`) and `[2]` (`description`) are strictly from `source_type: "github"` (`dsid_ae068ee4aa9640159427cd941bef0238`), `search_ms: 8.03`, `rerank_ms: 373.03`, `total_ms: 2637.18`.

### Example C — Safe Abstention on Unanswerable Query ([`query_abstained.json`](examples/query_abstained.json))
- **Question:** *"What are the exact Azure Marketplace metering dimension names and units we use for Hosted API (input tokens, output tokens, embeddings, rerank), and what rounding/aggregation policy do we apply when reporting usage to Azure?"*
- **Answer:**
  > I cannot answer this question because the provided context does not contain information about Azure Marketplace metering dimension names, units, or Azure usage reporting policies. The available documentation only covers GCP Marketplace billing dimensions and internal billing meter specifications.
- **Verification:** `abstained: true`, `citations: []`, `verification.is_valid: true` — even though Qdrant/Bedrock retrieved the closest matching GCP Marketplace billing spec (`dsid_438e745853924b8cb66fd71ec1c6ad2e`, `rerank_score: 0.867`), the system refused to conflate GCP with Azure.

Also captured: [`health.json`](examples/health.json) (`status: "ok"`, `indexed_chunks: 15741`, `has_sparse_vectors: true`, `bedrock_rerank_model: "cohere.rerank-v3-5:0"`).

---

## 3. Observability & Vector Index Inspection

### Arize Phoenix — Live Traces List (`enterprise-search`)

![Arize Phoenix Traces List](assets/02_phoenix_traces_list.png)

Live `POST /query` traces exported via OpenTelemetry (`PHOENIX_COLLECTOR_ENDPOINT`) showing per-trace latency, token counts, and costs alongside the full span breakdown.

### Arize Phoenix — Nested OpenTelemetry Span Waterfall & Attributes

![Arize Phoenix Trace Waterfall](assets/03_phoenix_trace_waterfall.png)

Drilling into a live `rag.query` trace (`7.9s` end-to-end) exposes every pipeline stage (`rag.retrieve` `265ms` → `EmbedContent` `247ms`, `rag.rerank` `395ms`, `rag.generate` `7.3s` → `GenerateContent` `7.2s` / `5,224` tokens, `rag.verify_citations` `0ms`) and custom attributes (`rag.retrieval_mode: hybrid`, `rag.citation_attempts: 1`, `rag.verify_ms: 0.04`, `rag.abstained: false`).

### Qdrant Dashboard — Hybrid Collection & Payload Schema

![Qdrant Collection Overview](assets/04_qdrant_dashboard.png)

The Qdrant collection `enterprise_search_slice3` (`status: "green"`, `15,741` points across 5 segments) combines `768d` Cosine dense vectors, `idf`-modified sparse vectors, and keyword payload indexes on `doc_id` and `source_type` for filtered retrieval and future ACL enforcement.

---

## 4. Evaluation Progression & Engineering Benchmarks

### Eval-Driven Architecture Progression (Slices 1–6)

![Eval-Driven Progression Slices 1-6](assets/05_eval_progression.png)

Every engineering slice was measured on a fixed 50-question stratified dev split (`Slices 1–5`) before running once on the unseen 50-question held-out test split (`Slice 6`), confirming `0.0 pp` degradation in Factuality (`100%`), Correctness (`80%`), and Citation Validity (`100%`).

### Qdrant Hybrid Retrieval & Vector Quantization Tuning

![Qdrant Hybrid & Quantization Benchmark](assets/06_qdrant_hybrid_benchmark.png)

Combining dense semantic similarity (`768d`) with BM25 IDF lexical matching via RRF lifted Recall@5 from `79.8%` to `87.0%` (`+7.2 pp`) and Precision@5 from `48.1%` to `58.7%` (`+10.6 pp`) at `8.30 ms` P95 search latency. Scalar `int8` quantization reduces dense vector RAM by **4×** (`46.12 MB` → `11.53 MB`) while preserving identical `87.0%` hybrid recall.

### Held-Out Latency Breakdown & Cross-Source Coverage

![Held-Out Latency and Source Coverage](assets/07_latency_and_sources.png)

Retrieval (`33.8 ms` search P95), reranking (`493.7 ms` P95), and citation verification (`0.11 ms` P95) account for less than ~12% of end-to-end P95 latency, while `100%` factuality holds uniformly across all 9 enterprise data sources.

---

## Key Engineering Takeaways

1. **Measurable, incremental RAG optimization:** Source-aware chunking (`+7.54 pp` recall), hybrid RRF (`+7.21 pp` recall), and Bedrock Cohere reranking (`+5.49 pp` recall, `+12.00 pp` correctness) each delivered verified gains prior to touching generation.
2. **Deterministic guardrails over prompt-only trust:** Structured Pydantic JSON outputs plus a `0.05 ms` deterministic citation verifier eliminated hallucinated citations and lifted factuality from `88.00%` to `100.00%` with `100.00%` abstention recall on unanswerable queries.
3. **Production-ready observability & deployment:** Fully containerized 3-service Docker Compose stack (`api`, `qdrant`, `phoenix`) with nested OpenTelemetry instrumentation, idempotent UUID5 ingestion, and documented AWS EC2 IAM-role deployment.
