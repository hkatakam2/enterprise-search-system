# Enterprise Search System

A production-oriented RAG question-answering system built over **EnterpriseRAG-Bench** (synthetic multi-source company data across Slack, Gmail, Jira, Confluence, Google Drive, GitHub, Linear, HubSpot, and Fireflies) with **enforced, deterministically verified source citations**, **hybrid dense + BM25 retrieval**, **Amazon Bedrock Cohere Rerank**, and **Arize Phoenix** OpenTelemetry observability—packaged for **AWS EC2 + Docker Compose**.

---

## Architecture

```mermaid
flowchart LR
    Docs["Enterprise Corpus (9 sources)"] --> Chunk["Source-Aware Chunking (500 tok, context headers)"]
    Chunk --> Embed["Gemini Embedding (gemini-embedding-001, 768d) + BM25 IDF"]
    Embed --> Qdrant[("Qdrant Hybrid Index (15,741 chunks)")]

    User["POST /query"] --> QEmbed["Query Embed + Sparse Encode"]
    QEmbed --> Stage1["Stage 1: Qdrant Hybrid RRF (top 30)"]
    Qdrant --> Stage1
    Stage1 --> Stage2["Stage 2: AWS Bedrock Cohere Rerank v3.5 (top 5)"]
    Stage2 --> Gen["Gemini Generation (Structured JSON + inline [N] citations)"]
    Gen --> Verify{"Deterministic Citation Verifier"}
    Verify -- "Valid / Abstained" --> Resp["QueryResponse + Citations + Latency"]
    Verify -- "Invalid [N] (max 1 retry)" --> Gen
    User -. "OpenTelemetry Spans" .-> Phoenix["Arize Phoenix UI (:6006)"]
```

### Tech Stack
| Layer | Choice |
|---|---|
| **Generation & Judge** | Google Gemini (`gemini-4-hydrogen`) via `google-genai` SDK with Pydantic structured outputs |
| **Embeddings** | `gemini-embedding-001` (`768d`, Matryoshka-compatible) |
| **Vector & Lexical DB** | Qdrant (`dense` 768d Cosine HNSW + `sparse` BM25 IDF, fused via RRF) |
| **Reranker** | `cohere.rerank-v3-5:0` via Amazon Bedrock (`boto3` `bedrock-agent-runtime`) |
| **API & Runtime** | FastAPI + Uvicorn, Python 3.12, `uv` |
| **Observability** | Self-hosted Arize Phoenix (`arizephoenix/phoenix`) + OpenTelemetry (`rag.query`, `rag.retrieve`, `rag.rerank`, `rag.generate`, `rag.verify_citations`) |
| **Deployment** | Docker + Docker Compose on AWS EC2 (`api` + `qdrant` + `phoenix`) |

---

## Visual Showcase

See [**docs/SHOWCASE.md**](docs/SHOWCASE.md) for the complete walkthrough—including live FastAPI Swagger UI captures, Qdrant hybrid collection inspection, reproducible charts, and real JSON outputs ([`docs/examples/`](docs/examples/)) covering cited answers, `source_types` filtering, and deterministic abstention.

![Production RAG Architecture](docs/assets/08_architecture_overview.png)

![Eval-Driven Progression Slices 1–6](docs/assets/05_eval_progression.png)

![Arize Phoenix OpenTelemetry Trace Waterfall](docs/assets/03_phoenix_trace_waterfall.png)

---

## Eval-Driven Progression (Slices 1–6)

Every architectural change was measured against a fixed **50-question stratified dev split** (`data/processed/dev_questions.jsonl`, 47 with gold docs + 3 `info_not_found`), then validated once on a **50-question unseen held-out test split** (`data/processed/test_questions.jsonl`, 47 with gold docs + 2 `info_not_found`).

| Slice | Change Introduced | Context Recall@5 | Context Precision@5 | Factuality | Correctness | Citation Validity | Total P95 | Total P99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Slice 1: Baseline** | Fixed 500-token chunking, dense-only `768d` | 72.25% | 40.85% | 76.00% | 56.00% | — | 15,185.0 ms | 20,340.3 ms |
| **Slice 2: Source-Aware** | Thread/heading/ticket chunking + `[SOURCE \| Title]` headers | 79.79% | 48.09% | 74.00% | 64.00% | — | 8,770.3 ms | 11,361.6 ms |
| **Slice 3: Hybrid RRF** | Qdrant `dense` + `sparse` BM25 IDF + RRF fusion | 87.00% | 58.30% | 86.00% | 68.00% | — | 9,170.3 ms | 11,704.3 ms |
| **Slice 4: Bedrock Rerank** | Stage-1 RRF (`N=30`) → `cohere.rerank-v3-5:0` (`top_k=5`) | 92.49% | 65.11% | 88.00% | 80.00% | — | 9,523.2 ms | 16,084.1 ms |
| **Slice 5: Verified Citations** | Structured schema, deterministic verification, 1 retry + abstention | 92.49% | 65.53% | 100.00% | 80.00% | 100.00% | 14,620.8 ms | 23,382.8 ms |
| **Slice 6: Held-Out Test** | **Unseen test split (`n=50`)** — zero tuning on this split | **91.84%** | **61.28%** | **100.00%** | **80.00%** | **100.00%** | **13,249.2 ms** | **16,121.8 ms** |

**Held-out generalization highlights (`slice6_heldout_test` vs `slice5_citations`):**
- **Factuality (`100.00%`)**, **Answer Correctness (`80.00%`)**, and **Citation Validity (`100.00%`)** held flat with `+0.00 pp` drop on unseen questions (`0.00%` citation retry rate, `94.00%` abstention accuracy, `100.00%` `info_not_found` abstention recall).
- **Context Recall@5** shifted only `-0.65 pp` (`92.49%` → `91.84%`) and **Fact Coverage** improved `+0.89 pp` (`76.50%` → `77.39%`).
- **Total P50 / P95 / P99 latency** on held-out test: `4,933.0 ms` / `13,249.2 ms` / `16,121.8 ms` (dominated by Gemini structured generation P95 `12,755.9 ms`; Qdrant search P95 is `33.8 ms`, Bedrock Rerank P95 is `493.7 ms`, citation verification P95 is `0.11 ms`).

---

## Key Engineering Decisions & Tradeoffs

1. **Source-Aware Chunking over Fixed Windows (`+7.54 pp` Recall@5, `+7.24 pp` Precision@5)**
   - Fixed 500-token windows split Slack threads mid-conversation and stripped Confluence/Drive section context.
   - `src/enterprise_search/chunking.py` preserves Slack turn groups, email headers, Markdown/Wiki headings, and structured ticket fields (Jira, Linear, GitHub, HubSpot, Fireflies), prepending a compact `[SOURCE | Title | Section]` header so every chunk is self-contained.

2. **Qdrant Hybrid RRF + Index Tuning (`+7.21 pp` Recall@5, `+10.21 pp` Precision@5)**
   - Dense-only missed exact identifiers (`SUP-1842`, `Last-Event-ID`, specific SLA numbers). From `eval_results/slice3_qdrant_tuning.json` (`15,741` points):
     - Dense-only (`768d`): `79.79%` recall / `48.09%` precision (`7.33 ms` search P95)
     - Sparse-only (BM25 IDF): `83.01%` recall / `57.45%` precision (`2.95 ms` search P95)
     - Hybrid (RRF): `87.00%` recall / `58.72%` precision (`8.30 ms` search P95)
   - **Memory vs. Accuracy Tuning:** Tested Matryoshka `256d` (`15.37 MB` dense RAM, `87.97%` hybrid recall / `56.17%` precision) and Scalar `int8` quantization (`11.53 MB` dense RAM — ~4x reduction vs `46.12 MB` `fp32`, identical `87.00%` recall / `58.30%` precision). Kept `768d` `fp32` as default for maximum precision at 15.7k chunks, with `int8` ready for 10x+ scale.

3. **Two-Stage Reranking Candidate Sweep (`+5.49 pp` Recall@5, `+12.00 pp` Correctness)**
   - Swept `rerank_candidates` (`N=20, 30, 50`) in `eval_results/slice4_rerank_n*_retrieval.json`:
     - `N=20`: `92.49%` recall, `65.11%` precision, rerank P95 `349.76 ms` / P99 `1,185.72 ms`
     - `N=30` *(selected)*: `92.49%` recall, `65.53%` precision, rerank P95 `388.22 ms` / P99 `498.65 ms`
     - `N=50`: `92.49%` recall, `65.11%` precision, rerank P95 `474.90 ms` / P99 `595.87 ms`
   - `N=30` captured the peak precision (`65.53%`) while adding ~`325–355 ms` median rerank latency (`~577–592 ms` P95) — a worthwhile tradeoff for `+12 pp` answer correctness.

4. **Deterministic Citation Verification & Explicit Abstention (`100%` Factuality, `100%` Citation Validity)**
   - Prompting alone still leaked ungrounded claims (`88.00%` factuality in Slice 4).
   - `src/enterprise_search/generation.py` enforces a Pydantic `StructuredGeneration` schema (`answer`, `cited_chunk_nums`, `abstained`, `abstention_reason`), validates in Python (~`0.04 ms` mean) that every inline `[N]` matches `cited_chunk_nums` and falls within `[1..len(chunks)]` with non-empty citations when not abstaining, retries once with explicit violation feedback if invalid, and falls back to safe abstention if retry fails.

---

## Intentionally Scoped Out (Production Notes)

- **Document-Level RBAC / ACLs:** Not built for the single-tenant benchmark. In production, ingest an `allowed_groups: list[str]` payload field (already indexed via Qdrant keyword payload indexes like `source_type`) and pass a mandatory `MatchAny` Qdrant `Filter` derived from the authenticated user's JWT/IdP claims on every retrieval call.
- **Streaming / CDC Ingestion:** Uses an idempotent batch CLI (`scripts/ingest.py` with deterministic UUID5 chunk IDs) rather than Kafka/webhook connectors.
- **Custom Frontend UI:** FastAPI's built-in Swagger UI (`/docs`) and Arize Phoenix (`:6006`) provide interactive querying and trace inspection without frontend boilerplate.

---

## Quick Start (Local Docker Compose)

1. **Configure environment:**
   ```bash
   cp .env.example .env
   # Set GEMINI_API_KEY in .env
   ```
2. **Start Qdrant, Arize Phoenix, and FastAPI:**
   ```bash
   docker compose up -d --build
   ```
   *(If port `8000` is already in use locally, pass `API_PORT=8001 docker compose up -d --build`.)*
3. **Prepare data & ingest (first time only):**
   ```bash
   docker compose exec api python scripts/prepare_dataset.py
   docker compose exec api python scripts/ingest.py --strategy source_aware --hybrid
   ```
4. **Verify:**
   - Health check: `curl http://localhost:8000/health`
   - Interactive API docs: `http://localhost:8000/docs`
   - Arize Phoenix traces: `http://localhost:6006`

---

## AWS EC2 + Docker Compose Deployment Runbook

### 1. Provision EC2 Instance & IAM Role
- **Instance Type:** `t3.medium` (2 vCPU, 4 GB RAM) with `25–30 GB` `gp3` EBS volume (Ubuntu 24.04 LTS or Amazon Linux 2023).
- **IAM Instance Profile:** Attach an IAM role to the EC2 instance granting Bedrock rerank access in `us-east-1` (no static AWS keys needed in `.env`):
  ```json
  {
    "Version": "2012-10-17",
    "Statement": [
      {
        "Effect": "Allow",
        "Action": ["bedrock:Rerank", "bedrock:InvokeModel"],
        "Resource": "arn:aws:bedrock:us-east-1::foundation-model/cohere.rerank-v3-5:0"
      }
    ]
  }
  ```
- **Security Group Inbound Rules:**
  - `22` (TCP): Your IP (SSH)
  - `8000` (TCP): Your IP or demo CIDR (FastAPI `/query`, `/health`, `/docs`)
  - `6006` (TCP): Your IP (Arize Phoenix UI — restrict to your IP since `PHOENIX_ENABLE_AUTH=false`)

### 2. Install Docker & Start the Stack on EC2
```bash
# Ubuntu example: install Docker + Compose plugin
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 git
sudo usermod -aG docker $USER
newgrp docker

git clone <your-repo-url> enterprise-search-system
cd enterprise-search-system

cp .env.example .env
nano .env   # Set GEMINI_API_KEY (AWS_REGION=us-east-1 is already set; IAM role handles Bedrock auth)

docker compose up -d --build
```

### 3. Ingest Corpus & Smoke-Test Live Deployment
```bash
# Download EnterpriseRAG-Bench splits + corpus subset and index into Qdrant
docker compose exec api python scripts/prepare_dataset.py
docker compose exec api python scripts/ingest.py --strategy source_aware --hybrid

# Verify health (status=ok, indexed_chunks=15741, has_sparse_vectors=true)
curl -sf http://localhost:8000/health | python3 -m json.tool

# Run a live reranked + citation-verified query
curl -sf -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What uptime and latency SLA targets are stated for hosted vs reserved LLM inference?"}' \
  | python3 -m json.tool
```
Open `http://<EC2_PUBLIC_IP>:6006` to inspect the full `rag.query` trace (`rag.retrieve` → `rag.rerank` → `rag.generate` → `rag.verify_citations`) with per-stage latencies.

---

## Development & Testing

```bash
uv sync
uv run --with pytest pytest
```
