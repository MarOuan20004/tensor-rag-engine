# TensorRAG-Engine

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-v1.16-red.svg?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8%20Quantized-blue.svg?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![CI](https://github.com/MarOuan20004/tensor-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/MarOuan20004/tensor-rag-engine/actions/workflows/ci.yml)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Mypy: Strict](https://img.shields.io/badge/Mypy-Strict-blue.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **High-Performance Two-Stage Hybrid Retrieval (Dense BGE + Sparse BM25 RRF), ONNX INT8 Cross-Encoder Re-Ranking, and Asynchronous SSE FastAPI Microservice on CPU.**

**Author:** [Marwane Hajjy](https://github.com/MarOuan20004) (Grenoble INP - Ensimag & M2 AI UGA)  
**Domain:** Forward Deployed AI Engineering & Low-Latency Retrieval Systems

---

## 🚀 Overview & Key Highlights

TensorRAG-Engine is a modular two-stage retrieval and cross-encoder reranking microservice built to run entirely on standard CPU hardware without GPU dependencies. Under the **End-to-End Live Docker Qdrant** `K=30` benchmark on an Intel Core i5-1235U (`ort_intra_op_threads=6`), `onnx_int8_dynamic` achieves **936.14 ms P50 / 1044.75 ms P95** SSE Retrieval TTFT — a **42.2% P95 latency reduction** compared to the PyTorch FP32 baseline (`1808.92 ms` P95) — see [Benchmark Results](#-benchmark-results) (where isolated in-memory reranker-only timings are also reported).

**Generation modes:**
- **Default (`deterministic_extractive`):** No external LLM call — constructs a deterministic answer from the top reranked passages with `[Doc i]` citations and streams words over SSE.
- **Optional LLM (`openai_compatible`):** Streams tokens from an OpenAI-compatible API (Ollama, vLLM, etc.) configured via `.env` (see `.env.example`), with automatic fallback to extractive mode on error.

### Live Web UI Demo

![TensorRAG-Engine Live Web UI](assets/ui-screenshot.png)

*Live query inspector running on CPU (Docker Qdrant Hybrid RRF + ONNX INT8 Cross-Encoder): shows streamed `[Doc i]`-grounded answers, per-stage latency telemetry (`Embedding`, `Qdrant Hybrid`, `ONNX INT8 Rerank`, `Retrieval TTFT`), and Cross-Encoder rank shifts (`Δrank`).*  
🎬 **[Watch the live streaming demo video (`assets/demo.mp4`)](assets/demo.mp4)** *(Ryanair & EasyJet baggage queries over real-time SSE)*.

```
                                  TENSORRAG-ENGINE ARCHITECTURE
                                  
   +--------------------+
   | Technical Query    |
   +---------+----------+
             |
             v
   +--------------------------------------------------------------------------+
   | STAGE 1: HYBRID RETRIEVAL (QDRANT v1.16)                                 |
   |                                                                          |
   |   [Dense Embedding]   BAAI/bge-small-en-v1.5 (384d, Cosine)              |
   |           |                                                              |
   |           +-------> Parallel Prefetch (Depth 30-50)                      |
   |           |                      |                                       |
   |   [Sparse BM25]       Qdrant/bm25 with Server-Side Modifier.IDF          |
   |                                  v                                       |
   |                     Server-Side Reciprocal Rank Fusion (RRF, k=60)       |
   +----------------------------------+---------------------------------------+
                                      | Top-30 Candidates
                                      v
   +--------------------------------------------------------------------------+
   | STAGE 2: CROSS-ENCODER RE-RANKING (ONNX RUNTIME INT8)                    |
   |                                                                          |
   |   • Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (Bidirectional Attention)|
   |   • Quantization: INT8 Dynamic (MatMulInteger) & Static QDQ (VNNI)       |
   |   • Optimization: Length-Sorted Dynamic Batching (Zero Redundant Padding)|
   |   • Execution: Dedicated Bounded ThreadPoolExecutor (Loop Protection)    |
   +----------------------------------+---------------------------------------+
                                      | Top-5 Verified Candidates
                                      v
   +--------------------------------------------------------------------------+
   | ASYNC ASGI MICROSERVICE & REAL-TIME SSE STREAMING                          |
   |                                                                          |
   |   • Event 1 (event: citations): Emits verified citations upfront (TTFT)  |
   |   • Event 2 (event: token): Streams extractive or optional LLM tokens    |
   |   • Event 3 (event: done): Latency breakdown & deterministic citation audit|
   |   • Interactive Web UI: Glassmorphism live inspector at http://localhost:8000/
   +--------------------------------------------------------------------------+
```

---

## 📊 Benchmark Results

All benchmarks below were executed on the same host hardware (`12th Gen Intel(R) Core(TM) i5-1235U`, `x86_64`, 12 logical cores, `ort_intra_op_threads=6`) and software stack (`Python 3.12.3`, `PyTorch 2.15.0+cu132`, `Transformers 4.53.3`, `ONNX Runtime 1.31.1`):
- **Reports:** [`latest.json`](benchmarks/results/latest.json), [`reranker_bench.json`](benchmarks/results/reranker_bench.json) & [`beir_scifact.json`](benchmarks/results/beir_scifact.json) (`2026-12-10`); [`stage1_retrieval_metrics.json`](benchmarks/results/stage1_retrieval_metrics.json) (`2026-12-07`).

### 1A. End-to-End Latency & TTFT — Live Docker Qdrant (Primary, `benchmarks/results/latest.json`)

Measured across `200` Travel & Airlines queries (after `20` warm-up queries), `K=30` candidates $\rightarrow$ Top-`5`, concurrency = `10` with **real FastEmbed (`BAAI/bge-small-en-v1.5` + `Qdrant/bm25`) query encoding and live Docker `qdrant/qdrant:v1.16.0` hybrid RRF search** (`deterministic_extractive` generation):

| Configuration | Rerank P50 | Rerank P95 | SSE TTFT P50 | SSE TTFT P95 | SSE TTFT P99 | TTFT P95 vs FP32 | Seq QPS | Conc-10 QPS | RSS RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_baseline_pytorch_fp32_sync` | 1475.98 ms | 1780.60 ms | 1500.87 ms | 1808.92 ms | 2023.77 ms | Ref (0.0%) | 0.65 | 0.69 | 1176.2 MB |
| `2_onnx_fp32` | 1366.49 ms | 1539.23 ms | 1405.84 ms | 1583.78 ms | 1683.41 ms | +12.4% | 0.71 | 1.01 | 1997.2 MB |
| `3_onnx_int8_async_batched` | **894.29 ms** | **1000.77 ms** | **936.14 ms** | **1044.75 ms** | **1095.43 ms** | **+42.2%** | **1.06** | **1.70** | 2106.3 MB |

Granular P95 stage breakdown (`Embedding` + `Qdrant Hybrid` + `Rerank` = `SSE Citations TTFT`):
- `1_baseline_pytorch_fp32_sync`: `26.13 ms` Embed + `13.39 ms` Qdrant + `1780.60 ms` Rerank $\rightarrow$ **`1808.92 ms`** TTFT P95
- `2_onnx_fp32`: `35.28 ms` Embed + `17.04 ms` Qdrant + `1539.23 ms` Rerank $\rightarrow$ **`1583.78 ms`** TTFT P95
- `3_onnx_int8_async_batched`: `34.14 ms` Embed + `16.53 ms` Qdrant + `1000.77 ms` Rerank $\rightarrow$ **`1044.75 ms`** TTFT P95

### 1B. In-Memory Latency — Isolates Cross-Encoder Reranker (`load_embedders=False`)

Same `200` queries and `120`-document corpus with FastEmbed disabled (`0.29–0.36 ms` P95) and an offline Qdrant stub (`3.19–3.87 ms` P95) to isolate pure CPU reranking and async SSE concurrency overhead:

| Configuration | Rerank P50 | Rerank P95 | SSE TTFT P50 | SSE TTFT P95 | SSE TTFT P99 | TTFT P95 vs FP32 | Seq QPS | Conc-10 QPS | RSS RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_baseline_pytorch_fp32_sync` | 1258.62 ms | 1362.32 ms | 1267.70 ms | 1370.97 ms | 1474.06 ms | Ref (0.0%) | 0.79 | 0.77 | 1348.0 MB |
| `2_onnx_fp32` | 1200.51 ms | 1336.05 ms | 1210.92 ms | 1347.28 ms | 1453.42 ms | +1.7% | 0.82 | 1.00 | 2162.1 MB |
| `3_onnx_int8_async_batched` | **623.10 ms** | **670.33 ms** | **631.34 ms** | **679.78 ms** | **704.54 ms** | **+50.4%** | **1.58** | **1.76** | 2171.2 MB |

> **Why 1A differs from 1B:** Live Qdrant (1A) adds ~50 ms P95 for real FastEmbed dense+BM25 encoding and Qdrant server fusion (`34.14 + 16.53 ms`), and live hybrid retrieval surfaces longer candidate passages (`894 ms` vs `623 ms` P50 rerank) than simple in-memory lexical fallback. End-to-End (1A) is the primary user-facing TTFT metric.

### 2. Cross-Encoder Backend Latency, Quality & FP32 Parity (`benchmarks/results/reranker_bench.json`)

Evaluated across `60` queries (+ `10` warm-up), `K=30` candidates $\rightarrow$ Top-`10`, `batch_size=16`, `max_length=256`, `length_sort=True`:

| Execution Backend | Model Size | P50 Latency | P95 Latency | P95 vs FP32 | NDCG@10 | MRR@10 | Spearman $\bar{\rho}$ vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 Hybrid RRF Baseline** | — | — | — | — | 0.2102 | 0.1092 | — |
| **PyTorch FP32** | 86.8 MB | 1527.70 ms | 1705.62 ms | +0.0% | **0.9729** | 1.0000 | 1.0000 (Ref) |
| **ONNX FP32** | 86.8 MB | 1450.91 ms | 1779.83 ms | -4.3% | **0.9729** | 1.0000 | 1.0000 |
| **ONNX INT8 Dynamic** | **56.1 MB** | **844.38 ms** | **913.66 ms** | **+46.4%** | **0.9695** | 1.0000 | **0.9655** |
| **ONNX INT8 Static (QDQ)** | 56.2 MB | 1083.80 ms | 1224.51 ms | +28.2% | 0.9593 | 1.0000 | 0.8616 |

> **Notes on Table 2:**
> - **Stage 1 baseline dashes (`—`):** Candidates are pre-constructed without cross-encoder inference, so rerank latency is not applicable.
> - **Synthetic candidate pool caveat:** Relevant documents are injected at deterministic initial ranks (5–24) across a small 120-document demo corpus to isolate reranker lifting and FP32-vs-INT8 parity. Saturated `MRR@10 = 1.0000` reflects this controlled pool rather than an open-domain IR benchmark (see Table 3B below for external BEIR SciFact results).
> - **Static QDQ vs Dynamic INT8 (calibrated on Travel domain):** `onnx_int8_static` was re-calibrated with `MinMax` on `200` balanced Travel & Airlines `(query, passage)` pairs (`57` positive / `143` negative from `data/corpus.jsonl` + `data/queries.jsonl`, reaching $\rho = 0.9919$ on 50 calibration pairs) and non-deterministic `set` relevance assignment in `benchmark_reranker.py` was fixed. Across all 60 benchmark queries, ranking quality and Spearman fidelity now align monotonically without inversion: `pytorch_fp32` (`0.9729` NDCG@10, `52/60` exact Top-2 ordering) > `onnx_int8_dynamic` (`0.9695` NDCG@10 / `-0.34` pt, $\bar{\rho} = 0.9655$, `51/60` exact Top-2) > `onnx_int8_static` (`0.9593` NDCG@10 / `-1.36` pt, $\bar{\rho} = 0.8616$, `48/60` exact Top-2), with every backend placing both relevant docs in the Top-2 on `60/60` queries. Because fixed `MinMax` activation scales introduce slight noise across low-scoring distractors and QDQ overhead runs slower on non-server CPUs (`+28.2%` vs `+46.4%` P95), **`onnx_int8_dynamic`** (per-batch `DynamicQuantizeLinear`) remains the default backend.

### 3A. Synthetic Demo — Travel & Airlines (`benchmarks/results/stage1_retrieval_metrics.json`)

Evaluated against a live Docker `qdrant/qdrant:v1.16.0` server (`120` Travel & Airlines documents, `60` stratified queries):

| Retrieval Mode | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Exact Lexical (20) | Semantic Paraphrase (20) | Mixed Hybrid (20) | Mean Latency | P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.9778 | 1.0000 | 0.8528 | 0.8846 | 1.0000 | 0.9201 | 0.7339 | 9.45 ms | 15.06 ms |
| `bm25` | 0.9333 | 0.9778 | 0.8661 | 0.8799 | 1.0000 | 0.8110 | **0.8287** | **1.46 ms** | **1.86 ms** |
| `hybrid_rrf` | 0.9778 | 1.0000 | 0.8639 | 0.8935 | 1.0000 | 0.9028 | 0.7778 | 10.11 ms | 15.70 ms |
| `hybrid_dbsf` | **0.9833** | **1.0000** | **0.8694** | **0.8943** | 1.0000 | **0.9298** | 0.7532 | 8.57 ms | 9.31 ms |

> **Note on Table 3A:** On this small 120-document demo corpus, `hybrid_rrf` (`0.8935`) and `hybrid_dbsf` (`0.8943`) outperform both `dense` (`0.8846`) and `bm25` (`0.8799`) overall while preserving `1.0000` Recall@10. On the `Mixed Hybrid` slice, `bm25` leads (`0.8287`) because queries explicitly name airline entities and regulatory codes (e.g., `EU261-COMPENSATION-600`).

### 3B. Real-World Data — BEIR SciFact (`benchmarks/results/beir_scifact.json`)

Evaluated zero-shot against live Docker `qdrant/qdrant:v1.16.0` on **5,000 real PubMed biomedical abstracts** (from 5,183 raw corpus docs, `data/beir_scifact/corpus.jsonl`) and all **300 held-out SciFact test queries** (`2026-12-10`, `ort_intra_op_threads=6`, `candidates_k=30`):

| Configuration | Recall@5 | Recall@10 | Recall@30 | MRR@10 | NDCG@10 | Mean (ms) | P50 (ms) | P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` (`bge-small-en-v1.5`) | 0.7686 | 0.8469 | 0.9100 | 0.6858 | 0.7219 | 16.70 | 15.13 | 21.86 |
| `bm25` (`Qdrant/bm25` IDF) | 0.7459 | 0.8088 | 0.8762 | 0.6473 | 0.6836 | **5.06** | **4.70** | **7.61** |
| `hybrid_rrf` ($k=60$) | 0.7943 | 0.8739 | 0.9310 | 0.7033 | 0.7417 | 18.50 | 17.27 | 27.01 |
| `hybrid_dbsf` | **0.7973** | **0.8746** | **0.9320** | **0.7114** | **0.7470** | 18.32 | 17.06 | 27.70 |
| `hybrid_rrf + onnx_int8_dynamic` | 0.7629 | 0.8212 | 0.9310 | 0.6574 | 0.6914 | 1041.79 | 1024.08 | 1200.52 |

> **Candid Analysis of Real-World BEIR SciFact Results (see [`benchmarks/results/beir_scifact.md`](benchmarks/results/beir_scifact.md)):**
> - **Stage 1 hybrid fusion clearly works on real biomedical claims:** `hybrid_rrf` (`0.7417` NDCG@10, `0.8739` Recall@10, `0.9310` Recall@30) improves over both `dense` (`0.7219`) and `bm25` (`0.6836`), and `hybrid_dbsf` reaches `0.7470` NDCG@10 at `17.06 ms` P50.
> - **Zero-shot MS MARCO Cross-Encoder regresses `-5.03` NDCG@10 points (`0.7417` $\rightarrow$ `0.6914`) on SciFact:** Two concrete factors explain this drop: (1) `ms-marco-MiniLM-L-6-v2` was trained on short Bing web search passages rather than scientific claim verification over dense PubMed abstracts, whereas `BAAI/bge-small-en-v1.5` generalizes better zero-shot on scientific text; and (2) `max_length=256` with `truncation="only_second"` clips longer PubMed abstracts that BGE (`512` tokens) and BM25 (full document) evaluate completely. On domain-mismatched long abstracts, Stage 1 `hybrid_rrf` / `hybrid_dbsf` alone outperforms the out-of-domain MS MARCO reranker at ~60× lower latency (`17 ms` vs `1024 ms` P50).

---

## 🛠️ Quick Start

### 0. Prerequisites & Environment Configuration
> **Important for fresh clones:** Binary `*.onnx` weights are excluded by `.gitignore`. You must run `make quantize` (step 4) before `make serve` to download `cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face and export ONNX FP32/INT8 weights locally (otherwise the server falls back to `pytorch_fp32` or the built-in lexical fallback).
>
> To enable optional LLM generation (e.g. Ollama `qwen2.5:1.5b-instruct`), copy `.env.example` to `.env` and set `TENSOR_RAG_LLM_PROVIDER=openai_compatible`.

#### Docker Compose (Fresh Clone)
```bash
# Optional Step 0 for ONNX INT8 speed (otherwise auto-falls back to pytorch_fp32):
# make quantize

docker compose up --build -d
docker compose exec tensor-rag-api python -m tensor_rag.ingestion
curl http://localhost:8000/health
```

### 1. Setup Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

### 2. Start Qdrant Vector Database
```bash
make up
# Launches Qdrant v1.16 on port 6333
```

### 3. Generate Demo Corpus & Ingest
```bash
make corpus
make ingest
# Indexes 120 dense vectors (384d) and sparse BM25 token weights
```

### 4. Quantize Cross-Encoder Models
```bash
make quantize
# Exports cross-encoder/ms-marco-MiniLM-L-6-v2 to ONNX FP32, INT8 Dynamic, and INT8 Static
```

### 5. Launch the Microservice
```bash
make serve
# Starts FastAPI on http://0.0.0.0:8000 with interactive Swagger at /docs
```

---

## 💻 Testing the System

### Option A: Web Chat & Re-Ranking Inspector (Browser)
Open **`http://localhost:8000/`** in your browser.
- **Real-Time Token Streaming:** Live Server-Sent Events (SSE).
- **Verified Citations Cards:** Displays Cross-Encoder scores and rank shifts (`Δrank`).
- **Granular Latency Telemetry:** Instant breakdown of Embedding, Qdrant Hybrid, ONNX INT8, and TTFT metrics.

### Option B: Interactive Terminal CLI
```bash
make chat
# Or: .venv/bin/python scripts/chat.py
```

### Option C: cURL
```bash
curl -N -X POST http://localhost:8000/v1/query/stream \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does Qdrant Reciprocal Rank Fusion combine dense and sparse BM25 scores?",
    "retrieval_mode": "hybrid_rrf",
    "candidates_k": 30,
    "top_k": 4
  }'
```

---

## 🧪 Automated Testing & Code Quality

```bash
# Unit tests with coverage enforcement (>= 80%, excluding @pytest.mark.integration)
make test

# Numerical parity validation (PyTorch FP32 vs ONNX FP32 vs INT8 Spearman)
make test-parity

# Full test suite
make test-all

# Real-world BEIR SciFact evaluation (5,000 PubMed abstracts, 300 test queries)
make download-scifact && make eval-scifact

# Linting and static type checking
make lint
```

---

## 📂 Project Structure

```
tensor-rag-engine/
├── assets/
│   ├── demo.mp4                     # 46s live streaming demo (Ryanair & EasyJet queries)
│   └── ui-screenshot.png            # Live web UI screenshot with citations & telemetry
├── benchmarks/
│   ├── results/                     # Reproducible JSON & Markdown reports
│   │   ├── beir_scifact.json        # BEIR SciFact (5k docs, 300 queries) metrics
│   │   ├── beir_scifact.md          # BEIR SciFact Markdown benchmark report
│   │   ├── stage1_retrieval_metrics.json
│   │   ├── stage1_retrieval_report.md
│   │   ├── reranker_bench.json
│   │   └── latest.json
│   └── run_latency_bench.py         # Concurrent load & P50/P95/P99 latency benchmark
├── data/
│   ├── corpus.jsonl                 # 120 Travel & Airlines demo documents
│   └── queries.jsonl                # 60 annotated queries (lexical, semantic, mixed)
├── docs/
│   ├── decisions.md                 # Architecture Decision Records (ADR) Registry
│   ├── ADR-001-hybrid-fusion-rrf.md # Decision Record: Hybrid RRF Fusion
│   ├── ADR-002-reranking-onnx-int8.md # Decision Record: ONNX INT8 & Dynamic Batching
│   ├── HARDWARE_BENCHMARK.md        # Hardware architecture and system sizing audit
│   └── FAILURE_MODES.md             # Formal catalog of 5 retrieval failure modes & mitigations
├── models/
│   └── reranker_onnx/               # Model configs and tokenizers (weights generated via make quantize)
├── scripts/
│   ├── chat.py                      # Interactive CLI terminal client
│   ├── download_beir_scifact.py     # BEIR SciFact dataset downloader & normalizer
│   ├── evaluate_beir_scifact.py     # Real-world 5k-doc / 300-query SciFact eval harness
│   ├── evaluate_retrieval.py        # Automated Stage 1 retrieval evaluation harness
│   ├── generate_benchmark_corpus.py # Deterministic technical corpus generator
│   ├── quantize_models.py           # ONNX export and INT8 quantization pipeline
│   └── benchmark_reranker.py        # 5-backend cross-encoder benchmarking suite
├── src/
│   └── tensor_rag/
│       ├── __init__.py
│       ├── api.py                   # Async FastAPI microservice with SSE & ThreadPool offloading
│       ├── config.py                # Pydantic v2 settings & hardware CPU core detection
│       ├── generator.py             # Streaming LLM generator with citation verification
│       ├── ingestion.py             # Dual-vector ingestion pipeline (UUIDv5 deterministic)
│       ├── reranker_onnx.py         # PyTorch & ONNX backends, CrossEncoderReranker
│       ├── retrieval.py             # HybridRetriever (Sync & Async Qdrant client)
│       ├── schemas.py               # Strict Pydantic v2 data contracts
│       ├── templates/
│       │   └── index.html           # Perplexity-inspired dark editorial web UI
│       └── ui.py                    # Web template loader
├── tests/
│   ├── test_api_stream.py           # Concurrency & SSE streaming tests
│   ├── test_coverage_extensions.py  # Edge-case and runtime state tests
│   ├── test_onnx_parity.py          # Numerical parity and rank correlation tests
│   ├── test_reranker.py             # Fast unit tests for cross-encoder reranking
│   └── test_retrieval.py            # Hybrid search unit & integration tests
├── docker-compose.yml               # Containerized deployment with Qdrant healthcheck
├── Dockerfile                       # Multi-stage slim CPU runtime build (non-root user, HEALTHCHECK, no dev/test files)
├── .dockerignore                    # Excludes .venv, tests, benchmarks, caches & *.onnx weights
├── CHANGELOG.md                     # Release history and v0.2.0 notes
├── CONTRIBUTING.md                  # Local setup, tests, lint, benchmarks & PR guide
├── Makefile                         # End-to-end lifecycle automation
├── pyproject.toml                   # Project metadata, dependencies, and strict Mypy rules
└── README.md
```

---

## 🛡️ Resilience & Failure Modes Analysis

A comprehensive failure modes catalog is maintained in [`docs/FAILURE_MODES.md`](docs/FAILURE_MODES.md), addressing:
1. **Inter-version temporal drift** (handling legacy vs modern API syntax via payload version filtering).
2. **Markdown/JSON tables split mid-chunk** (propagating schema headers across boundaries).
3. **Ultra-long queries (stacktraces)** (sanctuary candidate document text using `truncation="only_second"`).
4. **Logical negation on rare symbols** (mitigating MS MARCO lexical attention bias).
5. **Polysemic cross-domain acronyms** (domain partitioning and acronym expansion).

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
