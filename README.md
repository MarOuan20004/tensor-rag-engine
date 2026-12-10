# TensorRAG-Engine

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-v1.16-red.svg?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8%20Quantized-blue.svg?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![CI](https://github.com/MarOuan20004/tensor-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/MarOuan20004/tensor-rag-engine/actions/workflows/ci.yml)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: Mypy](https://img.shields.io/badge/Type%20Checked-Mypy-blue.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **High-Performance Two-Stage Hybrid Retrieval (Dense BGE + Sparse BM25 RRF), ONNX INT8 Cross-Encoder Re-Ranking, and Asynchronous SSE FastAPI Microservice on CPU.**

**Author:** [Marwane Hajjy](https://github.com/MarOuan20004) (Grenoble INP - Ensimag & M2 AI UGA)  
**Domain:** Forward Deployed AI Engineering & Low-Latency Retrieval Systems

---

## 🚀 Overview & Key Highlights

TensorRAG-Engine is a modular two-stage retrieval and cross-encoder reranking microservice built to run entirely on standard CPU hardware without GPU dependencies. Under the unified `K=30` CPU benchmark on an Intel Core i5-1235U (`ort_intra_op_threads=6`), `onnx_int8_dynamic` achieves **626.25 ms P50 / 720.24 ms P95** SSE Retrieval TTFT — a **46.9% P95 latency reduction** compared to the PyTorch FP32 baseline (`1355.45 ms` P95) — see [Benchmark Results](#-benchmark-results).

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

All benchmarks below were executed on the same machine and date (`2026-12-07`) with a unified configuration:
- **Hardware:** `12th Gen Intel(R) Core(TM) i5-1235U` (`x86_64`, 12 logical cores, `ort_intra_op_threads=6`)
- **Software:** Python `3.12.3`, PyTorch `2.15.0+cu132`, Transformers `4.53.3`, ONNX Runtime `1.31.1`

### 1. End-to-End FastAPI SSE Latency & Concurrency (`benchmarks/results/latest.json`)

Measured across `200` queries (after `20` warm-up queries), `K=30` candidates $\rightarrow$ Top-`5`, concurrency = `10` (in-process FastAPI ASGI with in-memory fallback retriever and `deterministic_extractive` generation to isolate CPU reranking and SSE concurrency):

| Configuration | Rerank P50 | Rerank P95 | SSE TTFT P50 | SSE TTFT P95 | SSE TTFT P99 | TTFT P95 vs FP32 | Seq QPS | Conc-10 QPS | RSS RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_baseline_pytorch_fp32_sync` | 1233.65 ms | 1346.58 ms | 1243.35 ms | 1355.45 ms | 1378.04 ms | Ref (0.0%) | 0.80 | 0.76 | 1049.8 MB |
| `2_onnx_fp32` | 1168.83 ms | 1322.15 ms | 1178.73 ms | 1331.98 ms | 1448.37 ms | +1.7% | 0.85 | 1.04 | 1651.0 MB |
| `3_onnx_int8_async_batched` | **617.40 ms** | **710.58 ms** | **626.25 ms** | **720.24 ms** | **750.43 ms** | **+46.9%** | **1.56** | **1.66** | 1700.0 MB |

### 2. Cross-Encoder Backend Latency, Quality & FP32 Parity (`benchmarks/results/reranker_bench.json`)

Evaluated across `60` queries (+ `10` warm-up), `K=30` candidates $\rightarrow$ Top-`10`, `batch_size=16`, `max_length=256`, `length_sort=True`:

| Execution Backend | Model Size | P50 Latency | P95 Latency | P95 vs FP32 | NDCG@10 | MRR@10 | Spearman $\bar{\rho}$ vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 Hybrid RRF Baseline** | — | — | — | — | 0.2102 | 0.1092 | — |
| **PyTorch FP32** | 86.8 MB | 1077.45 ms | 1176.70 ms | +0.0% | 0.8780 | 1.0000 | 1.0000 (Ref) |
| **ONNX FP32** | 86.8 MB | 1115.08 ms | 1270.85 ms | -8.0% | 0.8780 | 1.0000 | 1.0000 |
| **ONNX INT8 Dynamic** | **56.1 MB** | **612.65 ms** | **688.97 ms** | **+41.5%** | **0.8814** | 1.0000 | **0.9675** |
| **ONNX INT8 Static (QDQ)** | 56.2 MB | 801.33 ms | 931.55 ms | +20.8% | 0.9255 | 1.0000 | 0.8578 |

> **Notes on Table 2:**
> - **Stage 1 baseline dashes (`—`):** Candidates are pre-constructed without cross-encoder inference, so rerank latency is not applicable.
> - **Synthetic candidate pool caveat:** Relevant documents are injected at deterministic initial ranks (5–24) across a small 120-document demo corpus to isolate reranker lifting and FP32-vs-INT8 parity. Saturated `MRR@10 = 1.0000` reflects this controlled pool rather than an open-domain IR benchmark (external BEIR SciFact evaluation is planned next).
> - **Static QDQ calibration domain shift:** `onnx_int8_static` was calibrated on technical queries while `data/corpus.jsonl` uses the Travel & Airlines domain, explaining why its Spearman fidelity drops to `0.8578` while `onnx_int8_dynamic` maintains `0.9675 > 0.95`.

### 3. Stage 1 Hybrid Retrieval Evaluation (`benchmarks/results/stage1_retrieval_metrics.json`)

Evaluated against a live Docker `qdrant/qdrant:v1.16.0` server (`120` Travel & Airlines documents, `60` stratified queries):

| Retrieval Mode | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Exact Lexical (20) | Semantic Paraphrase (20) | Mixed Hybrid (20) | Mean Latency | P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.9778 | 1.0000 | 0.8528 | 0.8846 | 1.0000 | 0.9201 | 0.7339 | 9.45 ms | 15.06 ms |
| `bm25` | 0.9333 | 0.9778 | 0.8661 | 0.8799 | 1.0000 | 0.8110 | **0.8287** | **1.46 ms** | **1.86 ms** |
| `hybrid_rrf` | 0.9778 | 1.0000 | 0.8639 | 0.8935 | 1.0000 | 0.9028 | 0.7778 | 10.11 ms | 15.70 ms |
| `hybrid_dbsf` | **0.9833** | **1.0000** | **0.8694** | **0.8943** | 1.0000 | **0.9298** | 0.7532 | 8.57 ms | 9.31 ms |

> **Note on Table 3:** On this small 120-document demo corpus, `hybrid_rrf` (`0.8935`) and `hybrid_dbsf` (`0.8943`) outperform both `dense` (`0.8846`) and `bm25` (`0.8799`) overall while preserving `1.0000` Recall@10. On the `Mixed Hybrid` slice, `bm25` still leads (`0.8287`) because queries explicitly name airline entities and regulatory codes (e.g., `EU261-COMPENSATION-600`). Scaling to larger open-domain benchmarks is tracked for Week 2.

---

## 🛠️ Quick Start

### 0. Prerequisites & Environment Configuration
> **Important for fresh clones:** Binary `*.onnx` weights are excluded by `.gitignore`. You must run `make quantize` (step 4) before `make serve` to download `cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face and export ONNX FP32/INT8 weights locally (otherwise the server falls back to `pytorch_fp32` or the built-in lexical fallback).
>
> To enable optional LLM generation (e.g. Ollama `qwen2.5:1.5b-instruct`), copy `.env.example` to `.env` and set `TENSOR_RAG_LLM_PROVIDER=openai_compatible`.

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

# Linting and static type checking
make lint
```

---

## 📂 Project Structure

```
tensor-rag-engine/
├── assets/
│   ├── demo.mp4                     # 56s live streaming demo (Ryanair & EasyJet queries)
│   └── ui-screenshot.png            # Live web UI screenshot with citations & telemetry
├── benchmarks/
│   ├── results/                     # Reproducible JSON & Markdown reports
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
│       └── ui.py                    # Dark-glassmorphism web chat interface
├── tests/
│   ├── test_api_stream.py           # Concurrency & SSE streaming tests
│   ├── test_coverage_extensions.py  # Edge-case and runtime state tests
│   ├── test_onnx_parity.py          # Numerical parity and rank correlation tests
│   ├── test_reranker.py             # Fast unit tests for cross-encoder reranking
│   └── test_retrieval.py            # Hybrid search unit & integration tests
├── docker-compose.yml               # Containerized deployment for Qdrant and FastAPI
├── Dockerfile                       # Single-stage dev/demo container build (hardening planned)
├── Makefile                         # End-to-end lifecycle automation
├── pyproject.toml                   # Project metadata, dependencies, and lint rules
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
