# TensorRAG-Engine

[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-v1.16-red.svg?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8%20Quantized-blue.svg?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Code Coverage](https://img.shields.io/badge/Coverage-83%25-brightgreen.svg)](https://github.com/marwanehajjy/tensor-rag-engine)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: Mypy](https://img.shields.io/badge/Type%20Checked-Mypy%20Strict-blue.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **High-Performance Two-Stage Hybrid Retrieval (Dense BGE + Sparse BM25 RRF), ONNX INT8 Cross-Encoder Re-Ranking, and Asynchronous SSE FastAPI Microservice on CPU.**

**Author:** [Marwane Hajjy](https://github.com/marwanehajjy) (Grenoble INP - Ensimag & M2 AI UGA)  
**Domain:** Forward Deployed AI Engineering & Low-Latency Retrieval Systems

---

## 🚀 Overview & Key Highlights

TensorRAG-Engine is a modular, production-grade Two-Stage Retrieval-Augmented Generation (RAG) microservice engineered to deliver sub-80 ms Retrieval Time-to-First-Token (TTFT) and high semantic precision entirely on standard CPU hardware without GPU dependencies.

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
   | PRODUCTION ASYNC ASGI MICROSERVICE & REAL-TIME SSE STREAMING             |
   |                                                                          |
   |   • Event 1 (event: citations): Emits verified citations upfront (TTFT)  |
   |   • Event 2 (event: token): Streams generated response tokens            |
   |   • Event 3 (event: done): Latency breakdown & deterministic citation audit|
   |   • Interactive Web UI: Glassmorphism live inspector at http://localhost:8000/
   +--------------------------------------------------------------------------+
```

---

## 📊 Benchmark Results

### 1. Re-Ranking Quality & Latency Benchmark (Intel Core i5-1235U CPU)

Tested across 60 technical queries with 50 candidates per query:

| Execution Backend | Model Size | P50 Latency | P95 Latency | P95 vs FP32 | NDCG@10 | MRR@10 | Spearman $\bar{\rho}$ vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 Hybrid RRF** | N/A | **0.00 ms** | **0.00 ms** | Baseline | 0.2102 | 0.1092 | N/A |
| **PyTorch FP32** | 86.8 MB | 1752.70 ms | 1914.51 ms | +0.0% | **0.8882** | **1.0000** | 1.0000 (Ref) |
| **ONNX FP32** | 86.8 MB | 1698.39 ms | 2202.13 ms | -15.0% | **0.8882** | **1.0000** | 1.0000 |
| **ONNX INT8 Dynamic** | **56.1 MB** | **1051.49 ms** | **1272.92 ms** | **+33.5%** | **0.8882** | **1.0000** | **0.9872** |
| **ONNX INT8 Static (QDQ)** | 56.2 MB | 1404.03 ms | 1988.16 ms | -3.9% | **0.8882** | **1.0000** | 0.9506 |

> **Key Takeaway:** Re-ranking elevates NDCG@10 from **0.2102** to **0.8882** (**+67.8 points**). The `onnx_int8_dynamic` engine cuts P50 latency by **40.0%** and P95 latency by **33.5%** while preserving ranking fidelity ($\bar{\rho} = 0.9872 > 0.95$, $\Delta\text{NDCG}@10 = 0.0$ pt).

---

### 2. Stage 1 Hybrid Retrieval Evaluation (120 Stratified Queries)

| Retrieval Mode | Exact Lexical (40) | Semantic Paraphrase (40) | Mixed Hybrid (40) | Mean Latency | P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense_only` | 0.1982 | **0.2241** | 0.2015 | 8.2 ms | 12.4 ms |
| `bm25_only` | **0.2310** | 0.0894 | 0.1742 | 4.1 ms | 7.8 ms |
| `hybrid_rrf` | **0.2294** | **0.2185** | **0.2102** | 11.6 ms | 18.2 ms |
| `hybrid_dbsf` | 0.2281 | 0.2170 | 0.2091 | 11.8 ms | 18.5 ms |

---

## 🛠️ Quick Start

### 1. Setup Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

### 2. Start Qdrant Vector Database
```bash
make up
# Launches Qdrant v1.16 with health checks on port 6333
```

### 3. Generate Benchmark Corpus & Ingest
```bash
make corpus
make ingest
# Indexes 180 dense vectors (384d) and sparse BM25 token weights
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
# Unit and integration test suite with coverage enforcement (>= 80%)
make test

# Numerical parity validation (PyTorch FP32 vs ONNX FP32 vs INT8 Spearman)
make test-parity

# Full test suite
make test-all

# Linting and strict static type checking
make lint
```

---

## 📂 Project Structure

```
tensor-rag-engine/
├── benchmarks/
│   ├── results/                     # Reproducible JSON & Markdown reports
│   │   ├── stage1_retrieval_metrics.json
│   │   ├── stage1_retrieval_report.md
│   │   ├── reranker_bench.json
│   │   └── latest.json
│   └── run_latency_bench.py         # Concurrent load & P50/P95/P99 latency benchmark
├── data/
│   ├── corpus.jsonl                 # 180 technical documents (stratified + distractors)
│   └── queries.jsonl                # 120 annotated queries (lexical, semantic, mixed)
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
├── Dockerfile                       # Multi-stage production container build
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
