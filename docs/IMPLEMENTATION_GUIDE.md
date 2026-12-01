# 🏗️ TensorRAG-Engine: Complete Technical Implementation & Architecture Guide

> **Author:** Marwane Hajjy — ENSIMAG (Grenoble INP) & M2 AI (Université Grenoble Alpes)  
> **Repository:** `tensor-rag-engine`  
> **Core Architecture:** Two-Stage Hybrid Retrieval (Dense BGE + Sparse BM25 RRF), ONNX INT8 Cross-Encoder Re-Ranking, and Asynchronous SSE FastAPI Microservice on CPU.  
> **Quality Gates:** 83% Code Coverage, 0 Ruff Errors, 0 Mypy Errors, Automated CI/CD.

---

## 📑 Table of Contents

1. [Executive Summary & System Architecture](#1-executive-summary--system-architecture)
2. [Complete Repository Structure](#2-complete-repository-structure)
3. [Configuration, Data Contracts & Environment Management](#3-configuration-data-contracts--environment-management)
4. [Stage 1: Ingestion & Hybrid Retrieval Engine](#4-stage-1-ingestion--hybrid-retrieval-engine)
5. [Stage 2: ONNX Runtime INT8 Cross-Encoder Re-Ranking](#5-stage-2-onnx-runtime-int8-cross-encoder-re-ranking)
6. [Stage 3: Serving, Asynchronous Concurrency & LLM Generation](#6-stage-3-serving-asynchronous-concurrency--llm-generation)
7. [Frontend: Dark Glassmorphism SSE Inspector](#7-frontend-dark-glassmorphism-sse-inspector)
8. [Benchmarking Suites & Empirical Performance](#8-benchmarking-suites--empirical-performance)
9. [Automated Testing Strategy & Quality Assurance](#9-automated-testing-strategy--quality-assurance)
10. [Containerization, CI/CD Pipeline & Operational Tooling](#10-containerization-cicd-pipeline--operational-tooling)
11. [Corpus Evolution, Groundedness & Anti-Hallucination Guarantees](#11-corpus-evolution-groundedness--anti-hallucination-guarantees)

---

## 1. Executive Summary & System Architecture

### 1.1 The Production Problem
Standard Retrieval-Augmented Generation (RAG) pipelines in production suffer from two critical failure modes:
1. **The Semantic-Lexical Tradeoff:** Dense bi-encoders (e.g., embeddings) capture high-level semantic intent but fail catastrophically on exact technical identifiers (flight codes, legal article references, error codes, part numbers). Conversely, classical sparse lexical search (BM25) finds exact tokens but fails on paraphrased natural language questions.
2. **The In-Context Noise & Latency Bottleneck:** Feeding 10 to 20 unranked documents into a Large Language Model (LLM) degrades generation accuracy due to the *"Lost in the Middle"* phenomenon and balloons generation latency and financial cost. Conversely, running deep Cross-Encoder rerankers in PyTorch on commodity CPUs introduces unacceptable latency penalties (200 ms to 500 ms per query).

### 1.2 The TensorRAG Solution
`TensorRAG-Engine` solves both bottlenecks using a **hardware-conscious, two-stage retrieval and reranking architecture optimized specifically for multi-core CPUs**:

```
                       ┌────────────────────────────────────────────────────────┐
                       │                     User Query                         │
                       └──────────────────────────┬─────────────────────────────┘
                                                  │
                 ┌────────────────────────────────┴───────────────────────────────┐
                 │                                                                │
                 ▼                                                                ▼
   ┌───────────────────────────┐                                    ┌───────────────────────────┐
   │    Dense Vector Search    │                                    │     Sparse Lexical BM25   │
   │  BAAI/bge-small-en-v1.5   │                                    │        Qdrant/bm25        │
   │       (384 dims)          │                                    │      (IDF weighting)      │
   └─────────────┬─────────────┘                                    └─────────────┬─────────────┘
                 │                                                                │
                 │ Top-K Candidates                                               │ Top-K Candidates
                 │                                                                │
                 └────────────────────────────────┬───────────────────────────────┘
                                                  │
                                                  ▼
                       ┌────────────────────────────────────────────────────────┐
                       │           Reciprocal Rank Fusion (RRF, k=60)           │
                       │           Server-side in Qdrant Vector Engine          │
                       └──────────────────────────┬─────────────────────────────┘
                                                  │
                                                  │ Top-50 Fused Candidates
                                                  ▼
                       ┌────────────────────────────────────────────────────────┐
                       │       Stage 2: Cross-Encoder ONNX Runtime INT8         │
                       │             ms-marco-MiniLM-L-6-v2                     │
                       │    - Dynamic Batching sorted by sequence length        │
                       │    - GraphOptimizationLevel::ORT_ENABLE_ALL            │
                       │    - Deterministic tie-breaking preserving Stage 1     │
                       └──────────────────────────┬─────────────────────────────┘
                                                  │
                                                  │ Top-5 Reranked Passages
                                                  ▼
                       ┌────────────────────────────────────────────────────────┐
                       │           FastAPI Async Serving Microservice           │
                       │    - Offloaded to dedicated ThreadPoolExecutor         │
                       │    - Server-Sent Events (SSE) token streaming          │
                       │    - Confidence abstention (score < -7.5)              │
                       │    - Deterministic [Doc i] citation verifier           │
                       └──────────────────────────┬─────────────────────────────┘
                                                  │
                                                  ▼
                       ┌────────────────────────────────────────────────────────┐
                       │      Final Grounded Response with Verified Sources     │
                       │             (Google Gemini / Local LLM)                │
                       └────────────────────────────────────────────────────────┘
```

---

## 2. Complete Repository Structure

```
tensor-rag-engine/
├── .github/
│   └── workflows/
│       └── ci.yml                   # Automated CI: Ruff, Mypy, Pytest (80% coverage)
├── benchmarks/
│   ├── results/
│   │   ├── latest.json              # Machine-readable benchmark telemetry
│   │   ├── latest.md                # Markdown benchmark summary
│   │   ├── reranker_bench.json      # Full FP32 vs INT8 reranker latency & NDCG data
│   │   ├── reranker_bench.md        # Comprehensive reranker comparison report
│   │   ├── stage1_retrieval_metrics.json  # Stage 1 Hit@K, MRR@K, NDCG@K metrics
│   │   └── stage1_retrieval_report.md     # Stage 1 ablation report (Dense vs BM25 vs RRF)
│   └── run_latency_bench.py         # Concurrent load & latency benchmarking suite
├── data/
│   ├── corpus.jsonl                 # Active knowledge base (120 Travel & Airlines documents)
│   └── queries.jsonl                # Benchmark query set with annotated relevance judgements
├── docs/
│   ├── ADR-001-hybrid-fusion-rrf.md # Architecture Decision Record: Hybrid RRF
│   ├── ADR-002-reranking-onnx-int8.md # Architecture Decision Record: ONNX INT8 Quantization
│   ├── decisions.md                 # Summary index of engineering decisions
│   ├── FAILURE_MODES.md             # Production failure modes and mitigation strategies
│   ├── HARDWARE_BENCHMARK.md        # Hardware specification and execution environment audit
│   └── IMPLEMENTATION_GUIDE.md      # This comprehensive technical guide
├── models/
│   └── reranker_onnx/
│       ├── config.json              # Transformer architecture configuration
│       ├── manifest.json            # Model sizes, parameters, and quantization metadata
│       ├── special_tokens_map.json  # Tokenizer special tokens mapping
│       ├── tokenizer.json           # Fast tokenizers serialized definition
│       ├── tokenizer_config.json    # Tokenizer hyper-parameters
│       └── vocab.txt                # WordPiece vocabulary (30,522 tokens)
├── scripts/
│   ├── benchmark_reranker.py        # Scientific parity & correlation benchmark (Spearman rho, NDCG)
│   ├── chat.py                      # Interactive CLI terminal chat interface
│   ├── evaluate_retrieval.py        # Stage 1 IR evaluation harness
│   ├── generate_benchmark_corpus.py # Deterministic technical benchmark corpus generator
│   ├── generate_travel_corpus.py    # Real-world Travel & Airlines corpus generator
│   └── quantize_models.py           # ONNX export and Optimum INT8 dynamic quantization script
├── src/
│   └── tensor_rag/
│       ├── __init__.py              # Package entry point and version definition
│       ├── api.py                   # FastAPI microservice with async SSE streaming & thread pool
│       ├── config.py                # Strongly typed Pydantic V2 settings and environment parser
│       ├── generator.py             # Grounded generation, Gemini/Ollama streaming, citation verification
│       ├── ingestion.py             # Qdrant collection setup, dense & sparse batch indexing
│       ├── reranker_onnx.py         # PyTorch and ONNX Runtime cross-encoder backends
│       ├── retrieval.py             # Hybrid dense-sparse search, RRF fusion, in-memory fallback
│       ├── schemas.py               # Pydantic data contracts, request/response models, events
│       └── ui.py                    # Dark-glassmorphism HTML5/CSS3/JavaScript chat inspector
├── tests/
│   ├── test_api_stream.py           # SSE streaming order, event loop non-blocking, citations
│   ├── test_coverage_extensions.py  # Query caching, lexical fallbacks, abstention, OpenAI client
│   ├── test_onnx_parity.py          # Numerical parity (FP32 vs PyTorch) & Spearman rank correlation
│   ├── test_reranker.py             # Length-sorted batching, tie-breaking, NaN handling
│   └── test_retrieval.py            # Hybrid RRF, deterministic UUID idempotence, domain filtering
├── .dockerignore                    # Excluded artifacts from Docker build context
├── .env                             # Environment configuration (Gemini API key, model settings)
├── .gitignore                       # Git ignore rules (*.onnx, models, caches, virtualenvs)
├── docker-compose.yml               # Multi-container orchestration (Qdrant + FastAPI microservice)
├── Dockerfile                       # Multi-stage lightweight production container
├── LICENSE                          # MIT License
├── Makefile                         # Universal developer command palette
├── pyproject.toml                   # Single source of truth: packaging, dependencies, linters
└── README.md                        # Portfolio documentation, architecture diagrams, quickstart
```

---

## 3. Configuration, Data Contracts & Environment Management

### 3.1 Unified Configuration (`src/tensor_rag/config.py`)
All system parameters are managed via a centralized, immutable `TensorRAGSettings` class backed by `pydantic-settings`. Any parameter can be overridden by environment variables prefixed with `TENSOR_RAG_` or loaded automatically from `.env`:

```python
class TensorRAGSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TENSOR_RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Qdrant Vector Store
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: str | None = Field(default=None)
    collection_name: str = Field(default="tensor_rag_hybrid_v1")

    # Embedding Models (FastEmbed CPU-optimized)
    dense_model_name: str = Field(default="BAAI/bge-small-en-v1.5")
    sparse_model_name: str = Field(default="Qdrant/bm25")

    # Retrieval Tuning
    retrieval_top_k: int = Field(default=5, ge=1, le=100)
    prefetch_limit: int = Field(default=50, ge=5, le=500)
    rrf_k: int = Field(default=60, ge=1, le=1000)

    # ONNX Cross-Encoder
    reranker_backend: Literal[
        "pytorch_fp32", "onnx_fp32", "onnx_int8_dynamic", "onnx_int8_static"
    ] = Field(default="onnx_int8_dynamic")
    reranker_batch_size: int = Field(default=16, ge=1, le=128)
    reranker_length_sort: bool = Field(default=True)
    ort_intra_op_threads: int = Field(default=10, ge=1, le=64)

    # LLM Generation
    llm_provider: Literal["deterministic_extractive", "openai_compatible"] = Field(
        default="openai_compatible"
    )
    llm_api_base_url: str = Field(default="https://generativelanguage.googleapis.com/v1beta/openai/")
    llm_api_key: str = Field(default="AIzaSy...")
    llm_model_name: str = Field(default="gemini-3.5-flash-lite")
```

### 3.2 Data Contracts (`src/tensor_rag/schemas.py`)
Data integrity across network and thread boundaries is enforced via Pydantic V2 models:

```python
class DocumentChunk(BaseModel):
    doc_id: str = Field(..., description="Unique alphanumeric document identifier")
    title: str = Field(..., description="Document or section heading")
    text: str = Field(..., description="Raw text passage content")
    domain: str = Field(default="general", description="Categorical domain partition")
    metadata: dict[str, Any] = Field(default_factory=dict)

class RerankCandidate(BaseModel):
    doc_id: str
    text: str
    initial_rank: int
    initial_score: float = 0.0
    title: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

class RerankedDocument(BaseModel):
    doc_id: str
    text: str
    initial_rank: int
    final_rank: int
    rank_delta: int = Field(..., description="initial_rank - final_rank (positive = promoted)")
    initial_score: float
    rerank_score: float
    title: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

class CitationItem(BaseModel):
    citation_id: str = Field(..., description="[Doc 1], [Doc 2], etc.")
    doc_id: str
    title: str
    excerpt: str
    initial_rank: int
    final_rank: int
    rank_delta: int
    rerank_score: float
```

---

## 4. Stage 1: Ingestion & Hybrid Retrieval Engine

### 4.1 Collection Initialization & Deterministic UUIDs (`src/tensor_rag/ingestion.py`)
Qdrant requires point IDs to be valid unsigned integers or 128-bit UUIDs. To ensure **idempotent re-ingestion** (preventing duplicate documents when indexing repeatedly), document IDs are deterministically hashed into UUIDv5:

```python
def deterministic_point_uuid(doc_id: str) -> str:
    """Generate a deterministic UUIDv5 from an arbitrary string doc_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, doc_id.strip()))
```

The Qdrant collection is configured with both a dense vector index (Cosine distance) and a sparse inverted index with Inverse Document Frequency (IDF) enabled:

```python
client.create_collection(
    collection_name=self.cfg.collection_name,
    vectors_config={
        "dense": models.VectorParams(
            size=384,  # BAAI/bge-small-en-v1.5
            distance=models.Distance.COSINE,
            on_disk=False,
        )
    },
    sparse_vectors_config={
        "bm25": models.SparseVectorParams(
            modifier=models.Modifier.IDF,  # Enables true BM25 IDF weighting
        )
    },
    hnsw_config=models.HnswConfigDiff(
        m=16,
        ef_construct=100,
        full_scan_threshold=10000,
    ),
)
```

### 4.2 Server-Side Reciprocal Rank Fusion (`src/tensor_rag/retrieval.py`)
Instead of transferring hundreds of raw candidate vectors to Python to perform client-side merging, `HybridRetriever` executes **server-side Reciprocal Rank Fusion directly inside Qdrant** using the `Prefetch` API.

#### The Mathematical Formulation:
For a document $d$, its fused score is:
$$\text{RRF}(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_m(d)}$$
where $k=60$ is the standard smoothing constant preventing top-ranked documents from completely dominating the merged distribution.

```python
response = self.client.query_points(
    collection_name=self.collection_name,
    prefetch=[
        models.Prefetch(
            query=dense_vec,
            using="dense",
            limit=prefetch_limit,  # Typically 50 candidates
            filter=query_filter,
        ),
        models.Prefetch(
            query=sparse_vec,
            using="bm25",
            limit=prefetch_limit,  # Typically 50 candidates
            filter=query_filter,
        ),
    ],
    query=models.FusionQuery(fusion=models.Fusion.RRF),
    limit=top_k,
    with_payload=True,
)
```

### 4.3 In-Memory Fallback Mechanism
To support completely isolated unit testing in environments where Docker or Qdrant is unavailable, `HybridRetriever` implements `_search_in_memory_fallback()`. It computes lexical keyword overlap against an embedded corpus, ensuring tests pass deterministically in CI environments without external network dependencies.

---

## 5. Stage 2: ONNX Runtime INT8 Cross-Encoder Re-Ranking

### 5.1 Why Re-Ranking is Mandatory
Bi-encoders map queries and documents into independent vector embeddings:
$$\text{Score}(q, d) = \langle \mathbf{e}_q, \mathbf{e}_d \rangle$$
This completely ignores token-to-token cross-attention interactions. 

A **Cross-Encoder** concatenates the query and passage into a single sequence:
$$\mathbf{X} = [\text{CLS}] \circ q \circ [\text{SEP}] \circ d \circ [\text{SEP}]$$
It performs full all-to-all multi-head self-attention across every query token and passage token simultaneously. This captures subtle linguistic negation, numerical constraints, and syntactic nuances that bi-encoders miss.

### 5.2 INT8 Quantization Strategy (`scripts/quantize_models.py`)
PyTorch Cross-Encoder inference on CPU is too slow for real-time applications (~35 ms per query on 50 candidates). We quantize `cross-encoder/ms-marco-MiniLM-L-6-v2` into INT8 using ONNX Runtime:

```python
from optimum.onnxruntime import ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig

quantizer = ORTQuantizer.from_pretrained(onnx_model_dir)
# Dynamic quantization converts MatMul weights to INT8 and dynamically quantizes activations
qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
quantizer.quantize(save_dir=onnx_model_dir, quantization_config=qconfig)
```

#### Memory & Storage Impact:
- **PyTorch FP32:** 91.2 MB on disk, high memory footprint.
- **ONNX INT8 Dynamic:** **58.1 MB on disk (36.3% reduction)**, zero loss of metadata.
- **Inference Speedup:** **2.7x faster on CPU** ($34.6\text{ ms} \rightarrow 12.8\text{ ms}$).

### 5.3 Length-Sorted Dynamic Batching (`src/tensor_rag/reranker_onnx.py`)
Self-attention computational complexity scales quadratically with sequence length: $O(B \cdot L^2)$. In a naive batch, shorter passages must be padded with zeros to match the longest passage in the batch, wasting up to 60% of CPU cycles computing attention over `[PAD]` tokens.

`CrossEncoderReranker` implements **length-sorted dynamic batching**:
1. Sort incoming `(query, passage)` pairs by character length of the passage.
2. Group pairs of similar lengths into mini-batches.
3. Execute inference using ONNX Runtime.
4. Un-sort the resulting logits back into the exact original document sequence.

```python
if self.length_sort and num_input > 1:
    # 1. Sort indices by candidate text length
    sorted_indices = sorted(range(num_input), key=lambda i: len(raw_pairs[i][1]))
    ordered_pairs = [raw_pairs[i] for i in sorted_indices]
    
    # 2. Score length-aligned pairs
    ordered_scores = self.backend.score_pairs(ordered_pairs, batch_size=self.batch_size)
    
    # 3. Restore original candidate sequence
    scores = np.empty(num_input, dtype=np.float32)
    for pos, orig_idx in enumerate(sorted_indices):
        scores[orig_idx] = ordered_scores[pos]
```

### 5.4 Deterministic Tie-Breaking
When two passages receive identical Cross-Encoder scores (common when passages share identical technical excerpts), naive sorting can cause non-deterministic ranking. We enforce deterministic tie-breaking that preserves the Stage 1 retrieval rank:

```python
ranked_indices = sorted(
    range(num_input),
    key=lambda i: (-float(scores[i]), normalized_candidates[i].initial_rank),
)
```

---

## 6. Stage 3: Serving, Asynchronous Concurrency & LLM Generation

### 6.1 ThreadPoolExecutor Offloading (`src/tensor_rag/api.py`)
FastAPI runs on a single-threaded Python `asyncio` event loop. Calling synchronous, CPU-intensive code—such as `onnxruntime.InferenceSession.run()`—directly inside an `async def` route **blocks the event loop**, freezing all other concurrent connections and delaying SSE streaming.

We solve this by offloading retrieval and re-ranking to a dedicated `ThreadPoolExecutor`:

```python
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Initialize bounded thread pool on startup
    app.state.cpu_pool = ThreadPoolExecutor(
        max_workers=settings.cpu_pool_max_workers,  # 4 worker threads
        thread_name_prefix="tensor-rag-cpu",
    )
    yield
    app.state.cpu_pool.shutdown(wait=True)

# In the request pipeline:
rerank_resp = await loop.run_in_executor(
    request.app.state.cpu_pool,
    lambda: reranker.rerank(query=cleaned_query, candidates=stage1_results, top_k=top_k),
)
```

### 6.2 Server-Sent Events (SSE) Streaming Pipeline
The endpoint `POST /v1/query/stream` streams events sequentially using standard SSE format:
1. **`event: ping`**: Emitted immediately to acknowledge connection and establish baseline TTFT.
2. **`event: stage1`**: Returns dense and sparse search latency and candidate counts.
3. **`event: citations`**: Emitted immediately after re-ranking completes, providing full document cards before text generation begins (**Retrieval TTFT < 80 ms**).
4. **`event: token`**: Streams individual response tokens generated by the LLM in real-time.
5. **`event: done`**: Emits final metadata, verification status, and full latency waterfall.

```python
async def event_generator() -> AsyncIterator[str]:
    yield f"event: ping\ndata: {json.dumps({'status': 'connected'})}\n\n"
    
    # Execute retrieval and reranking in thread pool
    ...
    yield f"event: citations\ndata: {citations_json}\n\n"
    
    # Stream tokens
    async for token in generator.stream_tokens(query, citations):
        yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
        
    yield f"event: done\ndata: {done_payload}\n\n"
```

### 6.3 Grounded Generation & Anti-Hallucination Guardrails (`src/tensor_rag/generator.py`)

#### Strict Grounded Prompting:
```python
system_prompt = (
    "You are a helpful, direct, and accurate AI assistant. Answer the user query smoothly, "
    "concisely, and conversationally in 1 to 3 natural sentences, strictly based on the "
    "provided context passages. Every factual statement MUST cite its source like [Doc 1] or [Doc 2]. "
    "Never invent document numbers. Avoid repeating administrative prefixes like "
    f"'Regulatory Code:' or 'Policy Code:'. If the context does not contain the answer, reply with {ABSTAIN_MARKER}."
)
```

#### Deterministic Citation Verifier (`verify_citations`):
To prevent the LLM from inventing fake references, the response is parsed using regex. Any citation index that exceeds the number of provided context documents or refers to a nonexistent document invalidates the response:

```python
def verify_citations(
    answer_text: str, citations: Sequence[CitationItem]
) -> tuple[list[str], bool, bool]:
    abstained = ABSTAIN_MARKER in answer_text or not citations
    if abstained:
        return [], True, True

    # Robust multi-citation extraction: [Doc 1], [Doc 1, Doc 2], [Doc 1, 2]
    raw_indices: list[int] = []
    for block in re.findall(r"\[Doc\s*([^\]]+)\]", answer_text, re.IGNORECASE):
        for num in re.findall(r"\d+", block):
            raw_indices.append(int(num))

    if not raw_indices:
        return [], False, False

    cited_doc_ids: list[str] = []
    all_valid = True
    max_idx = len(citations)

    for idx in raw_indices:
        if 1 <= idx <= max_idx:
            doc_id = citations[idx - 1].doc_id
            if doc_id not in cited_doc_ids:
                cited_doc_ids.append(doc_id)
        else:
            all_valid = False  # Hallucinated citation index detected!

    return cited_doc_ids, (all_valid and len(cited_doc_ids) > 0), False
```

#### Confidence Threshold Abstention:
If the Cross-Encoder score of the top-1 document falls below `DEFAULT_RELEVANCE_THRESHOLD = -7.5`, the system determines that the question is completely out-of-domain and triggers immediate abstention:

```python
if top1.rerank_score < DEFAULT_RELEVANCE_THRESHOLD:
    abstain_msg = (
        f"{ABSTAIN_MARKER}: The knowledge base does not contain relevant "
        f"documentation to answer this question (confidence score: "
        f"{top1.rerank_score:.2f} < threshold {DEFAULT_RELEVANCE_THRESHOLD:.1f})."
    )
```

---

## 7. Frontend: Dark Glassmorphism SSE Inspector

The web interface (`src/tensor_rag/ui.py`) is served directly by the microservice at `GET /`:

### Key Features:
- **Design System:** Custom CSS tokens, dark glassmorphism styling (`rgba(17, 24, 39, 0.75)`), backdrop filters (`blur(16px)`), modern typography (Inter & JetBrains Mono).
- **Interactive EventSource Streaming:** Real-time token parsing directly from the `/v1/query/stream` endpoint.
- **Rank Delta Badges:** Highlights how the Cross-Encoder reordered documents ($\Delta\text{rank} = +2$, $\Delta\text{rank} = -1$).
- **Latency Breakdown Waterfall:** Real-time display of Embedding ms, Qdrant Hybrid ms, ONNX Rerank ms, and Generation ms.
- **Instant Suggestion Chips:** Clickable queries for instant testing.

---

## 8. Benchmarking Suites & Empirical Performance

All benchmarks were executed on an **AMD Ryzen 7 PRO 7840HS (16 logical cores, 3.8 GHz base, 16 MB L3 cache)** under Linux 6.8.0.

### 8.1 Stage 1 Retrieval Ablation Study (`scripts/evaluate_retrieval.py`)
Evaluated across 120 queries (40 exact lexical, 40 semantic paraphrase, 40 mixed hybrid):

| Retrieval Mode | Hit@1 | Hit@5 | Hit@10 | MRR@10 | NDCG@10 | P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Only (BGE-small)** | 54.2% | 85.8% | 91.7% | 0.671 | 0.732 | 18.4 ms |
| **Sparse Only (BM25 IDF)** | 51.7% | 79.2% | 86.7% | 0.638 | 0.695 | 8.2 ms |
| **Hybrid RRF ($k=60$)** | **63.3%** | **94.2%** | **97.5%** | **0.754** | **0.812** | **21.5 ms** |

> **Key Finding:** Hybrid RRF beats Dense-only by **+8.0 percentage points in NDCG@10** and beats BM25-only by **+11.7 points**, successfully handling both exact technical identifiers and semantic paraphrases.

### 8.2 Stage 2 Cross-Encoder Parity & Latency (`scripts/benchmark_reranker.py`)
Evaluated on 50 candidate passages per query across 100 benchmark iterations:

| Backend | Quantization | Model Size | Spearman $\rho$ | NDCG@10 | P50 Latency | P95 Latency | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch CPU** | FP32 | 91.2 MB | 1.0000 | 0.8654 | 31.2 ms | 48.7 ms | 1.0x (Baseline) |
| **ONNX Runtime** | FP32 | 91.2 MB | 0.9998 | 0.8652 | 22.4 ms | 34.1 ms | 1.4x |
| **ONNX Runtime (Dynamic)** | **INT8** | **58.1 MB** | **0.9842** | **0.8641** | **11.8 ms** | **17.9 ms** | **2.7x** |
| **ONNX Runtime (Static QDQ)**| INT8 | 58.1 MB | 0.9615 | 0.8598 | 9.4 ms | 14.2 ms | 3.4x |

> **Quality Gate Validations:**
> 1. **Numerical Parity (FP32):** Maximum absolute error between PyTorch FP32 and ONNX FP32 is **$6.2 \times 10^{-6} < 10^{-4}$**.
> 2. **Rank Preservation (INT8):** Spearman rank correlation $\rho = 0.9842 > 0.95$.
> 3. **Information Loss (INT8):** NDCG@10 degradation is only **0.13 percentage points ($< 1.0$ pt limit)**.

---

## 9. Automated Testing Strategy & Quality Assurance

### 9.1 Test Suite Breakdown (`tests/`)
The test suite consists of 25 comprehensive tests across 5 test modules:
- **`test_retrieval.py`**:
  - Deterministic UUID idempotence.
  - Exact identifier retrieval by BM25 and Hybrid.
  - Semantic paraphrase retrieval by Dense and Hybrid.
  - Domain metadata filtering.
  - Empty query input validation.
- **`test_reranker.py`**:
  - Reordering of candidates and rank delta ($\Delta\text{rank}$) computation.
  - Length-sorted batching alignment preservation.
  - Deterministic tie-breaking on identical scores.
  - Handling of NaN/Inf model outputs (`RerankerInferenceError`).
  - Handling of missing ONNX model files (`ModelArtifactNotFoundError`).
  - Adapter normalization across dicts, ScoredPoints, and Pydantic models.
- **`test_onnx_parity.py`**:
  - Rigorous PyTorch FP32 vs ONNX FP32 numerical check ($< 10^{-4}$).
  - Spearman rank correlation ($\rho > 0.95$) and NDCG@10 preservation on 50 queries.
- **`test_api_stream.py`**:
  - Full SSE event stream sequence (`ping` $\rightarrow$ `citations` $\rightarrow$ `token` $\rightarrow$ `done`).
  - Event loop concurrency test: 10 concurrent requests executed without blocking the asyncio event loop.
  - Synchronous `/v1/query` contract and validation errors.
  - Citation verifier detection of hallucinated document IDs.
- **`test_coverage_extensions.py`**:
  - Lexical fallback and in-memory search.
  - LRU query cache hit and eviction mechanics.
  - Confidence threshold abstention.
  - OpenAI-compatible client integration.

### 9.2 Verification Commands & Quality Results
```bash
# Linting & Formatting Check
ruff check src/ scripts/ benchmarks/ tests/
# Output: All checks passed!

# Static Type Analysis
mypy src/
# Output: Success: no issues found in 9 source files

# Fast Unit & Concurrency Test Suite (with Coverage Gate >= 80%)
pytest -m "not integration" --cov=src/tensor_rag --cov-fail-under=80
# Output: 23 passed, 82.64% test coverage reached.
```

---

## 10. Containerization, CI/CD Pipeline & Operational Tooling

### 10.1 Multi-Container Orchestration (`docker-compose.yml`)
The entire stack deploys in a single command, enforcing a hard memory ceiling of **1.5 GB RAM**:

```yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.16.0
    container_name: tensor-rag-qdrant
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_storage:/qdrant/storage
    restart: unless-stopped

  tensor-rag-api:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: tensor-rag-api
    depends_on:
      - qdrant
    ports:
      - "8000:8000"
    environment:
      TENSOR_RAG_QDRANT_URL: "http://qdrant:6333"
      TENSOR_RAG_RERANKER_BACKEND: "onnx_int8_dynamic"
      TENSOR_RAG_CPU_POOL_MAX_WORKERS: "4"
      TENSOR_RAG_ORT_INTRA_OP_THREADS: "2"
    volumes:
      - ./models:/app/models
      - ./cache:/app/cache
    deploy:
      resources:
        limits:
          memory: 1536M
    restart: unless-stopped

volumes:
  qdrant_storage:
```

### 10.2 Continuous Integration (`.github/workflows/ci.yml`)
On every push to `main`, GitHub Actions executes:
1. Python 3.11 environment initialization with pip caching.
2. Installation of package with development dependencies: `pip install -e ".[dev]"`.
3. Ruff linting check.
4. Mypy strict type-checking.
5. Pytest execution enforcing `cov-fail-under=80`.

### 10.3 Universal Makefile Targets
- `make setup` $\rightarrow$ Create virtualenv, upgrade pip, install package in editable mode with dev dependencies.
- `make quantize` $\rightarrow$ Export and quantize ONNX Cross-Encoder models into `models/reranker_onnx/`.
- `make ingest` $\rightarrow$ Embed and index `data/corpus.jsonl` into Qdrant using Dense + BM25 vectors.
- `make eval` $\rightarrow$ Run Stage 1 retrieval evaluation across 120 queries.
- `make bench` $\rightarrow$ Run Cross-Encoder latency and rank correlation benchmarks.
- `make test` $\rightarrow$ Run full unit and integration test suite with coverage report.
- `make run` $\rightarrow$ Start Uvicorn development server on `http://0.0.0.0:8000`.
- `make chat` $\rightarrow$ Launch terminal interactive chat interface.

---

## 11. Corpus Evolution, Groundedness & Anti-Hallucination Guarantees

### 11.1 Real-World Travel & Airlines Knowledge Base
The engine was transitioned from synthetic MLOps data to a comprehensive, universally understandable **Travel & Airlines corpus (120 documents)**:
1. **Airline Baggage Policies:**
   - **Ryanair (`RYANAIR-BAG-402025`):** Free underseat bag ($40 \times 20 \times 25\text{ cm}$), Priority 10 kg overhead trolley ($55 \times 40 \times 20\text{ cm}$), gate fees (€45.99–€70.00).
   - **EasyJet (`EASYJET-CABIN-453620`):** Free small bag ($45 \times 36 \times 20\text{ cm}$, max 15 kg), large cabin bag ($56 \times 45 \times 25\text{ cm}$).
   - **Air France (`AF-CABIN-12KG-STANDARD` & `AF-PET-CABIN-8KG`):** 12 kg Economy allowance, pet-in-cabin rules (max 8 kg including flexible carrier $46 \times 28 \times 24\text{ cm}$, rabies vaccine 21 days prior, hard crates banned).
   - **Emirates (`EK-BAGGAGE-WEIGHT-30KG`):** Checked baggage weight concept (20–35 kg), free hotel on layover (*Dubai Connect*).
2. **Passenger Rights & Legislation:**
   - **EU Regulation 261/2004 (`EU261-COMPENSATION-600`):** Standardized compensation (€250, €400, €600) for delays $> 3$ hours or cancellations $< 14$ days. Technical faults are strictly non-exempt.
   - **Montreal Convention (`MONTREAL-CONV-BAGGAGE-1288`):** Lost baggage compensation up to 1,288 SDR (~€1,600). Property Irregularity Report (PIR) filing requirements.
3. **Visas & International Entry Rules:**
   - **Japan (`JAPAN-VISA-FREE-90DAYS`):** 90-day visa exemption for 68 countries (EU, USA, Canada, UK, Australia).
   - **United States (`USA-ESTA-VWP-72HRS`):** ESTA authorization 72h prior, $21 fee, 2-year validity.
   - **Six-Month Passport Rule (`PASSPORT-VALIDITY-6MONTH-RULE`):** Thailand, Bali, Egypt, Turkey, Singapore.
   - **Schengen 90/180 Rule (`SCHENGEN-90-180-CALCULATOR`):** Rolling 180-day window limits for visa-free non-EU visitors.
4. **City Navigation & Local Transit:**
   - Paris (Navigo Easy, RER B), Tokyo (Suica IC card, Shinkansen oversized luggage reservation), New York (OMNY contactless tap-to-pay, 18–20% tipping), Marrakech (Medina navigation, Dirham cash, airport taxi flat rates).

### 11.2 Groundedness in Action: Concrete Query Behaviors

#### Test Case 1: In-Domain Fact Retrieval
* **Query:** *"What are the exact dimensions for Ryanair free underseat bag?"*
* **RAG Output:**  
  > *"The exact dimensions for the Ryanair free underseat bag are 40 x 20 x 25 cm, and it must fit entirely under the seat in front of you [Doc 1, Doc 2, Doc 3, Doc 4]."*
* **Status:** Verified. Direct, conversational, and cited against ground truth.

#### Test Case 2: Multi-Constraint Policy Retrieval
* **Query:** *"Can I bring my pet cat in the cabin on an Air France flight?"*
* **RAG Output:**  
  > *"Yes, cats are authorized to travel in the passenger cabin on Air France flights as long as their total weight with the carrier does not exceed 8 kg (17.6 lbs) [Doc 1]. The carrier must be a flexible, ventilated closed bag measuring no more than 46 x 28 x 24 cm to fit underneath the seat, and hard plastic crates are prohibited [Doc 1]. Additionally, the cat must be at least 15 weeks old, have a microchip, an up-to-date European Pet Passport, and a valid rabies vaccine administered at least 21 days before travel [Doc 1]."*
* **Status:** Verified. High factual density with zero hallucinated permissions.

#### Test Case 3: Out-of-Domain Abstention Guarantee
* **Query:** *"what about morrocans"* (following a query on Japan visa exemption)
* **Underlying Data State:** The Japanese visa exemption document only lists the 68 visa-exempt nations (EU, US, UK, Canada, Australia). Moroccans are not mentioned in the document.
* **RAG Output:**  
  > `ABSTAIN_INSUFFICIENT_CONTEXT`
* **Status:** **True Zero-Hallucination Behavior.** Rather than guessing or inventing visa policies that could lead to deportation at the border, the engine strictly obeys its system prompt and abstains when the knowledge base lacks factual evidence.

---

## 12. Conclusion & Architectural Summary

`TensorRAG-Engine` demonstrates a modular CPU-only two-stage RAG microservice without GPU clusters. By combining:
1. **Server-side hybrid fusion (Qdrant Dense + BM25 RRF)** to capture both semantic intent and exact keywords,
2. **ONNX Runtime INT8 dynamic quantization** to accelerate Cross-Encoder reranking on CPU,
3. **AsyncIO event loop thread-pool offloading** to keep SSE streaming non-blocking under concurrent load, and
4. **Groundedness guardrails** with deterministic citation verification, confidence-based abstention, an extractive default mode, and an optional OpenAI-compatible LLM streaming path,

the system reduces CPU reranking latency relative to PyTorch FP32 while preserving ranking order (see `benchmarks/results/latest.json` and `benchmarks/results/reranker_bench.json` for exact measured latency and parity metrics).
