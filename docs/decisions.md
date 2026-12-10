# Architecture Decision Records (ADR) Registry

This registry documents key architectural decisions made during the design and development of **TensorRAG-Engine**.

---

## ADR Index

| ADR | Date | Title | Status |
| :--- | :---: | :--- | :---: |
| [ADR-001](ADR-001-hybrid-fusion-rrf.md) | 2026-10-28 | Hybrid Retrieval via Qdrant Dense + Sparse (BM25) and Reciprocal Rank Fusion (RRF) | **Accepted** |
| [ADR-002](ADR-002-reranking-onnx-int8.md) | 2026-11-14 | Cross-Encoder Reranking via ONNX Runtime INT8 & Length-Sorted Dynamic Batching | **Accepted** |

---

## [ADR-001] Hybrid Retrieval via Qdrant Dense + Sparse (BM25) and Reciprocal Rank Fusion (RRF)
- **Context:** Pure dense semantic search underperforms on exact technical symbols (error codes, C++/Python syntax, hardware registers), whereas pure BM25 fails on conceptual paraphrases without literal keyword overlap.
- **Decision:** Implement a dual-vector Qdrant collection (dense `BAAI/bge-small-en-v1.5` 384d + sparse `Qdrant/bm25` with server-side IDF) combined in a single `query_points` call with dual `Prefetch` branches fused via **Reciprocal Rank Fusion (RRF)** ($k=60$).
- **Consequences:** Recall@10 exceeds 0.85 across both exact lexical and semantic queries, eliminates score normalization fragility between disparate metric spaces, and streamlines ingestion into a single vector database engine.

---

## [ADR-002] Cross-Encoder Reranking via ONNX Runtime INT8 & Length-Sorted Dynamic Batching
- **Context:** Rescoring 30-50 candidate passages with `cross-encoder/ms-marco-MiniLM-L-6-v2` in PyTorch FP32 is the dominant CPU bottleneck (P95 latency > 1900 ms) before the first token can be emitted.
- **Decision:** Export model to ONNX Runtime with `GraphOptimizationLevel.ORT_ENABLE_ALL`, apply dynamic INT8 quantization (`MatMulInteger`) as the default production backend (with static QDQ calibration available for VNNI-enabled CPUs), and sort candidate pairs by token length prior to mini-batching.
- **Consequences:**
  - Reduces disk footprint from 86.8 MB to 56.1 MB (~35% reduction, ~1.55x smaller).
  - Under the unified `K=30` (`ort_intra_op_threads=6`, `2026-12-10`) benchmark, `onnx_int8_dynamic` reduces isolated rerank P50 latency by **44.7%** (`1527.70 ms` -> `844.38 ms`), P95 latency by **46.4%** (`1705.62 ms` -> `913.66 ms`), end-to-end Live Qdrant SSE TTFT P95 by **42.2%** (`1808.92 ms` -> `1044.75 ms`), and in-memory reranker-isolation TTFT P95 by **50.4%** (`1370.97 ms` -> `679.78 ms`).
  - Preserves ranking fidelity with `onnx_int8_dynamic` ($\bar{\rho} = 0.9655 > 0.95$, $\Delta\text{NDCG}@10 = -0.34$ pt), outperforming Travel-calibrated Static QDQ (`MinMax`: `0.9593` NDCG@10, $\bar{\rho} = 0.8616$, `+28.2%` P95 latency reduction).
  - Eliminates redundant attention FLOPs on padding tokens via length sorting.
  - Thread-safe session caching enables seamless offloading into a dedicated CPU `ThreadPoolExecutor` within FastAPI.
