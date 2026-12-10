# ADR-002: Cross-Encoder Reranking via ONNX Runtime INT8 and Length-Sorted Batching

- **Status:** Accepted
- **Date:** 2026-11-14
- **Author:** Marwane Hajjy
- **Component:** `src/tensor_rag/reranker_onnx.py`, `src/tensor_rag/retrieval.py`

## 1. Context and Problem Statement
Stage 1 hybrid retrieval (Qdrant Dense + Sparse BM25 with RRF) produces 30 to 50 candidate documents with high recall, but without inter-token cross-attention between query and passage.

Introducing a Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) evaluates all token-to-token interactions via full bidirectional self-attention (6 layers, 384 hidden dimensions, 12 attention heads). However, on standard CPU hardware without GPU acceleration, executing 30 to 50 pairs under PyTorch FP32 introduces critical bottlenecks:
1. **CPU Latency Overhead:** PyTorch FP32 inference on 30-50 pairs incurs significant latency (> 1500-1900 ms), delaying the Time-to-First-Token (TTFT) in interactive RAG streaming.
2. **Quadratic Padding Inefficiency:** Padding entire batches to the maximum sequence length wastes compute on redundant `[PAD]` tokens.
3. **Memory Footprint:** FP32 weights consume ~87 MB, contributing to CPU cache thrashing.

## 2. Considered Alternatives
- **Alternative A: Retain PyTorch FP32 in production.** Rejected due to CPU latency and memory footprint.
- **Alternative B: Eager PyTorch INT8 dynamic quantization (`torch.ao.quantization`).** Rejected because it delivers lower speedups than Microsoft ONNX Runtime's hand-tuned AVX2/AVX-VNNI `MatMulInteger` kernels.
- **Alternative C: ONNX Runtime export with INT8 quantization (dynamic and static QDQ) and length-sorted dynamic batching.** Accepted.

## 3. Decision
We adopt an optimized reranking architecture combining:
1. **ONNX Runtime Export with Graph Optimization:** Export `ms-marco-MiniLM-L-6-v2` with `GraphOptimizationLevel.ORT_ENABLE_ALL` (layer norm fusion, gelu approximation, attention projection merging).
2. **Dynamic INT8 Quantization (`onnx_int8_dynamic`):** Linear layer weights are quantized offline to signed 8-bit integers (`int8`), while activations are quantized dynamically per mini-batch via `DynamicQuantizeLinear` and multiplied using `MatMulInteger`.
3. **Static QDQ Quantization Support (`onnx_int8_static`):** Static quantization calibrated over 200 representative domain query-passage pairs for VNNI-enabled CPUs.
4. **Length-Sorted Dynamic Batching:** Candidate pairs are sorted by total character length before mini-batching. Batches are padded strictly to their internal maximum length rather than global 256 tokens, cutting redundant self-attention FLOPs. Original ordering is deterministically reconstructed post-inference.
5. **Deterministic Tie-Breaking:** In the event of identical scores, rank is stabilized using `(-rerank_score, initial_rank, doc_id)`.
6. **Thread-Safe Session Caching:** Reuse pre-initialized ONNX sessions to avoid per-query session construction overhead.

## 4. Consequences and Trade-offs
- **Measured Improvements (`K=30`, `ort_intra_op_threads=6`, Intel Core i5-1235U, `2026-12-07`):**
  - **Memory & Storage Reduction:** ~35% disk size reduction (~1.55x smaller: 86.8 MB FP32 $\rightarrow$ 56.1 MB INT8).
  - **Numerical Parity:** PyTorch FP32 vs ONNX FP32 absolute logit difference strictly below $10^{-4}$ ($< 10^{-5}$ observed).
  - **Ranking Fidelity (`onnx_int8_dynamic`):** Spearman rank correlation $\bar{\rho} = 0.9675 > 0.95$ and zero NDCG@10 degradation ($\Delta\text{NDCG}@10 = +0.34$ pt on the 60-query demo benchmark).
  - **CPU Latency Reduction (`onnx_int8_dynamic`):** Isolated reranker P50 latency reduced by **43.1%** (`1077.45 ms` $\rightarrow$ `612.65 ms`) and P95 latency reduced by **41.5%** (`1176.70 ms` $\rightarrow$ `688.97 ms`); end-to-end Live Qdrant SSE Retrieval TTFT P95 reduced by **42.2%** (`1808.92 ms` $\rightarrow$ `1044.75 ms`; in-memory reranker-isolation TTFT P95 reduced by **50.4%** from `1370.97 ms` $\rightarrow$ `679.78 ms`).
  - **Asynchronous Isolation:** `CrossEncoderReranker` is cleanly decoupled and executed inside FastAPI's dedicated `ThreadPoolExecutor`.
