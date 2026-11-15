# ADR-001: Reciprocal Rank Fusion (RRF) and Server-Side BM25 IDF for Hybrid Retrieval

- **Status:** Accepted
- **Date:** 2026-10-28
- **Author:** Marwane Hajjy
- **Component:** `src/tensor_rag/retrieval.py`

## 1. Context and Problem Statement
TensorRAG-Engine must serve queries across two distinct technical categories under strict CPU latency budgets:
1. Exact technical identifiers (error codes, C++/Python symbols, CLI flags).
2. Natural language conceptual paraphrases without direct keyword overlap.

Dense vector search (`BAAI/bge-small-en-v1.5`) smooths over rare symbols, while lexical search (`BM25`) fails on semantic abstractions. Querying dense and sparse indexes in parallel produces incompatible score distributions: cosine similarity spans $[-1, 1]$, whereas BM25 scores are unbounded $[0, +\infty[$.

## 2. Considered Alternatives
- **Alternative A: Fixed Convex Combination** ($\alpha \cdot s_{\text{dense}} + (1 - \alpha) \cdot s_{\text{bm25}}$). Rejected because the unbounded variance of BM25 dominates whenever rare terms with high IDF occur.
- **Alternative B: Dual Separate Database Engines** (Qdrant + Elasticsearch) with application-level fusion. Rejected due to high RAM overhead (> 4 GB) and double network latency.
- **Alternative C: Native Qdrant Hybrid Search (`Prefetch` Dense + `Qdrant/bm25` IDF) with RRF Fusion.** Accepted.

## 3. Decision
We adopt Qdrant's unified hybrid architecture (v1.16+), combining:
1. Dense vectors: `BAAI/bge-small-en-v1.5` (384d, Cosine metric).
2. Sparse vectors: `Qdrant/bm25` with server-side `Modifier.IDF`.
3. Single `query_points` invocation with two parallel `Prefetch` branches (depth 30-50) fused via `Fusion.RRF` ($k=60$).

## 4. Consequences and Trade-offs
- **Advantages:** Zero fragile score-normalization hyperparameters with RRF; single Rust storage engine deployed via Docker; optimal high-recall candidate pool (top-30) for Stage 2 Cross-Encoder reranking.
- **Known Trade-offs:** RRF ignores score confidence deltas between adjacent ranks. This is mitigated in Stage 2 by cross-encoder re-scoring across the top-30 fused candidates.
