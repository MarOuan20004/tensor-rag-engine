# TensorRAG-Engine - Stage 1 Hybrid Retrieval Benchmark Report

- **Date (UTC)** : `2026-12-07T21:06:49.582529+00:00`
- **CPU** : `12th Gen Intel(R) Core(TM) i5-1235U` | Python `3.12.3`
- **Qdrant Mode** : `docker_server`

## 1. Global Retrieval Quality & Latency (60 Queries)

| Mode | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Mean (ms) | P50 (ms) | P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.9778 | 1.0000 | 0.8528 | **0.8846** | 9.45 | 8.70 | 15.06 |
| `bm25` | 0.9333 | 0.9778 | 0.8661 | **0.8799** | 1.46 | 1.43 | 1.86 |
| `hybrid_rrf` | 0.9778 | 1.0000 | 0.8639 | **0.8935** | 10.11 | 9.15 | 15.70 |
| `hybrid_dbsf` | 0.9833 | 1.0000 | 0.8694 | **0.8943** | 8.57 | 8.55 | 9.31 |

## 2. Stratified NDCG@10 by Query Category

| Mode | Exact Lexical (20) | Semantic Paraphrase (20) | Mixed Hybrid (20) |
| :--- | :---: | :---: | :---: |
| `dense` | 1.0000 | 0.9201 | 0.7339 |
| `bm25` | 1.0000 | 0.8110 | 0.8287 |
| `hybrid_rrf` | 1.0000 | 0.9028 | 0.7778 |
| `hybrid_dbsf` | 1.0000 | 0.9298 | 0.7532 |
