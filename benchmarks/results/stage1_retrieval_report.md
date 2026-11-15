# TensorRAG-Engine - Stage 1 Hybrid Retrieval Benchmark Report

## 1. Global Retrieval Quality & Latency (120 Queries)

| Mode | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Mean (ms) | P50 (ms) | P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_only` | 0.8042 | 1.0000 | 0.8819 | **0.7936** | 46.75 | 41.44 | 75.42 |
| `bm25_only` | 1.0000 | 1.0000 | 1.0000 | **0.9414** | 8.10 | 8.60 | 14.11 |
| `hybrid_rrf` | 0.9583 | 1.0000 | 0.9667 | **0.8843** | 53.31 | 47.08 | 87.14 |
| `hybrid_dbsf` | 0.9792 | 1.0000 | 0.9938 | **0.8803** | 47.93 | 42.82 | 77.80 |

## 2. Stratified NDCG@10 by Query Category

| Mode | Exact Lexical (40) | Semantic Paraphrase (40) | Mixed Hybrid (40) |
| :--- | :---: | :---: | :---: |
| `dense_only` | 0.7544 | 0.8422 | 0.7842 |
| `bm25_only` | 0.9252 | 0.9289 | 0.9701 |
| `hybrid_rrf` | 0.8582 | 0.9036 | 0.8912 |
| `hybrid_dbsf` | 0.8503 | 0.9007 | 0.8900 |
