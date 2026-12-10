# TensorRAG-Engine v0.2.0 - Latency & SSE TTFT Benchmark Report

- **Date (UTC)** : `2026-12-10T02:55:14.627562+00:00`
- **Materiel** : `12th Gen Intel(R) Core(TM) i5-1235U` (`12` coeurs logiques, `ort_intra_op_threads=6`)
- **Versions** : Python `3.12.3`, PyTorch `2.15.0+cu132`, Transformers `4.53.3`, ONNX Runtime `1.31.1`
- **Protocole** : `200` requetes mesurees apres `20` requetes de warm-up, `30` candidats/requete -> Top-`5`, Concurrence = `10`, Dataset = `data/corpus.jsonl (120 docs)`

## 1. End-to-End (Live Docker Qdrant) — Primary TTFT (200 Queries, K=30)

> Real FastEmbed (`BAAI/bge-small-en-v1.5` + `Qdrant/bm25`) query encoding and live Docker `qdrant/qdrant:v1.16.0` hybrid RRF search + Cross-Encoder reranking inside FastAPI ASGI (`deterministic_extractive` generation).

| Configuration | Rerank P50 (ms) | Rerank P95 (ms) | SSE TTFT P50 (ms) | SSE TTFT P95 (ms) | SSE TTFT P99 (ms) | Gain P95 vs FP32 | Debit Seq (QPS) | Debit Conc-10 (QPS) | RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_baseline_pytorch_fp32_sync` | 1475.98 | **1780.60** | **1500.87** | **1808.92** | 2023.77 | **Ref (0.0%)** | 0.65 | 0.69 | 1176.2 |
| `2_onnx_fp32` | 1366.49 | **1539.23** | **1405.84** | **1583.78** | 1683.41 | **+12.4%** | 0.71 | 1.01 | 1997.2 |
| `3_onnx_int8_async_batched` | 894.29 | **1000.77** | **936.14** | **1044.75** | 1095.43 | **+42.2%** | 1.06 | 1.70 | 2106.3 |

### Decomposition Granulaire P95 (Embedding + Qdrant + Cross-Encoder = TTFT)

| Configuration | Embedding P95 (ms) | Qdrant Hybrid P95 (ms) | Cross-Encoder Rerank P95 (ms) | SSE Citations TTFT P95 (ms) | Total Stream P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1_baseline_pytorch_fp32_sync` | 26.13 | 13.39 | 1780.60 | **1808.92** | 1809.28 |
| `2_onnx_fp32` | 35.28 | 17.04 | 1539.23 | **1583.78** | 1584.08 |
| `3_onnx_int8_async_batched` | 34.14 | 16.53 | 1000.77 | **1044.75** | 1045.07 |

## 2. In-Memory (Isolates Cross-Encoder Reranker, `load_embedders=False`) (200 Queries, K=30)

> Same 200 queries and 120-document corpus executed with FastEmbed disabled and an offline Qdrant stub to isolate CPU reranking and async SSE concurrency overhead without Stage 1 embedding or Qdrant server calls.

| Configuration | Rerank P50 (ms) | Rerank P95 (ms) | SSE TTFT P50 (ms) | SSE TTFT P95 (ms) | SSE TTFT P99 (ms) | Gain P95 vs FP32 | Debit Seq (QPS) | Debit Conc-10 (QPS) | RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_baseline_pytorch_fp32_sync` | 1258.62 | **1362.32** | **1267.70** | **1370.97** | 1474.06 | **Ref (0.0%)** | 0.79 | 0.77 | 1348.0 |
| `2_onnx_fp32` | 1200.51 | **1336.05** | **1210.92** | **1347.28** | 1453.42 | **+1.7%** | 0.82 | 1.00 | 2162.1 |
| `3_onnx_int8_async_batched` | 623.10 | **670.33** | **631.34** | **679.78** | 704.54 | **+50.4%** | 1.58 | 1.76 | 2171.2 |

### Decomposition Granulaire P95 (Embedding + Qdrant + Cross-Encoder = TTFT)

| Configuration | Embedding P95 (ms) | Qdrant Hybrid P95 (ms) | Cross-Encoder Rerank P95 (ms) | SSE Citations TTFT P95 (ms) | Total Stream P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1_baseline_pytorch_fp32_sync` | 0.31 | 3.31 | 1362.32 | **1370.97** | 1371.27 |
| `2_onnx_fp32` | 0.36 | 3.87 | 1336.05 | **1347.28** | 1347.67 |
| `3_onnx_int8_async_batched` | 0.29 | 3.19 | 670.33 | **679.78** | 680.10 |

> **Protocol Summary:** End-to-End (Live Docker Qdrant) is the primary user-facing TTFT metric because it includes real Dense+BM25 query embedding and Qdrant hybrid search; In-Memory is retained separately to isolate Stage 2 CPU reranking speedups.
