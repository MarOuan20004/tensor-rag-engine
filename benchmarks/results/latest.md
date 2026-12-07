# TensorRAG-Engine v0.2.0 - Latency & SSE TTFT Benchmark Report

- **Date (UTC)** : `2026-12-07T21:04:12.434771+00:00`
- **Materiel** : `12th Gen Intel(R) Core(TM) i5-1235U` (`12` coeurs logiques, `ort_intra_op_threads=6`)
- **Versions** : Python `3.12.3`, PyTorch `2.15.0+cu132`, Transformers `4.53.3`, ONNX Runtime `1.31.1`
- **Protocole** : `200` requetes mesurees apres `20` requetes de warm-up, `30` candidats/requete -> Top-`5`, Concurrence = `10`

## 1. Comparaison des 3 Configurations (200 Requetes, K=30 Candidats)

| Configuration | Rerank P50 (ms) | Rerank P95 (ms) | SSE TTFT P50 (ms) | SSE TTFT P95 (ms) | SSE TTFT P99 (ms) | Gain P95 vs FP32 | Debit Seq (QPS) | Debit Conc-10 (QPS) | RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_baseline_pytorch_fp32_sync` | 1233.65 | **1346.58** | **1243.35** | **1355.45** | 1378.04 | **Ref (0.0%)** | 0.80 | 0.76 | 1049.8 |
| `2_onnx_fp32` | 1168.83 | **1322.15** | **1178.73** | **1331.98** | 1448.37 | **+1.7%** | 0.85 | 1.04 | 1651.0 |
| `3_onnx_int8_async_batched` | 617.40 | **710.58** | **626.25** | **720.24** | 750.43 | **+46.9%** | 1.56 | 1.66 | 1700.0 |

## 2. Decomposition Granulaire de Latence P95 (Embedding + Qdrant + ONNX Rerank = TTFT)

| Configuration | Embedding P95 (ms) | Qdrant Hybrid P95 (ms) | Cross-Encoder Rerank P95 (ms) | SSE Citations TTFT P95 (ms) | Total Stream P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1_baseline_pytorch_fp32_sync` | 0.30 | 4.62 | 1346.58 | **1355.45** | 1355.60 |
| `2_onnx_fp32` | 0.31 | 5.11 | 1322.15 | **1331.98** | 1332.22 |
| `3_onnx_int8_async_batched` | 0.29 | 4.59 | 710.58 | **720.24** | 720.56 |

> **Protocol Note:** This harness executes FastAPI ASGI in-process using the in-memory fallback retriever (`load_embedders=False`) to isolate CPU cross-encoder reranking and async SSE concurrency overhead without external network jitter.
