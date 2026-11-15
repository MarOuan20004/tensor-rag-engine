# TensorRAG-Engine v1.0 - Latency & SSE TTFT Benchmark Report

- **Date (UTC)** : `2026-11-14T12:50:19.241794+00:00`
- **Materiel** : `x86_64` (`12` coeurs logiques, `ort_intra_op_threads=10`)
- **Versions** : Python `3.12.3`, PyTorch `2.15.0+cu132`, Transformers `4.53.3`, ONNX Runtime `1.31.1`
- **Protocole** : `200` requetes mesurees apres `20` requetes de warm-up, `30` candidats/requete -> Top-`5`, Concurrence = `10`

## 1. Comparaison des 3 Configurations (200 Requetes, K=30 Candidats)

| Configuration | Rerank P50 (ms) | Rerank P95 (ms) | SSE TTFT P50 (ms) | SSE TTFT P95 (ms) | SSE TTFT P99 (ms) | Gain P95 vs FP32 | Debit Seq (QPS) | Debit Conc-10 (QPS) | RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_baseline_pytorch_fp32_sync` | 917.17 | **1482.42** | **933.86** | **1499.05** | 2072.40 | **Ref (0.0%)** | 1.00 | 1.14 | 966.0 |
| `2_onnx_fp32` | 1007.05 | **1698.21** | **1036.54** | **1739.83** | 2253.44 | **-16.1%** | 0.90 | 1.06 | 1354.3 |
| `3_onnx_int8_async_batched` | 473.30 | **819.65** | **492.82** | **842.54** | 994.73 | **+43.8%** | 1.83 | 2.77 | 1354.5 |

## 2. Decomposition Granulaire de Latence P95 (Embedding + Qdrant + ONNX Rerank = TTFT)

| Configuration | Embedding P95 (ms) | Qdrant Hybrid P95 (ms) | Cross-Encoder Rerank P95 (ms) | SSE Citations TTFT P95 (ms) | Total Stream P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1_baseline_pytorch_fp32_sync` | 1.49 | 12.28 | 1482.42 | **1499.05** | 1499.41 |
| `2_onnx_fp32` | 3.64 | 27.57 | 1698.21 | **1739.83** | 1740.17 |
| `3_onnx_int8_async_batched` | 3.84 | 20.84 | 819.65 | **842.54** | 842.78 |
