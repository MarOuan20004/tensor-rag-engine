# Cross-Encoder Re-Ranking Benchmark Report (PyTorch vs ONNX INT8)

- **Date (UTC)** : `2026-12-07T20:50:59.169857+00:00`
- **CPU** : `12th Gen Intel(R) Core(TM) i5-1235U` (x86_64, 12 coeurs logiques, `intra_op_threads=6`)
- **Versions** : Python `3.12.3`, PyTorch `2.15.0+cu132`, Transformers `4.53.3`, ONNX Runtime `1.31.1`
- **Protocole** : `60` requetes (+ `10` warmup), `30` candidats/requete, `batch_size=16`, `max_length=256`, `length_sort=True`

## Tableau Comparatif des Performances

| Backend | Load (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Gain P95 vs FP32 | NDCG@10 | MRR@10 | Recall@10 | Spearman vs FP32 | RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1_hybrid_rrf` | — | — | — | — | — | **0.2102** | 0.1092 | 0.3833 | — | — |
| `pytorch_fp32` | 477.3 | **1077.45** | **1176.70** | 1200.73 | +0.0% | **0.8780** | 1.0000 | 1.0000 | 1.0000 | 950.0 |
| `onnx_fp32` | 155.6 | **1115.08** | **1270.85** | 1293.01 | -8.0% | **0.8780** | 1.0000 | 1.0000 | 1.0000 | 1214.5 |
| `onnx_int8_dynamic` | 207.9 | **612.65** | **688.97** | 752.05 | +41.5% | **0.8814** | 1.0000 | 1.0000 | 0.9675 | 1273.6 |
| `onnx_int8_static` | 299.8 | **801.33** | **931.55** | 1005.35 | +20.8% | **0.9255** | 1.0000 | 1.0000 | 0.8578 | 1387.7 |

> **Protocol Note:** `stage1_hybrid_rrf` displays `—` for rerank latency because candidates are pre-constructed without cross-encoder inference. Relevant documents are injected at deterministic initial ranks (5–24) across a small demo corpus to isolate reranker lifting and FP32-vs-INT8 parity; saturated `MRR@10 = 1.0000` reflects this synthetic candidate pool rather than an open-domain IR benchmark (external BEIR SciFact evaluation is tracked for Week 2).
