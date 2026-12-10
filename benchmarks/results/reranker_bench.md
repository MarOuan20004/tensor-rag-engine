# Cross-Encoder Re-Ranking Benchmark Report (PyTorch vs ONNX INT8)

- **Date (UTC)** : `2026-12-10T03:13:58.675055+00:00`
- **CPU** : `12th Gen Intel(R) Core(TM) i5-1235U` (x86_64, 12 coeurs logiques, `intra_op_threads=6`)
- **Versions** : Python `3.12.3`, PyTorch `2.15.0+cu132`, Transformers `4.53.3`, ONNX Runtime `1.31.1`
- **Protocole** : `60` requetes (+ `10` warmup), `30` candidats/requete, `batch_size=16`, `max_length=256`, `length_sort=True`

## Tableau Comparatif des Performances

| Backend | Load (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Gain P95 vs FP32 | NDCG@10 | MRR@10 | Recall@10 | Spearman vs FP32 | RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1_hybrid_rrf` | — | — | — | — | — | **0.2102** | 0.1092 | 0.3833 | — | — |
| `pytorch_fp32` | 544.1 | **1527.70** | **1705.62** | 2031.32 | +0.0% | **0.9729** | 1.0000 | 1.0000 | 1.0000 | 934.0 |
| `onnx_fp32` | 321.6 | **1450.91** | **1779.83** | 1895.43 | -4.3% | **0.9729** | 1.0000 | 1.0000 | 1.0000 | 1203.2 |
| `onnx_int8_dynamic` | 258.4 | **844.38** | **913.66** | 957.38 | +46.4% | **0.9695** | 1.0000 | 1.0000 | 0.9655 | 1258.8 |
| `onnx_int8_static` | 277.2 | **1083.80** | **1224.51** | 1251.46 | +28.2% | **0.9593** | 1.0000 | 1.0000 | 0.8616 | 1372.9 |

> **Protocol Note:** `stage1_hybrid_rrf` displays `—` for rerank latency because candidates are pre-constructed without cross-encoder inference. Relevant documents are injected at deterministic initial ranks (5–24) across a small demo corpus to isolate reranker lifting and FP32-vs-INT8 parity; saturated `MRR@10 = 1.0000` reflects this synthetic candidate pool rather than an open-domain IR benchmark (see `benchmarks/results/beir_scifact.md` for real-world BEIR SciFact results).
