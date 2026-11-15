# Cross-Encoder Re-Ranking Benchmark Report (PyTorch vs ONNX INT8)

- **Date (UTC)** : `2026-11-14T03:27:36.864759+00:00`
- **CPU** : `12th Gen Intel(R) Core(TM) i5-1235U` (x86_64, 12 coeurs logiques, `intra_op_threads=6`)
- **Versions** : Python `3.12.3`, PyTorch `2.15.0+cu132`, Transformers `4.53.3`, ONNX Runtime `1.31.1`
- **Protocole** : `60` requetes (+ `10` warmup), `50` candidats/requete, `batch_size=16`, `max_length=256`, `length_sort=True`

## Tableau Comparatif des Performances

| Backend | Load (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Gain P95 vs FP32 | NDCG@10 | MRR@10 | Recall@10 | Spearman vs FP32 | RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1_hybrid_rrf` | 0.0 | **0.00** | **0.00** | 0.00 | N/A | **0.2102** | 0.1092 | 0.3833 | N/A | 0.0 |
| `pytorch_fp32` | 1049.1 | **1752.70** | **1914.51** | 1939.86 | +0.0% | **0.8882** | 1.0000 | 1.0000 | 1.0000 | 981.6 |
| `onnx_fp32` | 130.9 | **1698.39** | **2202.13** | 2406.85 | -15.0% | **0.8882** | 1.0000 | 1.0000 | 1.0000 | 1230.8 |
| `onnx_int8_dynamic` | 155.9 | **1051.49** | **1272.92** | 1339.35 | +33.5% | **0.8882** | 1.0000 | 1.0000 | 0.9872 | 1372.5 |
| `onnx_int8_static` | 272.3 | **1404.03** | **1988.16** | 2086.38 | -3.9% | **0.8882** | 1.0000 | 1.0000 | 0.9506 | 1399.2 |
