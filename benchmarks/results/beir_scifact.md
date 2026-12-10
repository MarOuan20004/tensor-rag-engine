# TensorRAG-Engine — Real-World BEIR SciFact Benchmark Report

- **Date (UTC)** : `2026-12-10T02:20:22.740442+00:00`
- **Hardware** : `12th Gen Intel(R) Core(TM) i5-1235U` (`12` logical cores, `ort_intra_op_threads=6`)
- **Software** : Python `3.12.3`, PyTorch `2.15.0+cu132`, Transformers `4.53.3`, ONNX Runtime `1.31.1`
- **Dataset** : `BEIR/SciFact` (`5000` PubMed abstracts indexed from `5183`, `300` held-out test queries)
- **Qdrant** : `docker_server` (collection `tensor_rag_beir_scifact_v1`, indexed in `1198.3s`, `candidates_k=30`)

## Retrieval & Reranking Quality + Latency (300 Held-Out Queries)

| Configuration | Recall@5 | Recall@10 | Recall@30 | MRR@10 | NDCG@10 | Mean (ms) | P50 (ms) | P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.7686 | 0.8469 | 0.9100 | 0.6858 | **0.7219** | 16.70 | 15.13 | 21.86 |
| `bm25` | 0.7459 | 0.8088 | 0.8762 | 0.6473 | **0.6836** | 5.06 | 4.70 | 7.61 |
| `hybrid_rrf` | 0.7943 | 0.8739 | 0.9310 | 0.7033 | **0.7417** | 18.50 | 17.27 | 27.01 |
| `hybrid_dbsf` | 0.7973 | 0.8746 | 0.9320 | 0.7114 | **0.7470** | 18.32 | 17.06 | 27.70 |
| `hybrid_rrf + onnx_int8_dynamic` | 0.7629 | 0.8212 | 0.9310 | 0.6574 | **0.6914** | 1041.79 | 1024.08 | 1200.52 |

## Stage 1 vs Stage 2 Summary

- **Reranking delta vs `hybrid_rrf`:** `-5.03` NDCG@10 points (`0.7417` -> `0.6914`)
- **Stage 2 E2E latency split:** Stage 1 `P50=32.90 ms` / `P95=51.40 ms` + Cross-Encoder INT8 `P50=987.99 ms` / `P95=1167.34 ms`
