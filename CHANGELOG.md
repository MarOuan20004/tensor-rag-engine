# Changelog

All notable changes to **TensorRAG-Engine** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-10

### Added
- **Real-world BEIR SciFact evaluation** (`scripts/download_beir_scifact.py`, `scripts/evaluate_beir_scifact.py`, `benchmarks/results/beir_scifact.json` & `.md`) over `5,000` PubMed biomedical abstracts and all `300` held-out test queries: Stage 1 `hybrid_rrf` reaches `0.7417` NDCG@10 (`0.8739` Recall@10, `0.9310` Recall@30) and `hybrid_dbsf` reaches `0.7470` NDCG@10 (`17.06 ms` P50), improving over both `dense` (`0.7219`) and `bm25` (`0.6836`), with candid analysis of the zero-shot MS MARCO reranker domain/truncation drop (`0.6914` NDCG@10).
- **Dual-protocol TTFT latency benchmark** (`benchmarks/run_latency_bench.py --mode {both,live_qdrant,in_memory}`): added End-to-End Live Docker Qdrant TTFT measurement as the primary metric (`936.14 ms` P50 / `1044.75 ms` P95 SSE TTFT, `+42.2%` P95 reduction vs `1808.92 ms` PyTorch FP32) alongside preserved In-Memory reranker isolation (`631.34 ms` P50 / `679.78 ms` P95, `+50.4%`).
- **Editorial Web UI & live demo assets:** Perplexity-inspired dark web interface (`src/tensor_rag/templates/index.html`, `src/tensor_rag/ui.py`) and recorded demo (`assets/ui-screenshot.png`, `assets/demo.mp4`).
- **Project & developer tooling:** `.env.example`, `.dockerignore`, `CHANGELOG.md`, `CONTRIBUTING.md`, and `docs/IMPLEMENTATION_GUIDE.md`.

### Changed
- **Unified version & Python runtime:** Standardized on version `0.2.0` and Python `3.12` across `pyproject.toml`, `Dockerfile`, and `.github/workflows/ci.yml`.
- **Travel & Airlines demo corpus + unified `K=30` CPU benchmark:** Migrated demo corpus (`120` documents, `60` stratified queries) and aligned all CPU latency/quality benchmarks (`K=30`, `ort_intra_op_threads=6` on Intel Core i5-1235U).
- **Hardened multi-stage Docker stack:** Rewrote `Dockerfile` as a multi-stage `python:3.12-slim` CPU build (CPU-only PyTorch, runtime deps only without `tests/` or `benchmarks/`, non-root `appuser` UID `10001`, `/health` `HEALTHCHECK`) and added a native Qdrant `/healthz` healthcheck + `service_healthy` gate in `docker-compose.yml` (verified end-to-end from a fresh clone).
- **CI badges & strict typing:** Replaced static coverage badge with live GitHub Actions CI status and enabled Mypy `strict = true` across `src/tensor_rag/`.

### Fixed
- **Static QDQ calibration & deterministic reranker benchmark:** Re-calibrated `onnx_int8_static` (`MinMax`) on `200` balanced Travel & Airlines pairs (`57` positive / `143` negative from `data/corpus.jsonl` + `data/queries.jsonl`) and replaced unordered `set` relevance assignment in `scripts/benchmark_reranker.py`, eliminating the NDCG@10 vs Spearman inversion (`pytorch_fp32` `0.9729` > `onnx_int8_dynamic` `0.9695` / $\bar{\rho}=0.9655$ > `onnx_int8_static` `0.9593` / $\bar{\rho}=0.8616$).
- **Credibility & documentation cleanup:** Removed unsubstantiated `"sub-80 ms"` and `"0.00 ms"` baseline claims and updated author/repository links to `MarOuan20004`.

## [0.1.0] - 2026-11-15

### Added
- Initial two-stage hybrid RAG microservice combining Qdrant `BAAI/bge-small-en-v1.5` dense vectors and `Qdrant/bm25` server-side IDF sparse vectors with RRF ($k=60$).
- ONNX Runtime FP32 / INT8 Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with length-sorted dynamic batching and deterministic tie-breaking.
- Asynchronous FastAPI Server-Sent Events (`citations` -> `token` -> `done`) API with dedicated `ThreadPoolExecutor` offloading and grounded citation verification.
- Initial test suite (SSE streaming, non-blocking concurrency, Qdrant retrieval, ONNX numerical parity & Spearman correlation) and GitHub Actions CI.

[0.2.0]: https://github.com/MarOuan20004/tensor-rag-engine/releases/tag/v0.2.0
[0.1.0]: https://github.com/MarOuan20004/tensor-rag-engine/releases/tag/v0.1.0
