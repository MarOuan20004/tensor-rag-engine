# Contributing to TensorRAG-Engine

Thank you for your interest in contributing to **TensorRAG-Engine**.

## 1. Local Environment Setup

Requires **Python 3.12+** and **Docker / Docker Compose** (for Qdrant).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
make install
cp .env.example .env
```

Optional weights export (`*.onnx` binaries are git-ignored; otherwise the API falls back to `pytorch_fp32` or lexical scoring):

```bash
make quantize
```

## 2. Running Tests

```bash
# Fast unit & ASGI SSE suite with >= 80% coverage gate (matches GitHub Actions CI)
make test

# Cross-Encoder FP32 parity (< 1e-4) and INT8 Spearman (> 0.95) checks (requires make quantize)
make test-parity

# Full suite including @pytest.mark.integration tests
make test-all
```

## 3. Linting & Strict Type Checking

Every pull request must pass both Ruff and strict Mypy (`strict = true` in `pyproject.toml`):

```bash
make lint
# Equivalent to:
#   .venv/bin/ruff check src/ scripts/ benchmarks/ tests/
#   .venv/bin/mypy src/
```

## 4. Reproducing Benchmarks

Start Qdrant first via `make up` and ingest the demo corpus via `make corpus && make ingest`:

```bash
# Stage 1 retrieval evaluation (Travel & Airlines 120 docs, 60 queries)
make eval

# Real-world BEIR SciFact evaluation (5,000 PubMed abstracts, 300 test queries)
make download-scifact && make eval-scifact

# Cross-Encoder 5-backend CPU latency & quality comparison (K=30)
make benchmark-reranker

# Dual-protocol SSE TTFT latency benchmark (Live Qdrant end-to-end + In-Memory isolation)
make benchmark
```

## 5. Docker Fresh-Clone Verification

```bash
docker compose up --build -d
docker compose exec tensor-rag-api python -m tensor_rag.ingestion
curl http://localhost:8000/health
```

## 6. Commit & Pull Request Conventions

- Use **Conventional Commits** (`feat(...)`, `fix(...)`, `perf(...)`, `build(...)`, `docs(...)`, `chore(...)`).
- Do not commit large binary artifacts (`*.onnx`, `cache/`, `qdrant_storage/`) or secrets (`.env`).
- Whenever performance numbers change, include regenerated JSON/Markdown reports in `benchmarks/results/` and update `README.md` / ADRs in the same PR.
