.PHONY: install up down corpus ingest eval download-scifact eval-scifact test test-all test-unit test-parity quantize benchmark benchmark-reranker serve demo chat docker-up lint clean

VENV_BIN ?= $(shell if [ -d .venv/bin ]; then echo .venv/bin/; fi)
PYTHON ?= $(VENV_BIN)python3
PYTEST ?= $(VENV_BIN)pytest
RUFF ?= $(VENV_BIN)ruff
MYPY ?= $(VENV_BIN)mypy
UVICORN ?= $(VENV_BIN)uvicorn

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

up:
	docker compose up -d
	@echo "Waiting for Qdrant service on localhost:6333..."
	@sleep 3
	curl -s http://localhost:6333/healthz || true

down:
	docker compose down

docker-up:
	docker compose up --build -d

corpus:
	$(PYTHON) scripts/generate_benchmark_corpus.py

ingest:
	$(PYTHON) -m tensor_rag.ingestion

eval:
	$(PYTHON) scripts/evaluate_retrieval.py

download-scifact:
	$(PYTHON) scripts/download_beir_scifact.py --max-docs 5000

eval-scifact:
	$(PYTHON) scripts/evaluate_beir_scifact.py --candidates-k 30 --top-k 10 --batch-size 16 --max-length 256

test:
	$(PYTEST) -m "not integration" --cov=src/tensor_rag --cov-report=term-missing --cov-fail-under=80

test-all:
	$(PYTEST) tests/ -v

test-unit:
	$(PYTEST) -m "not integration" -v

test-parity:
	$(PYTEST) tests/test_onnx_parity.py -v

quantize:
	$(PYTHON) scripts/quantize_models.py \
		--model-id cross-encoder/ms-marco-MiniLM-L-6-v2 \
		--output-dir models/reranker_onnx \
		--calibration-samples 200 \
		--corpus-path data/corpus.jsonl \
		--queries-path data/queries.jsonl

benchmark:
	$(PYTHON) benchmarks/run_latency_bench.py \
		--num-queries 200 \
		--warmup 20 \
		--candidates-k 30 \
		--top-k 5 \
		--batch-size 16 \
		--concurrency 10

benchmark-reranker:
	$(PYTHON) scripts/benchmark_reranker.py \
		--backends pytorch_fp32 onnx_fp32 onnx_int8_dynamic onnx_int8_static \
		--num-queries 60 \
		--warmup 10 \
		--candidates 30 \
		--batch-size 16 \
		--max-length 256

serve:
	$(UVICORN) tensor_rag.api:app --host 0.0.0.0 --port 8000

demo:
	curl -N -X POST http://localhost:8000/v1/query/stream \
		-H "Content-Type: application/json" \
		-d '{"query": "How does Qdrant Reciprocal Rank Fusion combine dense and sparse BM25 vectors?", "retrieval_mode": "hybrid_rrf", "candidates_k": 30, "top_k": 4}'

chat:
	$(PYTHON) scripts/chat.py

lint:
	$(RUFF) check src/ scripts/ benchmarks/ tests/
	$(MYPY) src/

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage
