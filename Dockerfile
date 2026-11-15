FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TENSOR_RAG_QDRANT_URL="http://qdrant:6333" \
    TENSOR_RAG_API_HOST="0.0.0.0" \
    TENSOR_RAG_API_PORT="8000"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY benchmarks/ ./benchmarks/
COPY tests/ ./tests/

RUN pip install --upgrade pip && pip install -e ".[dev]"

EXPOSE 8000

CMD ["uvicorn", "tensor_rag.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
