# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1: Builder — compile & install runtime dependencies into /opt/venv
# ==============================================================================
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --upgrade pip \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.3.0" \
    && pip install --no-cache-dir .


# ==============================================================================
# Stage 2: Runtime — slim CPU image running as non-root appuser
# ==============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    TENSOR_RAG_QDRANT_URL="http://qdrant:6333" \
    TENSOR_RAG_QDRANT_HOST="qdrant" \
    TENSOR_RAG_API_HOST="0.0.0.0" \
    TENSOR_RAG_API_PORT="8000" \
    HF_HOME="/app/cache/huggingface"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appgroup src/ ./src/

RUN mkdir -p /app/models /app/cache/huggingface /app/data \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "tensor_rag.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
