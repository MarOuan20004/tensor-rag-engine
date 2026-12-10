"""Central configuration and system settings for TensorRAG-Engine."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_physical_cores() -> int:
    """Estimate physical CPU core count for optimal ONNX intra_op_num_threads."""
    try:
        import psutil

        count = psutil.cpu_count(logical=False)
        if count and count > 0:
            return int(count)
    except Exception:
        pass
    logical = os.cpu_count() or 4
    return max(1, logical // 2) if logical >= 4 else logical


class TensorRAGSettings(BaseSettings):
    """Global engine configuration: hybrid retrieval, ONNX reranker, and FastAPI microservice."""

    model_config = SettingsConfigDict(
        env_prefix="TENSOR_RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Qdrant & Retrieval Settings ---
    qdrant_url: str = Field(
        default="http://localhost:6333",
        description="Qdrant service base URL",
    )
    qdrant_host: str = Field(
        default="localhost",
        description="Qdrant host hostname",
    )
    qdrant_port: int = Field(
        default=6333,
        description="Qdrant REST API port",
    )
    qdrant_grpc_port: int = Field(
        default=6334,
        description="Qdrant gRPC port",
    )
    qdrant_prefer_grpc: bool = Field(
        default=False,
        description="Use gRPC transport for vector queries",
    )
    qdrant_timeout_sec: float = Field(
        default=5.0,
        ge=0.5,
        le=60.0,
        description="Timeout in seconds for Qdrant client calls",
    )
    qdrant_collection: str = Field(
        default="tensor_rag_hybrid_v1",
        description="Name of the Qdrant hybrid collection",
    )
    collection_name: str = Field(
        default="tensor_rag_hybrid_v1",
        description="Collection name alias for backward compatibility",
    )

    # Dense and Sparse embedding models (FastEmbed CPU)
    dense_model_name: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Dense bi-encoder model identifier (384 dimensions)",
    )
    dense_dim: int = Field(
        default=384,
        ge=64,
        le=4096,
        description="Dimensionality of dense embedding vectors",
    )
    sparse_model_name: str = Field(
        default="Qdrant/bm25",
        description="Sparse BM25 lexical model identifier",
    )

    prefetch_limit: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Number of candidate points fetched per branch",
    )
    retrieval_top_k: int = Field(
        default=30,
        ge=1,
        le=200,
        description="Number of candidates forwarded to cross-encoder reranker",
    )
    default_top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Default final top-k returned documents",
    )

    # --- Cross-Encoder & ONNX Runtime Settings ---
    reranker_model_name: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Hugging Face model identifier for cross-encoder reranker",
    )
    reranker_backend: Literal[
        "pytorch_fp32", "onnx_fp32", "onnx_int8_dynamic", "onnx_int8_static"
    ] = Field(
        default="onnx_int8_dynamic",
        description="Execution backend for cross-encoder reranking",
    )
    reranker_models_dir: Path = Field(
        default=Path("models/reranker_onnx"),
        description="Directory containing quantized ONNX models and configurations",
    )
    reranker_max_length: int = Field(
        default=256,
        ge=32,
        le=512,
        description="Maximum sequence length in tokens for (query, passage) pairs",
    )
    reranker_batch_size: int = Field(
        default=16,
        ge=1,
        le=128,
        description="Inference mini-batch size",
    )
    reranker_top_k: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Number of top documents returned after reranking",
    )
    reranker_length_sort: bool = Field(
        default=True,
        description="Sort pairs by sequence length to minimize padding overhead",
    )
    ort_intra_op_threads: int = Field(
        default_factory=_default_physical_cores,
        ge=1,
        le=64,
        description="ONNX Runtime intra-op execution thread count (physical cores)",
    )
    ort_inter_op_threads: int = Field(
        default=1,
        ge=1,
        le=16,
        description="ONNX Runtime inter-op execution thread count",
    )
    cache_dir: Path = Field(
        default=Path("cache/huggingface"),
        description="Local model cache directory",
    )

    # --- FastAPI Microservice, ThreadPoolExecutor, SSE & LLM Settings ---
    api_host: str = Field(
        default="0.0.0.0",
        description="FastAPI listen host address",
    )
    api_port: int = Field(
        default=8000,
        ge=1024,
        le=65535,
        description="FastAPI listen port",
    )
    cpu_pool_max_workers: int = Field(
        default=4,
        ge=1,
        le=32,
        description="Worker thread count in dedicated CPU inference thread pool",
    )
    enable_query_cache: bool = Field(
        default=False,
        description="Enable in-memory LRU query cache for repeated queries",
    )
    query_cache_max_size: int = Field(
        default=256,
        ge=16,
        le=4096,
        description="Maximum number of items stored in in-memory LRU query cache",
    )
    llm_provider: Literal["deterministic_extractive", "openai_compatible"] = Field(
        default="deterministic_extractive",
        description=(
            "LLM generation engine: local deterministic extractive "
            "or OpenAI-compatible streaming API (Ollama, vLLM)"
        ),
    )
    llm_api_base_url: str = Field(
        default="http://localhost:11434/v1",
        description="Base URL for OpenAI-compatible LLM endpoint",
    )
    llm_api_key: str = Field(
        default="ollama",
        description="Optional API key for external LLM endpoint",
    )
    llm_model_name: str = Field(
        default="qwen2.5:1.5b-instruct",
        description="Model identifier for external LLM",
    )
    llm_max_tokens: int = Field(
        default=256,
        ge=16,
        le=2048,
        description="Maximum tokens generated by LLM",
    )
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for text generation",
    )

    # Benchmark Data Paths
    corpus_path: Path = Field(
        default=Path("./data/corpus.jsonl"),
        description="File path to technical corpus JSONL",
    )
    queries_path: Path = Field(
        default=Path("./data/queries.jsonl"),
        description="File path to annotated benchmark queries JSONL",
    )
    results_dir: Path = Field(
        default=Path("./benchmarks/results"),
        description="Output directory for benchmark reports and metrics",
    )


# Backward-compatible Settings alias
Settings = TensorRAGSettings
settings = TensorRAGSettings()
