"""Pydantic v2 data contracts for retrieval, reranking, and SSE streaming."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RetrievalMode(StrEnum):
    """Retrieval strategies supported by the two-stage hybrid engine."""

    DENSE_ONLY = "dense"
    BM25_ONLY = "bm25"
    HYBRID_RRF = "hybrid_rrf"
    HYBRID_DBSF = "hybrid_dbsf"

    dense = "dense"
    bm25 = "bm25"
    hybrid_rrf = "hybrid_rrf"
    hybrid_dbsf = "hybrid_dbsf"


class DocumentChunk(BaseModel):
    """Document passage indexed in the vector database."""

    model_config = ConfigDict(extra="allow")

    doc_id: str = Field(..., min_length=1, description="Unique identifier of document chunk")
    title: str = Field(default="", description="Source document title")
    text: str = Field(..., min_length=1, description="Text passage content")
    domain: str = Field(default="general", description="Technical domain category")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Associated arbitrary payload metadata",
    )


class SearchResult(BaseModel):
    """Candidate passage retrieved by Stage 1 hybrid search."""

    model_config = ConfigDict(extra="allow")

    doc_id: str = Field(..., min_length=1, description="Unique document chunk identifier")
    text: str = Field(..., description="Text passage content")
    score: float = Field(..., description="Stage 1 retrieval score (Dense, BM25, RRF, or DBSF)")
    rank: int = Field(
        ..., ge=1, description="1-indexed rank from initial Stage 1 retrieval"
    )
    title: str = Field(default="", description="Source document title")
    domain: str = Field(default="general", description="Technical domain category")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Point payload metadata",
    )
    mode: Any | None = Field(default=None, description="Retrieval strategy applied")


# Backward-compatible ScoredChunk alias
ScoredChunk = SearchResult


class RerankCandidate(BaseModel):
    """Normalized input candidate for cross-encoder reranking."""

    model_config = ConfigDict(extra="ignore")

    doc_id: str = Field(
        ..., min_length=1, description="Unique candidate identifier"
    )
    text: str = Field(
        ..., min_length=1, description="Passage text to evaluate against query"
    )
    initial_rank: int = Field(..., ge=1, description="Initial rank from retrieval (1-indexed)")
    initial_score: float | None = Field(
        default=None,
        description="Initial retrieval score if available",
    )
    title: str = Field(default="", description="Optional title")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Preserved metadata dictionary",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_text_and_id(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "doc_id" not in data and "id" in data:
                data["doc_id"] = str(data["id"])
            if "text" not in data and "content" in data:
                data["text"] = str(data["content"])
            if "initial_rank" not in data and "rank" in data:
                data["initial_rank"] = int(data["rank"])
            if "initial_score" not in data and "score" in data:
                data["initial_score"] = (
                    float(data["score"]) if data["score"] is not None else None
                )
        return data


class RerankedDocument(BaseModel):
    """Document reranked by cross-encoder with delta-rank traceability."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(..., description="Unique document chunk identifier")
    text: str = Field(..., description="Text passage content")
    initial_rank: int = Field(..., ge=1, description="Rank prior to reranking (1-indexed)")
    final_rank: int = Field(..., ge=1, description="New rank after reranking (1-indexed)")
    rank_delta: int = Field(
        ...,
        description="Rank shift (initial_rank - final_rank : positive indicates promotion)",
    )
    initial_score: float | None = Field(
        default=None,
        description="Initial retrieval score from Stage 1",
    )
    rerank_score: float = Field(
        ...,
        description="Cross-encoder relevance logit score",
    )
    title: str = Field(default="", description="Document title")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Document metadata",
    )


class RerankResponse(BaseModel):
    """Container payload returned by a cross-encoder reranking operation."""

    query: str = Field(..., description="Evaluation query")
    backend_name: str = Field(
        ...,
        description="Execution backend name (e.g., onnx_int8_dynamic)",
    )
    model_name: str = Field(..., description="Cross-encoder model name or path")
    num_candidates_input: int = Field(
        ...,
        ge=0,
        description="Candidate count received as input",
    )
    top_k_returned: int = Field(
        ...,
        ge=0,
        description="Top-k documents retained after reranking",
    )
    rerank_latency_ms: float = Field(
        ...,
        ge=0.0,
        description="Isolated reranking execution latency in milliseconds",
    )
    results: list[RerankedDocument] = Field(
        default_factory=list,
        description="Ordered list of reranked documents",
    )


class QueryRequest(BaseModel):
    """Incoming request for POST /v1/query and POST /v1/query/stream endpoints."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=2,
        max_length=2000,
        description="User question or query text",
    )
    retrieval_mode: RetrievalMode = Field(
        default=RetrievalMode.HYBRID_RRF,
        description="Stage 1 search strategy in Qdrant",
    )
    candidates_k: int = Field(
        default=30,
        ge=1,
        le=100,
        description="Number of candidates retrieved in Stage 1",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of verified passages retained after cross-encoder reranking",
    )
    reranker_backend: (
        Literal["pytorch_fp32", "onnx_fp32", "onnx_int8_dynamic", "onnx_int8_static"] | None
    ) = Field(
        default=None,
        description="Optional backend override for cross-encoder reranking",
    )
    generate_answer: bool = Field(
        default=True,
        description="Whether to generate grounded text using verified citations",
    )


class LatencyBreakdown(BaseModel):
    """Granular latency decomposition across all pipeline stages in milliseconds."""

    embedding_ms: float = Field(
        ...,
        ge=0.0,
        description="Embedding latency for dense and sparse vector encodings",
    )
    qdrant_hybrid_ms: float = Field(
        ...,
        ge=0.0,
        description="Qdrant search and server-side RRF fusion latency",
    )
    rerank_ms: float = Field(
        ...,
        ge=0.0,
        description="Cross-encoder neural inference latency",
    )
    retrieval_ttft_ms: float = Field(
        ...,
        ge=0.0,
        description="Time to first SSE event emitting verified citations",
    )
    generation_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Token stream generation latency",
    )
    total_ms: float = Field(
        ...,
        ge=0.0,
        description="Total end-to-end request latency",
    )


class CitationItem(BaseModel):
    """Verified citation item emitted in SSE citations event."""

    citation_id: str = Field(..., description="Standardized citation marker, e.g., [Doc 1]")
    doc_id: str = Field(..., description="Source document identifier in vector store")
    title: str = Field(default="", description="Document title")
    excerpt: str = Field(..., description="Relevant text excerpt")
    initial_rank: int = Field(..., ge=1, description="Stage 1 rank before reranking")
    final_rank: int = Field(..., ge=1, description="Final rank after cross-encoder reranking")
    rank_delta: int = Field(..., description="Rank shift (initial_rank - final_rank)")
    rerank_score: float = Field(
        ..., description="Relevance score assigned by cross-encoder"
    )


class CitationsEventPayload(BaseModel):
    """Payload for the initial SSE event ('event: citations') emitted upon reranking completion."""

    query: str
    retrieval_mode: RetrievalMode
    reranker_backend: str
    retrieval_ttft_ms: float
    latency_breakdown: LatencyBreakdown
    citations: list[CitationItem]


class TokenEventPayload(BaseModel):
    """Payload for streaming token events ('event: token')."""

    token: str
    index: int = Field(..., ge=0)


class DoneEventPayload(BaseModel):
    """Payload for the terminal SSE event ('event: done')."""

    answer: str
    cited_doc_ids: list[str]
    all_citations_valid: bool
    abstained: bool
    latency_breakdown: LatencyBreakdown


class QuerySyncResponse(BaseModel):
    """Synchronous JSON response for POST /v1/query."""

    query: str
    retrieval_mode: RetrievalMode
    reranker_backend: str
    answer: str
    cited_doc_ids: list[str]
    all_citations_valid: bool
    abstained: bool
    citations: list[CitationItem]
    latency_breakdown: LatencyBreakdown


class HealthResponse(BaseModel):
    """Microservice health check payload returned by GET /health."""

    status: Literal["ok", "degraded"]
    version: str
    qdrant_connected: bool
    active_reranker_backend: str
    cpu_pool_workers: int
    ort_intra_op_threads: int


# Backward compatibility schemas for ingestion and evaluation
class QueryCategory(StrEnum):
    EXACT_LEXICAL = "exact_lexical"
    SEMANTIC_PARAPHRASE = "semantic_paraphrase"
    MIXED_HYBRID = "mixed_hybrid"


class BenchmarkQuery(BaseModel):
    query_id: str
    query_text: str
    category: QueryCategory
    relevant_doc_ids: list[str]
    target_rank_max: int = 5


class RetrievalMetricsSummary(BaseModel):
    """Aggregated Stage 1 retrieval quality and latency metrics for one RetrievalMode."""

    mode: RetrievalMode
    num_queries: int
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float
    ndcg_at_10: float
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    by_category_ndcg_at_10: dict[str, float] = Field(default_factory=dict)
