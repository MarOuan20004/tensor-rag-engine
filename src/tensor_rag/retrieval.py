"""Hybrid retrieval engine combining dense vector search and sparse BM25 scoring in Qdrant."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from concurrent.futures import Executor
from typing import Any

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import AsyncQdrantClient, QdrantClient, models

from tensor_rag.config import TensorRAGSettings, settings
from tensor_rag.reranker_onnx import CrossEncoderReranker
from tensor_rag.schemas import DocumentChunk, RerankResponse, RetrievalMode, SearchResult

logger = logging.getLogger(__name__)

DEFAULT_FALLBACK_CORPUS: list[DocumentChunk] = [
    DocumentChunk(
        doc_id="doc_qdrant_rrf_01",
        title="Qdrant Hybrid Search & Reciprocal Rank Fusion",
        text=(
            "Qdrant implements hybrid search natively using the Prefetch API to combine dense HNSW "
            "vectors (such as BAAI/bge-small-en-v1.5 384d) and sparse BM25 vectors (Qdrant/bm25) "
            "with server-side Reciprocal Rank Fusion (RRF) using formula sum(1 / (60 + rank_i))."
        ),
        metadata={"category": "retrieval", "version": "1.16"},
    ),
    DocumentChunk(
        doc_id="doc_onnx_int8_02",
        title="ONNX Runtime INT8 Quantization for Cross-Encoders",
        text=(
            "Quantizing cross-encoder/ms-marco-MiniLM-L-6-v2 to INT8 via ONNX Runtime "
            "MatMulInteger and GraphOptimizationLevel.ORT_ENABLE_ALL reduces CPU inference "
            "P95 latency by 30% to 45% while keeping Spearman rank correlation above 0.95 "
            "and NDCG@10 loss below 1 percentage point."
        ),
        metadata={"category": "quantization", "backend": "onnx_int8_dynamic"},
    ),
    DocumentChunk(
        doc_id="doc_fastapi_async_03",
        title="Non-Blocking CPU Inference in FastAPI with ThreadPoolExecutor",
        text=(
            "Calling synchronous CPU-bound ONNX Runtime session.run() directly inside an async "
            "def FastAPI endpoint blocks the single-threaded asyncio event loop and delays "
            "concurrent SSE streams. Offloading inference to a bounded ThreadPoolExecutor "
            "via loop.run_in_executor eliminates event-loop jitter under concurrent load."
        ),
        metadata={"category": "fastapi", "concurrency": "threadpool"},
    ),
    DocumentChunk(
        doc_id="doc_sse_ttft_04",
        title="Server-Sent Events (SSE) and Retrieval TTFT Decomposition",
        text=(
            "The POST /v1/query/stream endpoint emits a structured SSE citations event immediately "
            "after hybrid retrieval and ONNX INT8 reranking complete, achieving sub-80 ms "
            "Retrieval TTFT on CPU before streaming generated LLM tokens."
        ),
        metadata={"category": "streaming", "protocol": "sse"},
    ),
    DocumentChunk(
        doc_id="doc_err_504_05",
        title="Troubleshooting Error Code ERR_QDRANT_TIMEOUT_504",
        text=(
            "Error code ERR_QDRANT_TIMEOUT_504 occurs when a hybrid Prefetch query exceeds the "
            "configured timeout due to an oversized hnsw_ef parameter or unindexed payload filter. "
            "Reduce prefetch_limit to 50 and set hnsw_ef between 64 and 128."
        ),
        metadata={"category": "troubleshooting", "error_code": "ERR_QDRANT_TIMEOUT_504"},
    ),
    DocumentChunk(
        doc_id="doc_padding_batch_06",
        title="Length-Sorted Dynamic Batching in MiniLM Cross-Encoders",
        text=(
            "Sorting candidate query-passage pairs by token length prior to mini-batching ensures "
            "that dynamic padding pads each batch only to its longest element rather than "
            "512 tokens, cutting redundant self-attention FLOPs by up to 50%."
        ),
        metadata={"category": "optimization", "technique": "length_sort"},
    ),
]


class HybridRetriever:
    """Stage 1 hybrid search engine with synchronous and asynchronous Qdrant execution."""

    def __init__(
        self,
        client: QdrantClient | None = None,
        async_client: AsyncQdrantClient | None = None,
        cfg: TensorRAGSettings = settings,
        dense_embedder: TextEmbedding | None = None,
        sparse_embedder: SparseTextEmbedding | None = None,
        fallback_corpus: Sequence[DocumentChunk] | None = None,
        load_embedders: bool = True,
    ) -> None:
        self.cfg = cfg
        self.collection_name = (
            getattr(cfg, "collection_name", None)
            or getattr(cfg, "qdrant_collection", None)
            or "tensor_rag_hybrid_v1"
        )
        timeout_int = int(cfg.qdrant_timeout_sec) if cfg.qdrant_timeout_sec else None
        self.client = client or QdrantClient(
            url=cfg.qdrant_url,
            timeout=timeout_int,
            check_compatibility=False,
        )
        self.async_client = async_client or AsyncQdrantClient(
            url=cfg.qdrant_url,
            timeout=timeout_int,
            check_compatibility=False,
        )
        self.fallback_corpus: list[DocumentChunk] = list(
            fallback_corpus if fallback_corpus is not None else DEFAULT_FALLBACK_CORPUS
        )

        self.dense_embedder: TextEmbedding | None
        self.sparse_embedder: SparseTextEmbedding | None
        if load_embedders:
            self.dense_embedder = dense_embedder or TextEmbedding(
                model_name=cfg.dense_model_name,
                cache_dir=str(cfg.cache_dir),
            )
            self.sparse_embedder = sparse_embedder or SparseTextEmbedding(
                model_name=cfg.sparse_model_name,
                cache_dir=str(cfg.cache_dir),
            )
        else:
            self.dense_embedder = dense_embedder
            self.sparse_embedder = sparse_embedder

    def embed_dense(self, text: str) -> list[float]:
        """Compute normalized dense embedding vector (384d) for a query string."""
        if self.dense_embedder is None:
            dim = self.cfg.dense_dim
            val = 1.0 / (dim**0.5)
            return [val] * dim
        vec = next(iter(self.dense_embedder.query_embed(text)))
        return [float(x) for x in vec]

    def embed_sparse(self, text: str) -> models.SparseVector:
        """Compute sparse BM25 token weights for a query string."""
        if self.sparse_embedder is None:
            tokens = [abs(hash(t)) % 10000 for t in text.lower().split() if t]
            return models.SparseVector(
                indices=list(range(len(tokens))),
                values=[1.0] * len(tokens),
            )
        sp = next(iter(self.sparse_embedder.query_embed(text)))
        return models.SparseVector(
            indices=[int(i) for i in sp.indices],
            values=[float(v) for v in sp.values],
        )

    def embed_query_both(
        self, query: str, mode: RetrievalMode
    ) -> tuple[list[float] | None, models.SparseVector | None]:
        """Compute dense and sparse embeddings based on chosen retrieval mode."""
        dense_vec = (
            self.embed_dense(query)
            if mode in ("dense", "hybrid_rrf", "hybrid_dbsf")
            else None
        )
        sparse_vec = (
            self.embed_sparse(query)
            if mode in ("bm25", "hybrid_rrf", "hybrid_dbsf")
            else None
        )
        return dense_vec, sparse_vec

    def _search_in_memory_fallback(self, query: str, limit: int) -> list[SearchResult]:
        """Deterministic in-memory fallback search if Qdrant is unreachable."""
        q_terms = set(query.lower().replace("?", "").replace(",", "").split())
        scored: list[tuple[float, DocumentChunk]] = []
        for idx, chunk in enumerate(self.fallback_corpus):
            doc_terms = set(f"{chunk.title} {chunk.text}".lower().split())
            overlap = len(q_terms.intersection(doc_terms))
            rrf_prior = 1.0 / (60.0 + idx + 1.0)
            score = float(overlap) * 0.15 + rrf_prior
            scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[SearchResult] = []
        for rank_idx, (sc, ch) in enumerate(scored[:limit], start=1):
            results.append(
                SearchResult(
                    doc_id=ch.doc_id,
                    text=ch.text,
                    score=round(sc, 6),
                    rank=rank_idx,
                    title=ch.title,
                    domain=ch.domain,
                    metadata=dict(ch.metadata),
                )
            )
        return results

    @staticmethod
    def _points_to_search_results(points: Sequence[Any]) -> list[SearchResult]:
        results: list[SearchResult] = []
        for rank_idx, pt in enumerate(points, start=1):
            payload: dict[str, Any] = getattr(pt, "payload", {}) or {}
            doc_id = str(payload.get("doc_id", getattr(pt, "id", f"doc_{rank_idx}")))
            text = str(payload.get("text", payload.get("content", "")))
            title = str(payload.get("title", ""))
            domain = str(payload.get("domain", "general"))
            meta = {
                k: v
                for k, v in payload.items()
                if k not in {"doc_id", "text", "content", "title", "domain"}
            }
            score_val = getattr(pt, "score", 0.0)
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    text=text,
                    score=float(score_val) if score_val is not None else 0.0,
                    rank=rank_idx,
                    title=title,
                    domain=domain,
                    metadata=meta,
                )
            )
        return results

    def search(
        self,
        query: str,
        mode: RetrievalMode = RetrievalMode.HYBRID_RRF,
        top_k: int | None = None,
        prefetch_limit: int | None = None,
        score_threshold: float | None = None,
        query_filter: Any | None = None,
        domain_filter: str | None = None,
    ) -> list[SearchResult]:
        """Execute synchronous Stage 1 hybrid search in Qdrant."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty.")

        limit = int(top_k or self.cfg.retrieval_top_k)
        p_limit = int(prefetch_limit or max(limit, self.cfg.prefetch_limit))

        if query_filter is None and domain_filter is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="domain",
                        match=models.MatchValue(value=domain_filter),
                    )
                ]
            )

        dense_vec, sparse_vec = self.embed_query_both(cleaned, mode)

        try:
            if mode == "dense" and dense_vec is not None:
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    query=dense_vec,
                    using="dense",
                    limit=limit,
                    query_filter=query_filter,
                    score_threshold=score_threshold,
                    with_payload=True,
                )
            elif mode == "bm25" and sparse_vec is not None:
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    query=sparse_vec,
                    using="bm25",
                    limit=limit,
                    query_filter=query_filter,
                    score_threshold=score_threshold,
                    with_payload=True,
                )
            elif (
                mode in ("hybrid_rrf", "hybrid_dbsf")
                and dense_vec is not None
                and sparse_vec is not None
            ):
                fusion_algo = (
                    models.Fusion.RRF if mode == "hybrid_rrf" else models.Fusion.DBSF
                )
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    prefetch=[
                        models.Prefetch(
                            query=dense_vec,
                            using="dense",
                            limit=p_limit,
                            filter=query_filter,
                        ),
                        models.Prefetch(
                            query=sparse_vec,
                            using="bm25",
                            limit=p_limit,
                            filter=query_filter,
                        ),
                    ],
                    query=models.FusionQuery(fusion=fusion_algo),
                    limit=limit,
                    score_threshold=score_threshold,
                    with_payload=True,
                )
            else:
                raise ValueError(f"Unknown retrieval mode: {mode}")

            return self._points_to_search_results(response.points)
        except ValueError:
            raise
        except Exception as exc:
            logger.warning(
                "Qdrant server unavailable (%s). Falling back to in-memory corpus.",
                exc,
            )
            return self._search_in_memory_fallback(cleaned, limit=limit)

    async def search_async(
        self,
        query: str,
        mode: RetrievalMode = RetrievalMode.HYBRID_RRF,
        top_k: int | None = None,
        prefetch_limit: int | None = None,
        executor: Executor | None = None,
    ) -> tuple[list[SearchResult], float, float]:
        """Execute non-blocking asynchronous hybrid search using ThreadPoolExecutor for embeddings.

        Returns:
            Tuple (stage1_results, embedding_ms, qdrant_hybrid_ms).
        """
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty.")

        limit = int(top_k or self.cfg.retrieval_top_k)
        p_limit = int(prefetch_limit or max(limit, self.cfg.prefetch_limit))

        loop = asyncio.get_running_loop()
        t_emb_start = time.perf_counter()
        dense_vec, sparse_vec = await loop.run_in_executor(
            executor, self.embed_query_both, cleaned, mode
        )
        embedding_ms = (time.perf_counter() - t_emb_start) * 1000.0

        t_qdrant_start = time.perf_counter()
        try:
            if mode == "dense" and dense_vec is not None:
                response = await self.async_client.query_points(
                    collection_name=self.collection_name,
                    query=dense_vec,
                    using="dense",
                    limit=limit,
                    with_payload=True,
                )
            elif mode == "bm25" and sparse_vec is not None:
                response = await self.async_client.query_points(
                    collection_name=self.collection_name,
                    query=sparse_vec,
                    using="bm25",
                    limit=limit,
                    with_payload=True,
                )
            elif (
                mode in ("hybrid_rrf", "hybrid_dbsf")
                and dense_vec is not None
                and sparse_vec is not None
            ):
                fusion_algo = (
                    models.Fusion.RRF if mode == "hybrid_rrf" else models.Fusion.DBSF
                )
                response = await self.async_client.query_points(
                    collection_name=self.collection_name,
                    prefetch=[
                        models.Prefetch(
                            query=dense_vec,
                            using="dense",
                            limit=p_limit,
                        ),
                        models.Prefetch(
                            query=sparse_vec,
                            using="bm25",
                            limit=p_limit,
                        ),
                    ],
                    query=models.FusionQuery(fusion=fusion_algo),
                    limit=limit,
                    with_payload=True,
                )
            else:
                raise ValueError(f"Unknown retrieval mode: {mode}")

            results = self._points_to_search_results(response.points)
        except ValueError:
            raise
        except Exception as exc:
            logger.debug("In-memory fallback triggered in search_async: %s", exc)
            results = self._search_in_memory_fallback(cleaned, limit=limit)

        qdrant_ms = (time.perf_counter() - t_qdrant_start) * 1000.0
        return results, round(embedding_ms, 3), round(qdrant_ms, 3)

    def retrieve_and_rerank(
        self,
        query: str,
        reranker: CrossEncoderReranker,
        mode: RetrievalMode = RetrievalMode.HYBRID_RRF,
        candidates_k: int = 50,
        final_top_k: int = 10,
    ) -> tuple[list[SearchResult], RerankResponse, float]:
        """Synchronous two-stage retrieval and reranking pipeline."""
        t0 = time.perf_counter()
        stage1_candidates = self.search(
            query=query,
            mode=mode,
            top_k=candidates_k,
            prefetch_limit=max(candidates_k, self.cfg.prefetch_limit),
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        rerank_response = reranker.rerank(
            query=query,
            candidates=stage1_candidates,
            top_k=final_top_k,
        )
        return stage1_candidates, rerank_response, retrieval_ms

    async def close(self) -> None:
        """Gracefully close active Qdrant client network connections."""
        try:
            await self.async_client.close()
        except Exception:
            pass
        try:
            self.client.close()
        except Exception:
            pass


def retrieve_and_rerank(
    query: str,
    collection_name: str | None = None,
    mode: RetrievalMode = RetrievalMode.HYBRID_RRF,
    prefetch_limit: int = 50,
    top_k: int = 10,
    reranker_backend: str | None = None,
    cfg: TensorRAGSettings = settings,
) -> tuple[list[SearchResult], RerankResponse, float]:
    """High-level synchronous entry point for two-stage retrieval and reranking."""
    retriever = HybridRetriever(cfg=cfg)
    reranker = CrossEncoderReranker.from_settings(
        cfg=cfg, backend_override=reranker_backend, use_cache=True
    )
    return retriever.retrieve_and_rerank(
        query=query,
        reranker=reranker,
        mode=mode,
        candidates_k=prefetch_limit,
        final_top_k=top_k,
    )
