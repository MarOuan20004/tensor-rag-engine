"""Asynchronous FastAPI microservice for two-stage hybrid retrieval and cross-encoder reranking."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from tensor_rag import __version__
from tensor_rag.config import TensorRAGSettings, settings
from tensor_rag.generator import (
    GroundedLLMGenerator,
    build_citations_from_reranked,
    verify_citations,
)
from tensor_rag.reranker_onnx import (
    BaseCrossEncoderBackend,
    CrossEncoderReranker,
    ModelArtifactNotFoundError,
)
from tensor_rag.retrieval import HybridRetriever
from tensor_rag.schemas import (
    CitationsEventPayload,
    DoneEventPayload,
    HealthResponse,
    LatencyBreakdown,
    QueryRequest,
    QuerySyncResponse,
    RerankResponse,
    TokenEventPayload,
)
from tensor_rag.ui import CHAT_HTML

logger = logging.getLogger(__name__)


class FallbackLexicalCrossEncoderBackend(BaseCrossEncoderBackend):
    """Lightweight lexical fallback backend when neural weights are unavailable offline."""

    def __init__(self) -> None:
        import numpy as np

        self._np = np
        self.backend_name = "fallback_lexical_ce"
        self.model_name_or_path = "builtin/lexical-cross-encoder"
        self.max_length = 256

    def score_pairs(self, pairs: Any, batch_size: int = 32) -> Any:
        scores: list[float] = []
        for q, d in pairs:
            q_set = set(str(q).lower().split())
            d_set = set(str(d).lower().split())
            overlap = len(q_set.intersection(d_set))
            scores.append(float(overlap) * 1.8 - 0.0005 * len(str(d)))
        return self._np.asarray(scores, dtype=self._np.float32)


class EngineRuntimeState:
    """Shared runtime state initialized during FastAPI application lifespan."""

    def __init__(
        self,
        cfg: TensorRAGSettings,
        retriever: HybridRetriever,
        default_reranker: CrossEncoderReranker,
        generator: GroundedLLMGenerator,
        cpu_pool: ThreadPoolExecutor,
    ) -> None:
        self.cfg = cfg
        self.retriever = retriever
        self.default_reranker = default_reranker
        self.generator = generator
        self.cpu_pool = cpu_pool
        self.rerankers_by_name: dict[str, CrossEncoderReranker] = {
            default_reranker.backend.backend_name: default_reranker
        }
        self.query_cache: OrderedDict[str, tuple[list[Any], RerankResponse]] = OrderedDict()

    def get_reranker(self, backend_override: str | None = None) -> CrossEncoderReranker:
        """Return requested cross-encoder reranker, reusing cached in-memory sessions."""
        if not backend_override or backend_override == self.default_reranker.backend.backend_name:
            return self.default_reranker

        if backend_override in self.rerankers_by_name:
            return self.rerankers_by_name[backend_override]

        reranker = CrossEncoderReranker.from_settings(
            cfg=self.cfg, backend_override=backend_override, use_cache=True
        )
        self.rerankers_by_name[backend_override] = reranker
        return reranker


def _load_initial_reranker(cfg: TensorRAGSettings) -> CrossEncoderReranker:
    """Load configured cross-encoder with graceful fallback if ONNX artifacts are missing."""
    try:
        return CrossEncoderReranker.from_settings(cfg=cfg, use_cache=True)
    except ModelArtifactNotFoundError as exc:
        logger.warning(
            "ONNX artifact not found (%s). Falling back to pytorch_fp32...", exc
        )
        try:
            return CrossEncoderReranker.from_settings(
                cfg=cfg, backend_override="pytorch_fp32", use_cache=True
            )
        except Exception as pt_exc:
            logger.warning(
                "Failed to load pytorch_fp32 (%s). Using fallback lexical backend.",
                pt_exc,
            )
            return CrossEncoderReranker(
                backend=FallbackLexicalCrossEncoderBackend(),
                batch_size=cfg.reranker_batch_size,
                top_k=cfg.reranker_top_k,
                length_sort=cfg.reranker_length_sort,
            )
    except Exception as exc:
        logger.warning("Falling back to lexical backend due to error: %s", exc)
        return CrossEncoderReranker(
            backend=FallbackLexicalCrossEncoderBackend(),
            batch_size=cfg.reranker_batch_size,
            top_k=cfg.reranker_top_k,
            length_sort=cfg.reranker_length_sort,
        )


def format_sse_event(event_name: str, payload: dict[str, Any]) -> str:
    """Format a JSON payload into a W3C Server-Sent Events (SSE) data frame."""
    json_data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event_name}\ndata: {json_data}\n\n"


async def _execute_retrieval_and_rerank_async(
    state: EngineRuntimeState, req: QueryRequest
) -> tuple[list[Any], RerankResponse, float, float, float, float]:
    """Execute Stage 1 (Hybrid Retrieval) and Stage 2 (Cross-Encoder Rerank) non-blockingly."""
    t_start = time.perf_counter()
    reranker = state.get_reranker(req.reranker_backend)
    cache_key = (
        f"{req.query.strip()}|{req.retrieval_mode}|{req.candidates_k}|"
        f"{req.top_k}|{reranker.backend.backend_name}"
    )

    if state.cfg.enable_query_cache and cache_key in state.query_cache:
        stage1_cands, cached_rerank = state.query_cache[cache_key]
        ttft_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        return stage1_cands, cached_rerank, 0.0, 0.0, 0.0, ttft_ms

    stage1_cands, embedding_ms, qdrant_ms = await state.retriever.search_async(
        query=req.query,
        mode=req.retrieval_mode,
        top_k=req.candidates_k,
        prefetch_limit=max(req.candidates_k, state.cfg.prefetch_limit),
        executor=state.cpu_pool,
    )

    loop = asyncio.get_running_loop()
    rerank_resp: RerankResponse = await loop.run_in_executor(
        state.cpu_pool,
        reranker.rerank,
        req.query,
        stage1_cands,
        req.top_k,
    )

    if state.cfg.enable_query_cache:
        state.query_cache[cache_key] = (stage1_cands, rerank_resp)
        if len(state.query_cache) > state.cfg.query_cache_max_size:
            state.query_cache.popitem(last=False)

    retrieval_ttft_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
    return (
        stage1_cands,
        rerank_resp,
        embedding_ms,
        qdrant_ms,
        rerank_resp.rerank_latency_ms,
        retrieval_ttft_ms,
    )


def create_app(
    cfg: TensorRAGSettings = settings,
    custom_state: EngineRuntimeState | None = None,
) -> FastAPI:
    """FastAPI application factory supporting runtime state injection for testing."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if custom_state is not None:
            app.state.engine = custom_state
            yield
            return

        cpu_pool = ThreadPoolExecutor(
            max_workers=cfg.cpu_pool_max_workers,
            thread_name_prefix="tensor_rag_cpu",
        )
        try:
            retriever = HybridRetriever(cfg=cfg, load_embedders=True)
        except Exception as exc:
            logger.warning("Initializing embedders in fallback mode due to: %s", exc)
            retriever = HybridRetriever(cfg=cfg, load_embedders=False)

        default_reranker = _load_initial_reranker(cfg)
        generator = GroundedLLMGenerator(cfg=cfg)

        app.state.engine = EngineRuntimeState(
            cfg=cfg,
            retriever=retriever,
            default_reranker=default_reranker,
            generator=generator,
            cpu_pool=cpu_pool,
        )
        logger.info(
            "TensorRAG-Engine started (backend=%s, cpu_workers=%d, ort_threads=%d)",
            default_reranker.backend.backend_name,
            cfg.cpu_pool_max_workers,
            cfg.ort_intra_op_threads,
        )
        try:
            yield
        finally:
            await retriever.close()
            cpu_pool.shutdown(wait=True)

    app = FastAPI(
        title="TensorRAG-Engine API",
        version=__version__,
        description=(
            "Low-Latency Hybrid Search (Qdrant Dense + BM25 RRF) & ONNX Runtime INT8 "
            "Cross-Encoder Re-ranking Microservice with Server-Sent Events (SSE)."
        ),
        lifespan=lifespan,
    )
    if custom_state is not None:
        app.state.engine = custom_state

    @app.get("/", response_class=HTMLResponse, tags=["System"], include_in_schema=False)
    async def index() -> HTMLResponse:
        """Sleek dark-glassmorphism chat interface for testing the RAG engine."""
        return HTMLResponse(content=CHAT_HTML)

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check(request: Request) -> HealthResponse:
        state: EngineRuntimeState = request.app.state.engine
        qdrant_ok = True
        try:
            await state.retriever.async_client.get_collections()
        except Exception:
            qdrant_ok = False

        return HealthResponse(
            status="ok" if qdrant_ok else "degraded",
            version=__version__,
            qdrant_connected=qdrant_ok,
            active_reranker_backend=state.default_reranker.backend.backend_name,
            cpu_pool_workers=state.cfg.cpu_pool_max_workers,
            ort_intra_op_threads=state.cfg.ort_intra_op_threads,
        )

    @app.post("/v1/query", response_model=QuerySyncResponse, tags=["RAG"])
    async def query_sync_endpoint(req: QueryRequest, request: Request) -> QuerySyncResponse:
        """Synchronous JSON endpoint returning verified citations, answer, and latency breakdown."""
        state: EngineRuntimeState = request.app.state.engine
        t_total_start = time.perf_counter()

        try:
            (
                _,
                rerank_resp,
                embedding_ms,
                qdrant_ms,
                rerank_ms,
                retrieval_ttft_ms,
            ) = await _execute_retrieval_and_rerank_async(state, req)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            msg = f"RAG engine execution error: {exc}"
            raise HTTPException(status_code=503, detail=msg) from exc

        citations = build_citations_from_reranked(rerank_resp.results)

        t_gen_start = time.perf_counter()
        if req.generate_answer:
            answer = await state.generator.generate_full(req.query, citations)
            cited_ids, all_valid, abstained = verify_citations(answer, citations)
        else:
            answer = ""
            cited_ids, all_valid, abstained = [], True, False
        generation_ms = round((time.perf_counter() - t_gen_start) * 1000.0, 3)
        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 3)

        breakdown = LatencyBreakdown(
            embedding_ms=embedding_ms,
            qdrant_hybrid_ms=qdrant_ms,
            rerank_ms=rerank_ms,
            retrieval_ttft_ms=retrieval_ttft_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
        )

        return QuerySyncResponse(
            query=req.query,
            retrieval_mode=req.retrieval_mode,
            reranker_backend=rerank_resp.backend_name,
            answer=answer,
            cited_doc_ids=cited_ids,
            all_citations_valid=all_valid,
            abstained=abstained,
            citations=citations,
            latency_breakdown=breakdown,
        )

    @app.post("/v1/query/stream", tags=["RAG"])
    async def query_stream_sse_endpoint(
        req: QueryRequest, request: Request
    ) -> StreamingResponse:
        """Server-Sent Events (SSE) streaming endpoint emitting citations upfront before tokens."""
        state: EngineRuntimeState = request.app.state.engine

        async def event_generator() -> AsyncIterator[str]:
            t_total_start = time.perf_counter()
            (
                _,
                rerank_resp,
                embedding_ms,
                qdrant_ms,
                rerank_ms,
                retrieval_ttft_ms,
            ) = await _execute_retrieval_and_rerank_async(state, req)

            citations = build_citations_from_reranked(rerank_resp.results)

            initial_breakdown = LatencyBreakdown(
                embedding_ms=embedding_ms,
                qdrant_hybrid_ms=qdrant_ms,
                rerank_ms=rerank_ms,
                retrieval_ttft_ms=retrieval_ttft_ms,
                generation_ms=0.0,
                total_ms=retrieval_ttft_ms,
            )

            citations_event = CitationsEventPayload(
                query=req.query,
                retrieval_mode=req.retrieval_mode,
                reranker_backend=rerank_resp.backend_name,
                retrieval_ttft_ms=retrieval_ttft_ms,
                latency_breakdown=initial_breakdown,
                citations=citations,
            )
            yield format_sse_event("citations", citations_event.model_dump())

            t_gen_start = time.perf_counter()
            collected_tokens: list[str] = []
            if req.generate_answer:
                token_idx = 0
                async for tok in state.generator.stream_tokens(req.query, citations):
                    collected_tokens.append(tok)
                    tok_payload = TokenEventPayload(token=tok, index=token_idx)
                    yield format_sse_event("token", tok_payload.model_dump())
                    token_idx += 1

            generation_ms = round((time.perf_counter() - t_gen_start) * 1000.0, 3)
            total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 3)
            full_answer = "".join(collected_tokens)

            if req.generate_answer:
                cited_ids, all_valid, abstained = verify_citations(full_answer, citations)
            else:
                cited_ids, all_valid, abstained = [], True, False

            final_breakdown = LatencyBreakdown(
                embedding_ms=embedding_ms,
                qdrant_hybrid_ms=qdrant_ms,
                rerank_ms=rerank_ms,
                retrieval_ttft_ms=retrieval_ttft_ms,
                generation_ms=generation_ms,
                total_ms=total_ms,
            )

            done_event = DoneEventPayload(
                answer=full_answer,
                cited_doc_ids=cited_ids,
                all_citations_valid=all_valid,
                abstained=abstained,
                latency_breakdown=final_breakdown,
            )
            yield format_sse_event("done", done_event.model_dump())

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
