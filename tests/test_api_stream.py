"""Integration tests for FastAPI microservice, SSE streaming, and concurrency."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import numpy as np
import pytest

from tensor_rag import __version__
from tensor_rag.api import EngineRuntimeState, create_app
from tensor_rag.config import settings
from tensor_rag.generator import GroundedLLMGenerator, verify_citations
from tensor_rag.reranker_onnx import BaseCrossEncoderBackend, CrossEncoderReranker
from tensor_rag.retrieval import DEFAULT_FALLBACK_CORPUS, HybridRetriever
from tensor_rag.schemas import CitationItem


class SimulatedCPUBoundBackend(BaseCrossEncoderBackend):
    """Backend simulant un appel C++ ONNX de 35 ms qui relache le GIL (time.sleep)."""

    def __init__(self, sleep_sec: float = 0.035) -> None:
        self.backend_name = "simulated_onnx_int8"
        self.model_name_or_path = "mock/onnx-int8"
        self.max_length = 256
        self.sleep_sec = sleep_sec

    def score_pairs(self, pairs: Sequence[tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        if self.sleep_sec > 0:
            time.sleep(self.sleep_sec)
        scores: list[float] = []
        for q, d in pairs:
            overlap = len(set(q.lower().split()).intersection(set(d.lower().split())))
            scores.append(float(overlap) * 2.0)
        return np.asarray(scores, dtype=np.float32)


def _build_test_app(
    sleep_sec: float = 0.0, pool_workers: int = 4
) -> tuple[Any, ThreadPoolExecutor]:
    cfg = settings.model_copy(
        update={
            "cpu_pool_max_workers": pool_workers,
            "llm_provider": "deterministic_extractive",
            "enable_query_cache": False,
        }
    )
    pool = ThreadPoolExecutor(max_workers=pool_workers)
    retriever = HybridRetriever(
        cfg=cfg, fallback_corpus=DEFAULT_FALLBACK_CORPUS, load_embedders=False
    )
    reranker = CrossEncoderReranker(
        backend=SimulatedCPUBoundBackend(sleep_sec=sleep_sec),
        batch_size=16,
        top_k=5,
        length_sort=True,
    )
    generator = GroundedLLMGenerator(cfg=cfg)
    state = EngineRuntimeState(
        cfg=cfg,
        retriever=retriever,
        default_reranker=reranker,
        generator=generator,
        cpu_pool=pool,
    )
    return create_app(cfg=cfg, custom_state=state), pool


@pytest.mark.asyncio
async def test_sse_stream_event_order_and_citations_ttft() -> None:
    """Verifie que POST /v1/query/stream emet 'citations' en 1er, puis 'token', puis 'done'."""
    app, pool = _build_test_app(sleep_sec=0.005, pool_workers=2)
    transport = httpx.ASGITransport(app=app)

    events: list[tuple[str, dict[str, Any]]] = []
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with client.stream(
                "POST",
                "/v1/query/stream",
                json={
                    "query": "How does Qdrant Reciprocal Rank Fusion combine dense and BM25?",
                    "retrieval_mode": "hybrid_rrf",
                    "candidates_k": 6,
                    "top_k": 3,
                    "generate_answer": True,
                },
            ) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers["content-type"]

                curr_event = ""
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        curr_event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        payload = json.loads(line.split(":", 1)[1].strip())
                        events.append((curr_event, payload))
    finally:
        pool.shutdown(wait=True)

    assert len(events) >= 3
    first_event_name, first_payload = events[0]
    assert first_event_name == "citations"
    assert first_payload["retrieval_ttft_ms"] > 0.0
    assert len(first_payload["citations"]) == 3
    assert first_payload["citations"][0]["citation_id"] == "[Doc 1]"

    token_events = [p for name, p in events if name == "token"]
    assert len(token_events) >= 3

    last_event_name, last_payload = events[-1]
    assert last_event_name == "done"
    assert last_payload["all_citations_valid"] is True
    assert len(last_payload["cited_doc_ids"]) >= 1
    assert "[Doc 1]" in last_payload["answer"]


@pytest.mark.asyncio
async def test_10_concurrent_requests_do_not_block_asyncio_event_loop() -> None:
    """Verifie que 10 requetes concurrentes s'executent en parallele dans le ThreadPoolExecutor."""
    app, pool = _build_test_app(sleep_sec=0.040, pool_workers=4)
    transport = httpx.ASGITransport(app=app)

    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            t0 = time.perf_counter()
            tasks = [
                client.post(
                    "/v1/query",
                    json={
                        "query": f"Why offload ONNX Runtime inference to ThreadPoolExecutor #{i}?",
                        "retrieval_mode": "hybrid_rrf",
                        "candidates_k": 6,
                        "top_k": 2,
                        "generate_answer": True,
                    },
                )
                for i in range(10)
            ]
            responses = await asyncio.gather(*tasks)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            for r in responses:
                assert r.status_code == 200
                body = r.json()
                assert body["all_citations_valid"] is True
                assert body["latency_breakdown"]["rerank_ms"] >= 35.0

            # With 4 pool workers and 10 queries of 40ms, duration is around 3 * 40ms ~ 120ms
            # If the event loop were blocked sequentially, it would take > 400ms.
            assert elapsed_ms < 350.0, f"Event loop bloque : {elapsed_ms:.1f} ms >= 350 ms"
    finally:
        pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_sync_query_endpoint_and_validation_errors() -> None:
    """Verifie GET /health, POST /v1/query et les erreurs de validation HTTP 422."""
    app, pool = _build_test_app(sleep_sec=0.0, pool_workers=2)
    transport = httpx.ASGITransport(app=app)

    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            h_resp = await client.get("/health")
            assert h_resp.status_code == 200
            assert h_resp.json()["version"] == __version__

            bad_resp = await client.post("/v1/query", json={"query": "a", "top_k": 0})
            assert bad_resp.status_code == 422
    finally:
        pool.shutdown(wait=True)


def test_citation_verifier_detects_hallucinated_document_numbers() -> None:
    """Verifie que verify_citations rejette une citation [Doc 9] hors bornes."""
    citations = [
        CitationItem(
            citation_id="[Doc 1]",
            doc_id="doc_1",
            title="Titre 1",
            excerpt="Contenu 1",
            initial_rank=2,
            final_rank=1,
            rank_delta=1,
            rerank_score=4.2,
        )
    ]

    valid_ids, is_valid, abstained = verify_citations(
        "The system uses RRF fusion [Doc 1].", citations
    )
    assert is_valid is True
    assert abstained is False
    assert valid_ids == ["doc_1"]

    _, is_valid_hallucinated, _ = verify_citations(
        "The system uses RRF fusion [Doc 1] and quantum caching [Doc 9].", citations
    )
    assert is_valid_hallucinated is False
