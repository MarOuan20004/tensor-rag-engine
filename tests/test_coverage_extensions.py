"""Extended unit tests covering fallback behaviors, edge cases, and runtime states."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tensor_rag.api import (
    EngineRuntimeState,
    FallbackLexicalCrossEncoderBackend,
    _execute_retrieval_and_rerank_async,
    _load_initial_reranker,
)
from tensor_rag.config import TensorRAGSettings
from tensor_rag.generator import GroundedLLMGenerator, verify_citations
from tensor_rag.reranker_onnx import (
    CrossEncoderReranker,
    ONNXRuntimeBackend,
)
from tensor_rag.retrieval import DEFAULT_FALLBACK_CORPUS, HybridRetriever
from tensor_rag.schemas import CitationItem, DocumentChunk, QueryRequest


def test_fallback_lexical_backend() -> None:
    backend = FallbackLexicalCrossEncoderBackend()
    assert backend.backend_name == "fallback_lexical_ce"
    pairs = [("hello world", "hello beautiful world"), ("foo", "bar baz")]
    scores = backend.score_pairs(pairs)
    assert len(scores) == 2
    assert scores[0] > scores[1]


def test_load_initial_reranker_fallbacks(tmp_path: Path) -> None:
    cfg = TensorRAGSettings(
        reranker_models_dir=tmp_path / "empty_dir",
        reranker_backend="onnx_int8_dynamic",
    )
    # Should fall back gracefully to pytorch or lexical backend
    reranker = _load_initial_reranker(cfg)
    assert reranker is not None


@pytest.mark.asyncio
async def test_query_cache_hit_and_eviction() -> None:
    cfg = TensorRAGSettings(
        enable_query_cache=True,
        query_cache_max_size=16,
        cpu_pool_max_workers=1,
    )
    retriever = HybridRetriever(
        cfg=cfg, fallback_corpus=DEFAULT_FALLBACK_CORPUS, load_embedders=False
    )
    backend = FallbackLexicalCrossEncoderBackend()
    reranker = CrossEncoderReranker(backend=backend)
    generator = GroundedLLMGenerator(cfg=cfg)
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=1)
    state = EngineRuntimeState(
        cfg=cfg,
        retriever=retriever,
        default_reranker=reranker,
        generator=generator,
        cpu_pool=pool,
    )

    req1 = QueryRequest(query="test cache query", candidates_k=2, top_k=2)
    # 1st call -> Cache miss
    _, resp1, emb1, qdr1, rk1, ttft1 = await _execute_retrieval_and_rerank_async(state, req1)
    # 2nd call -> Cache hit
    _, resp2, emb2, qdr2, rk2, ttft2 = await _execute_retrieval_and_rerank_async(state, req1)
    assert emb2 == 0.0
    assert qdr2 == 0.0
    assert rk2 == 0.0
    assert resp1.backend_name == resp2.backend_name

    # Add queries to test cache
    for i in range(18):
        req_i = QueryRequest(query=f"query number {i}", candidates_k=2, top_k=2)
        await _execute_retrieval_and_rerank_async(state, req_i)

    assert len(state.query_cache) <= 16

    await retriever.close()
    pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_generator_abstention_and_empty_citations() -> None:
    cfg = TensorRAGSettings(llm_provider="deterministic_extractive")
    gen = GroundedLLMGenerator(cfg=cfg)

    # When citations is empty, generator outputs ABSTAIN_MARKER
    tokens = [tok async for tok in gen.stream_tokens("any question", [])]
    assert len(tokens) == 1
    assert "ABSTAIN" in tokens[0]

    answer = await gen.generate_full("any question", [])
    assert "ABSTAIN" in answer
    cited_ids, all_valid, abstained = verify_citations(answer, [])
    assert abstained is True
    assert all_valid is True


@pytest.mark.asyncio
async def test_generator_openai_compatible_mode() -> None:
    cfg = TensorRAGSettings(
        llm_provider="openai_compatible",
        llm_api_base_url="http://fake-llm:8000/v1",
        llm_model_name="mock-model",
    )
    gen = GroundedLLMGenerator(cfg=cfg)
    citations = [
        CitationItem(
            citation_id="[Doc 1]",
            doc_id="d1",
            title="Title 1",
            excerpt="Text 1",
            initial_rank=1,
            final_rank=1,
            rank_delta=0,
            rerank_score=2.0,
        )
    ]

    class FakeResponse:
        def raise_for_status(self) -> None:
            pass

        async def aiter_lines(self):
            lines = [
                'data: {"choices": [{"delta": {"content": "Hello "}}]}',
                'data: {"choices": [{"delta": {"content": "[Doc 1] world!"}}]}',
                "data: [DONE]",
            ]
            for line in lines:
                yield line

    class FakeStreamContext:
        async def __aenter__(self):
            return FakeResponse()

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            pass

    with patch("httpx.AsyncClient.stream", return_value=FakeStreamContext()):
        tokens = [tok async for tok in gen.stream_tokens("test query", citations)]
        assert "".join(tokens) == "Hello [Doc 1] world!"


def test_retrieval_in_memory_fallback_and_retrieve_and_rerank() -> None:
    cfg = TensorRAGSettings()
    corpus = [
        DocumentChunk(
            doc_id="c1",
            title="Qdrant RRF",
            text="Reciprocal rank fusion in vector search.",
        ),
        DocumentChunk(
            doc_id="c2",
            title="PyTorch Training",
            text="Backpropagation in deep neural networks.",
        ),
    ]
    retriever = HybridRetriever(cfg=cfg, fallback_corpus=corpus, load_embedders=False)
    results = retriever._search_in_memory_fallback("vector search", limit=2)
    assert len(results) == 2
    assert results[0].doc_id == "c1"

    # Backward compatible retrieve_and_rerank
    reranker = CrossEncoderReranker(backend=FallbackLexicalCrossEncoderBackend())
    cands, rerank_resp, r_ms = retriever.retrieve_and_rerank(
        query="vector search",
        reranker=reranker,
        # pyrefly: ignore[bad-argument-type]
        mode="hybrid_rrf",
        candidates_k=2,
        final_top_k=2,
    )
    assert len(rerank_resp.results) <= 2
    assert r_ms >= 0.0


def test_onnx_backends_score_pairs() -> None:
    cfg = TensorRAGSettings()

    onnx_fp32_path = cfg.reranker_models_dir / "model_fp32.onnx"
    onnx_int8_path = cfg.reranker_models_dir / "model_int8_dynamic.onnx"

    if onnx_fp32_path.is_file():
        backend_fp32 = ONNXRuntimeBackend(
            model_dir=cfg.reranker_models_dir,
            onnx_filename="model_fp32.onnx",
            backend_name="onnx_fp32",
            max_length=64,
            intra_op_num_threads=1,
        )
        pairs = [("What is RRF?", "Reciprocal rank fusion merges dense and sparse results.")]
        scores = backend_fp32.score_pairs(pairs, batch_size=1)
        assert len(scores) == 1

    if onnx_int8_path.is_file():
        backend_int8 = ONNXRuntimeBackend(
            model_dir=cfg.reranker_models_dir,
            onnx_filename="model_int8_dynamic.onnx",
            backend_name="onnx_int8_dynamic",
            max_length=64,
            intra_op_num_threads=1,
        )
        pairs = [("What is RRF?", "Reciprocal rank fusion merges dense and sparse results.")]
        scores = backend_int8.score_pairs(pairs, batch_size=1)
        assert len(scores) == 1
