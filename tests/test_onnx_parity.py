"""Numerical parity and Spearman rank correlation tests: PyTorch FP32 vs ONNX FP32 vs ONNX INT8.

Prerequisites:
    python scripts/quantize_models.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.benchmark_reranker import (
    build_benchmark_dataset,
    compute_ndcg_at_k,
    safe_spearman_per_query,
)
from tensor_rag.config import settings
from tensor_rag.reranker_onnx import (
    CrossEncoderReranker,
    ONNXRuntimeBackend,
    PyTorchFP32Backend,
)
from tensor_rag.schemas import RerankCandidate

MODELS_DIR: Path = settings.reranker_models_dir
HAS_ONNX_ARTIFACTS: bool = (
    (MODELS_DIR / "model_fp32.onnx").is_file()
    and (MODELS_DIR / "model_int8_dynamic.onnx").is_file()
    and (MODELS_DIR / "model_int8_static.onnx").is_file()
)


@pytest.mark.integration
@pytest.mark.skipif(
    not HAS_ONNX_ARTIFACTS,
    reason="ONNX model artifacts missing. Run first: python scripts/quantize_models.py",
)
def test_pytorch_fp32_vs_onnx_fp32_numerical_parity() -> None:
    """Verify that ONNX FP32 export matches PyTorch FP32 logits within < 1e-4 tolerance."""
    pt_backend = PyTorchFP32Backend(
        model_name_or_path=settings.reranker_model_name,
        max_length=128,
        cache_dir=settings.cache_dir,
    )
    ort_fp32_backend = ONNXRuntimeBackend(
        model_dir=MODELS_DIR,
        onnx_filename="model_fp32.onnx",
        backend_name="onnx_fp32",
        max_length=128,
        intra_op_num_threads=settings.ort_intra_op_threads,
    )

    sample_pairs = [
        (
            "How does Reciprocal Rank Fusion merge dense and BM25 rankings ?",
            "RRF computes sum (1 / (60 + rank_i ) ) across dense HNSW and sparse BM25 results .",
        ),
        (
            "How does Reciprocal Rank Fusion merge dense and BM25 rankings ?",
            "Configure PostgreSQL connection pooling in SQLAlchemy .",
        ),
        (
            "Why use ONNX Runtime INT8 quantization on CPU ?",
            "INT8 quantization accelerates matrix multiplications via MatMulInteger on CPU .",
        ),
        (
            "Why use ONNX Runtime INT8 quantization on CPU ?",
            "CSS flexbox layout alignment properties in modern web browsers .",
        ),
    ]

    pt_scores = pt_backend.score_pairs(sample_pairs, batch_size=2)
    ort_scores = ort_fp32_backend.score_pairs(sample_pairs, batch_size=2)

    assert pt_scores.shape == (4,)
    assert ort_scores.shape == (4,)
    max_diff = float(np.max(np.abs(pt_scores - ort_scores)))
    assert max_diff < 1e-4, f"PyTorch FP32 vs ONNX FP32 divergence too high: {max_diff:.6e}"

    # Relevant passage must have strictly higher logit than distractor passage
    assert ort_scores[0] > ort_scores[1]
    assert ort_scores[2] > ort_scores[3]


@pytest.mark.integration
@pytest.mark.skipif(
    not HAS_ONNX_ARTIFACTS,
    reason="ONNX model artifacts missing. Run first: python scripts/quantize_models.py",
)
def test_int8_spearman_rank_correlation_and_ndcg_preservation_on_50_queries() -> None:
    """Verify across 50 queries that Spearman rho > 0.95 and NDCG@10 degradation is < 1.0 point."""
    dataset = build_benchmark_dataset(num_queries=50, candidates_per_query=30)

    reranker_fp32 = CrossEncoderReranker.from_settings(
        backend_override="pytorch_fp32", use_cache=True
    )
    reranker_int8_dyn = CrossEncoderReranker.from_settings(
        backend_override="onnx_int8_dynamic", use_cache=True
    )

    spearman_rhos: list[float] = []
    ndcg_fp32_list: list[float] = []
    ndcg_int8_list: list[float] = []
    ndcg_stage1_list: list[float] = []

    for item in dataset:
        cands = [RerankCandidate.model_validate(c) for c in item["candidates"]]
        qrels = item["qrels"]

        stage1_ids = [c.doc_id for c in cands]
        ndcg_stage1_list.append(compute_ndcg_at_k(stage1_ids, qrels, k=10))

        resp_fp32 = reranker_fp32.rerank(query=item["query"], candidates=cands, top_k=30)
        resp_int8 = reranker_int8_dyn.rerank(query=item["query"], candidates=cands, top_k=30)

        ndcg_fp32_list.append(
            compute_ndcg_at_k([r.doc_id for r in resp_fp32.results], qrels, k=10)
        )
        ndcg_int8_list.append(
            compute_ndcg_at_k([r.doc_id for r in resp_int8.results], qrels, k=10)
        )

        map_fp32 = {r.initial_rank: r.rerank_score for r in resp_fp32.results}
        map_int8 = {r.initial_rank: r.rerank_score for r in resp_int8.results}
        vec_fp32 = np.array([map_fp32[i] for i in range(1, 31)], dtype=np.float32)
        vec_int8 = np.array([map_int8[i] for i in range(1, 31)], dtype=np.float32)

        spearman_rhos.append(safe_spearman_per_query(vec_fp32, vec_int8))

    mean_rho = float(np.mean(spearman_rhos))
    mean_ndcg_stage1 = float(np.mean(ndcg_stage1_list))
    mean_ndcg_fp32 = float(np.mean(ndcg_fp32_list))
    mean_ndcg_int8 = float(np.mean(ndcg_int8_list))
    ndcg_drop_points = (mean_ndcg_fp32 - mean_ndcg_int8) * 100.0

    # Quality Gate: Spearman rank correlation rho > 0.95 across 50 queries
    assert mean_rho > 0.95, f"Insufficient Spearman rank correlation: {mean_rho:.4f} <= 0.95"

    # Quality Gate: NDCG@10 degradation < 1.0 percentage point
    assert ndcg_drop_points < 1.0, (
        f"Excessive NDCG@10 degradation in INT8: -{ndcg_drop_points:.2f} points "
        f"(FP32={mean_ndcg_fp32:.4f}, INT8={mean_ndcg_int8:.4f})"
    )

    # Re-ranking must significantly improve Stage 1 NDCG@10
    assert mean_ndcg_int8 > mean_ndcg_stage1
