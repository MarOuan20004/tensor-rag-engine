"""Cross-Encoder reranking module supporting PyTorch FP32, ONNX FP32, and ONNX INT8.

Implements Stage 2 re-ranking for TensorRAG-Engine:
- PyTorch FP32 baseline backend (AutoModelForSequenceClassification).
- High-performance ONNX Runtime backend (FP32, dynamic INT8, static INT8 QDQ).
- Dynamic batching with length sorting to minimize padding overhead.
- Cached session registry to avoid reloading model weights between queries.
"""

from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from tensor_rag.config import TensorRAGSettings, settings
from tensor_rag.schemas import (
    RerankCandidate,
    RerankedDocument,
    RerankResponse,
    SearchResult,
)

logger = logging.getLogger(__name__)


class RerankerInferenceError(RuntimeError):
    """Raised when an inference error occurs during cross-encoder scoring."""


class ModelArtifactNotFoundError(FileNotFoundError):
    """Raised when a required ONNX model file is missing."""


def adapt_retrieval_candidates(raw_candidates: Sequence[Any]) -> list[RerankCandidate]:
    """Convert Stage 1 retrieval results into normalized RerankCandidate instances.

    Supports:
    - RerankCandidate (returned as-is)
    - SearchResult / ScoredChunk (Pydantic models)
    - ScoredPoint (Qdrant client native object)
    - dict containing ('doc_id' or 'id') and ('text' or 'content')
    """
    normalized: list[RerankCandidate] = []
    for idx, item in enumerate(raw_candidates, start=1):
        if isinstance(item, RerankCandidate):
            normalized.append(item)
        elif isinstance(item, SearchResult):
            normalized.append(
                RerankCandidate(
                    doc_id=item.doc_id,
                    text=item.text,
                    initial_rank=item.rank,
                    initial_score=item.score,
                    title=item.title,
                    metadata=dict(item.metadata),
                )
            )
        elif isinstance(item, dict):
            payload = dict(item)
            payload.setdefault("initial_rank", idx)
            normalized.append(RerankCandidate.model_validate(payload))
        elif hasattr(item, "id") and hasattr(item, "payload"):
            q_payload = getattr(item, "payload", {}) or {}
            doc_id = str(q_payload.get("doc_id", item.id))
            text = str(q_payload.get("text", q_payload.get("content", "")))
            title = str(q_payload.get("title", ""))
            score = getattr(item, "score", None)
            if not text.strip():
                raise ValueError(
                    f"Candidate point '{doc_id}' at rank {idx} contains empty text."
                )
            normalized.append(
                RerankCandidate(
                    doc_id=doc_id,
                    text=text,
                    initial_rank=idx,
                    initial_score=float(score) if score is not None else None,
                    title=title,
                    metadata={
                        k: v
                        for k, v in q_payload.items()
                        if k not in {"doc_id", "text", "content", "title"}
                    },
                )
            )
        else:
            raise TypeError(
                f"Unsupported candidate type at rank {idx}: {type(item).__name__}. "
                "Expected: RerankCandidate, SearchResult, ScoredPoint, or dict."
            )
    return normalized


class BaseCrossEncoderBackend(ABC):
    """Abstract interface for cross-encoder inference backends."""

    backend_name: str
    model_name_or_path: str
    max_length: int

    @abstractmethod
    def score_pairs(self, pairs: Sequence[tuple[str, str]], batch_size: int) -> np.ndarray:
        """Compute relevance logits for a list of (query, passage) pairs.

        Args:
            pairs: Sequence of (query, passage_text) tuples.
            batch_size: Maximum inference batch size.

        Returns:
            1D float32 NumPy array of shape (len(pairs),).
        """


class PyTorchFP32Backend(BaseCrossEncoderBackend):
    """Reference PyTorch FP32 backend using AutoModelForSequenceClassification."""

    def __init__(
        self,
        model_name_or_path: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        max_length: int = 256,
        device: str = "cpu",
        cache_dir: Path | str | None = None,
        num_threads: int | None = None,
    ) -> None:
        self.backend_name = "pytorch_fp32"
        self.model_name_or_path = str(model_name_or_path)
        self.max_length = int(max_length)
        self.device = torch.device(device)

        if num_threads is not None and num_threads > 0 and self.device.type == "cpu":
            torch.set_num_threads(num_threads)

        cache_str = str(cache_dir) if cache_dir is not None else None
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
            self.model_name_or_path,
            cache_dir=cache_str,
            use_fast=True,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name_or_path,
            cache_dir=cache_str,
            torch_dtype=torch.float32,
        )
        self.model.to(self.device)
        self.model.eval()

    def score_pairs(self, pairs: Sequence[tuple[str, str]], batch_size: int) -> np.ndarray:
        """Execute PyTorch FP32 inference in mini-batches with dynamic padding."""
        if not pairs:
            return np.empty(0, dtype=np.float32)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1 (got {batch_size})")

        all_scores: list[np.ndarray] = []
        queries = [p[0] for p in pairs]
        docs = [p[1] for p in pairs]

        try:
            with torch.inference_mode():
                for start_idx in range(0, len(pairs), batch_size):
                    end_idx = min(start_idx + batch_size, len(pairs))
                    encoded = self.tokenizer(
                        queries[start_idx:end_idx],
                        docs[start_idx:end_idx],
                        padding="longest",
                        truncation="only_second",
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    encoded = {k: v.to(self.device) for k, v in encoded.items()}
                    outputs = self.model(**encoded)
                    logits = outputs.logits
                    if logits.ndim == 2 and logits.shape[1] == 1:
                        batch_scores = logits.squeeze(-1)
                    elif logits.ndim == 2 and logits.shape[1] >= 2:
                        batch_scores = logits[:, -1]
                    else:
                        batch_scores = logits.view(-1)
                    all_scores.append(
                        batch_scores.detach().cpu().numpy().astype(np.float32)
                    )
        except RuntimeError as exc:
            if "truncation" in str(exc).lower() or "sequence length" in str(exc).lower():
                logger.warning(
                    "Query exceeds max_length alone; falling back to truncation='longest_first'."
                )
                return self._score_pairs_longest_first(queries, docs, batch_size)
            raise RerankerInferenceError(
                f"PyTorch FP32 inference failed on batch size {batch_size}: {exc}"
            ) from exc
        except Exception as exc:
            raise RerankerInferenceError(
                f"Unexpected error in PyTorchFP32Backend: {exc}"
            ) from exc

        return np.concatenate(all_scores, axis=0)

    def _score_pairs_longest_first(
        self, queries: list[str], docs: list[str], batch_size: int
    ) -> np.ndarray:
        all_scores: list[np.ndarray] = []
        with torch.inference_mode():
            for start_idx in range(0, len(queries), batch_size):
                end_idx = min(start_idx + batch_size, len(queries))
                encoded = self.tokenizer(
                    queries[start_idx:end_idx],
                    docs[start_idx:end_idx],
                    padding="longest",
                    truncation="longest_first",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                logits = self.model(**encoded).logits.view(-1)
                all_scores.append(logits.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(all_scores, axis=0)


class ONNXRuntimeBackend(BaseCrossEncoderBackend):
    """Optimized CPU backend powered by onnxruntime.InferenceSession (FP32 or INT8)."""

    def __init__(
        self,
        model_dir: Path | str,
        onnx_filename: str = "model.onnx",
        backend_name: str = "onnx_int8_dynamic",
        max_length: int = 256,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        enable_profiling: bool = False,
    ) -> None:
        self.backend_name = backend_name
        self.model_dir = Path(model_dir)
        self.onnx_path = self.model_dir / onnx_filename
        self.model_name_or_path = str(self.onnx_path)
        self.max_length = int(max_length)

        if not self.onnx_path.is_file():
            raise ModelArtifactNotFoundError(
                f"ONNX model file not found: '{self.onnx_path}'. "
                "Run quantization first: python scripts/quantize_models.py"
            )

        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
            str(self.model_dir),
            use_fast=True,
        )

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = int(intra_op_num_threads)
        sess_options.inter_op_num_threads = int(inter_op_num_threads)
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.enable_cpu_mem_arena = True
        sess_options.enable_mem_pattern = True
        sess_options.enable_profiling = bool(enable_profiling)

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        self.input_names: list[str] = [inp.name for inp in self.session.get_inputs()]
        self.output_names: list[str] = [out.name for out in self.session.get_outputs()]

    def score_pairs(self, pairs: Sequence[tuple[str, str]], batch_size: int) -> np.ndarray:
        """Execute ONNX Runtime inference in mini-batches with NumPy int64 arrays."""
        if not pairs:
            return np.empty(0, dtype=np.float32)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1 (got {batch_size})")

        all_scores: list[np.ndarray] = []
        queries = [p[0] for p in pairs]
        docs = [p[1] for p in pairs]

        try:
            for start_idx in range(0, len(pairs), batch_size):
                end_idx = min(start_idx + batch_size, len(pairs))
                try:
                    encoded = self.tokenizer(
                        queries[start_idx:end_idx],
                        docs[start_idx:end_idx],
                        padding="longest",
                        truncation="only_second",
                        max_length=self.max_length,
                        return_tensors="np",
                    )
                except Exception:
                    encoded = self.tokenizer(
                        queries[start_idx:end_idx],
                        docs[start_idx:end_idx],
                        padding="longest",
                        truncation="longest_first",
                        max_length=self.max_length,
                        return_tensors="np",
                    )

                ort_inputs: dict[str, np.ndarray] = {}
                for name in self.input_names:
                    if name in encoded:
                        ort_inputs[name] = np.ascontiguousarray(
                            encoded[name], dtype=np.int64
                        )
                    elif name == "token_type_ids":
                        ort_inputs[name] = np.zeros_like(
                            encoded["input_ids"], dtype=np.int64
                        )

                raw_outputs = self.session.run(self.output_names, ort_inputs)
                logits = np.asarray(raw_outputs[0], dtype=np.float32)

                if logits.ndim == 2 and logits.shape[1] == 1:
                    batch_scores = logits[:, 0]
                elif logits.ndim == 2 and logits.shape[1] >= 2:
                    batch_scores = logits[:, -1]
                else:
                    batch_scores = logits.reshape(-1)

                all_scores.append(batch_scores)
        except Exception as exc:
            raise RerankerInferenceError(
                f"ONNX Runtime inference failed ({self.backend_name}): {exc}"
            ) from exc

        return np.concatenate(all_scores, axis=0)


class CrossEncoderReranker:
    """Reranking orchestrator with dynamic batching, tie-breaking, and session caching."""

    _BACKEND_CACHE: dict[tuple[str, str, int, int], BaseCrossEncoderBackend] = {}

    def __init__(
        self,
        backend: BaseCrossEncoderBackend,
        batch_size: int = 16,
        top_k: int = 10,
        length_sort: bool = True,
        apply_sigmoid: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        self.backend = backend
        self.batch_size = int(batch_size)
        self.top_k = int(top_k)
        self.length_sort = bool(length_sort)
        self.apply_sigmoid = bool(apply_sigmoid)

    @classmethod
    def from_settings(
        cls,
        cfg: TensorRAGSettings = settings,
        backend_override: str | None = None,
        use_cache: bool = True,
    ) -> CrossEncoderReranker:
        """Construct a CrossEncoderReranker instance, reusing cached session instances."""
        backend_type = backend_override or cfg.reranker_backend
        cache_key = (
            backend_type,
            str(cfg.reranker_models_dir),
            cfg.reranker_max_length,
            cfg.ort_intra_op_threads,
        )

        if use_cache and cache_key in cls._BACKEND_CACHE:
            backend = cls._BACKEND_CACHE[cache_key]
        else:
            backend = cls._instantiate_backend(cfg, backend_type)
            if use_cache:
                cls._BACKEND_CACHE[cache_key] = backend

        return cls(
            backend=backend,
            batch_size=cfg.reranker_batch_size,
            top_k=cfg.reranker_top_k,
            length_sort=cfg.reranker_length_sort,
        )

    @staticmethod
    def _instantiate_backend(
        cfg: TensorRAGSettings, backend_type: str
    ) -> BaseCrossEncoderBackend:
        if backend_type == "pytorch_fp32":
            return PyTorchFP32Backend(
                model_name_or_path=cfg.reranker_model_name,
                max_length=cfg.reranker_max_length,
                cache_dir=cfg.cache_dir,
                num_threads=cfg.ort_intra_op_threads,
            )

        filename_map = {
            "onnx_fp32": "model_fp32.onnx",
            "onnx_int8_dynamic": "model_int8_dynamic.onnx",
            "onnx_int8_static": "model_int8_static.onnx",
        }
        if backend_type not in filename_map:
            raise ValueError(
                f"Unknown backend '{backend_type}'. Permitted: "
                "['pytorch_fp32', 'onnx_fp32', 'onnx_int8_dynamic', 'onnx_int8_static']"
            )

        return ONNXRuntimeBackend(
            model_dir=cfg.reranker_models_dir,
            onnx_filename=filename_map[backend_type],
            backend_name=backend_type,
            max_length=cfg.reranker_max_length,
            intra_op_num_threads=cfg.ort_intra_op_threads,
            inter_op_num_threads=cfg.ort_inter_op_threads,
        )

    @classmethod
    def clear_cache(cls) -> None:
        """Clear cached session backend registry."""
        cls._BACKEND_CACHE.clear()

    def rerank(
        self,
        query: str,
        candidates: Sequence[Any],
        top_k: int | None = None,
    ) -> RerankResponse:
        """Rerank candidates against query using cross-encoder self-attention."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query string provided to Cross-Encoder cannot be empty.")

        effective_top_k = int(top_k) if top_k is not None else self.top_k
        if effective_top_k < 1:
            raise ValueError(f"top_k must be >= 1 (got {effective_top_k}).")

        normalized_candidates = adapt_retrieval_candidates(candidates)
        num_input = len(normalized_candidates)

        if num_input == 0:
            return RerankResponse(
                query=cleaned_query,
                backend_name=self.backend.backend_name,
                model_name=self.backend.model_name_or_path,
                num_candidates_input=0,
                top_k_returned=0,
                rerank_latency_ms=0.0,
                results=[],
            )

        t_start = time.perf_counter()

        raw_pairs: list[tuple[str, str]] = [
            (cleaned_query, f"{c.title}\n{c.text}".strip() if c.title else c.text)
            for c in normalized_candidates
        ]

        if self.length_sort and num_input > 1:
            sorted_indices = sorted(range(num_input), key=lambda i: len(raw_pairs[i][1]))
            ordered_pairs = [raw_pairs[i] for i in sorted_indices]
            ordered_scores = self.backend.score_pairs(
                ordered_pairs, batch_size=self.batch_size
            )

            if ordered_scores.shape[0] != num_input:
                raise RerankerInferenceError(
                    f"Backend returned {ordered_scores.shape[0]} scores for {num_input} candidates."
                )

            scores = np.empty(num_input, dtype=np.float32)
            for pos, orig_idx in enumerate(sorted_indices):
                scores[orig_idx] = ordered_scores[pos]
        else:
            scores = self.backend.score_pairs(raw_pairs, batch_size=self.batch_size)
            if scores.shape[0] != num_input:
                raise RerankerInferenceError(
                    f"Backend returned {scores.shape[0]} scores for {num_input} candidates."
                )

        if not np.all(np.isfinite(scores)):
            raise RerankerInferenceError(
                "NaN or Inf score detected during cross-encoder inference."
            )

        if self.apply_sigmoid:
            scores = np.asarray(
                [1.0 / (1.0 + math.exp(-float(s))) for s in scores], dtype=np.float32
            )

        ranked_indices = sorted(
            range(num_input),
            key=lambda i: (-float(scores[i]), normalized_candidates[i].initial_rank),
        )

        kept_indices = ranked_indices[:effective_top_k]
        reranked_docs: list[RerankedDocument] = []
        for new_rank, cand_idx in enumerate(kept_indices, start=1):
            cand = normalized_candidates[cand_idx]
            reranked_docs.append(
                RerankedDocument(
                    doc_id=cand.doc_id,
                    text=cand.text,
                    initial_rank=cand.initial_rank,
                    final_rank=new_rank,
                    rank_delta=cand.initial_rank - new_rank,
                    initial_score=cand.initial_score,
                    rerank_score=float(scores[cand_idx]),
                    title=cand.title,
                    metadata=cand.metadata,
                )
            )

        latency_ms = (time.perf_counter() - t_start) * 1000.0

        return RerankResponse(
            query=cleaned_query,
            backend_name=self.backend.backend_name,
            model_name=self.backend.model_name_or_path,
            num_candidates_input=num_input,
            top_k_returned=len(reranked_docs),
            rerank_latency_ms=round(latency_ms, 3),
            results=reranked_docs,
        )
