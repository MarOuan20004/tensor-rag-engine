#!/usr/bin/env python3
"""Pipeline d'export ONNX et de quantification INT8 (dynamique et statique) du Cross-Encoder.

Usage :
python scripts/quantize_models.py \
  --model-id cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --output-dir models/reranker_onnx \
  --calibration-samples 200
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import transformers
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from scipy.stats import spearmanr
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from tensor_rag.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("quantize_models")


def build_calibration_pairs(
    num_pairs: int = 200,
    corpus_path: Path | None = None,
    queries_path: Path | None = None,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Build calibration (query, passage) pairs and provenance metadata."""
    pairs: list[tuple[str, str]] = []

    if corpus_path is not None and corpus_path.is_file():
        corpus_items: list[dict[str, Any]] = []
        with corpus_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    corpus_items.append(json.loads(line))

        docs_by_id: dict[str, dict[str, Any]] = {}
        formatted_docs: list[tuple[str, str, str]] = []
        for idx, item in enumerate(corpus_items):
            doc_id = str(item.get("doc_id") or f"DOC-{idx}")
            title = str(item.get("title") or "").strip()
            body = str(item.get("text") or item.get("content") or "").strip()
            full_text = f"{title}\n{body}".strip()
            domain = str(item.get("domain") or "")
            if full_text:
                entry = {
                    "doc_id": doc_id,
                    "title": title,
                    "full_text": full_text,
                    "domain": domain,
                }
                docs_by_id[doc_id] = entry
                formatted_docs.append((doc_id, full_text, domain))

        if queries_path is not None and queries_path.is_file() and docs_by_id:
            logger.info(
                "Chargement des paires de calibration depuis %s et %s",
                corpus_path,
                queries_path,
            )
            queries_data = [
                json.loads(line)
                for line in queries_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if queries_data:
                pos_count = 0
                neg_count = 0
                cycle_idx = 0
                while len(pairs) < num_pairs:
                    q_idx = cycle_idx % len(queries_data)
                    q_item = queries_data[q_idx]
                    q_text = str(q_item.get("query_text") or q_item.get("query") or "").strip()
                    rel_ids_ordered = [
                        str(rid)
                        for rid in q_item.get("relevant_doc_ids", [])
                        if str(rid) in docs_by_id
                    ]
                    if not q_text or not rel_ids_ordered:
                        cycle_idx += 1
                        if cycle_idx > num_pairs + len(queries_data):
                            break
                        continue

                    rel_id_set = set(rel_ids_ordered)
                    rel_domains = {
                        docs_by_id[rid]["domain"]
                        for rid in rel_ids_ordered
                        if docs_by_id[rid]["domain"]
                    }
                    # Cycle through all relevant docs across rounds (1 positive per step)
                    pos_doc_id = rel_ids_ordered[
                        (cycle_idx // len(queries_data)) % len(rel_ids_ordered)
                    ]
                    pairs.append((q_text, docs_by_id[pos_doc_id]["full_text"]))
                    pos_count += 1
                    if len(pairs) >= num_pairs:
                        break

                    # Draw 2-3 negatives per positive (preferring other domains first)
                    other_domain_negs = [
                        txt
                        for did, txt, dom in formatted_docs
                        if did not in rel_id_set and dom not in rel_domains
                    ]
                    if not other_domain_negs:
                        other_domain_negs = [
                            txt for did, txt, _ in formatted_docs if did not in rel_id_set
                        ]

                    n_negs = 3 if (cycle_idx % 2 == 0) else 2
                    for neg_offset in range(n_negs):
                        if len(pairs) >= num_pairs or not other_domain_negs:
                            break
                        neg_idx = (cycle_idx * 7 + neg_offset) % len(other_domain_negs)
                        pairs.append((q_text, other_domain_negs[neg_idx]))
                        neg_count += 1

                    cycle_idx += 1

                if pairs:
                    return pairs[:num_pairs], {
                        "source": f"{corpus_path} + {queries_path}",
                        "domain": "travel_airlines",
                        "positive_pairs": pos_count,
                        "negative_pairs": neg_count,
                    }

        if formatted_docs:
            logger.info("Chargement des paires de calibration depuis %s", corpus_path)
            pos_count = 0
            neg_count = 0
            idx = 0
            while len(pairs) < num_pairs:
                did, pos_text, pos_dom = formatted_docs[idx % len(formatted_docs)]
                title_hint = docs_by_id[did]["title"] or did
                q_text = f"What are the policy rules for {title_hint}?"
                pairs.append((q_text, pos_text))
                pos_count += 1
                if len(pairs) >= num_pairs:
                    break
                neg_pool = [
                    txt for ndid, txt, ndom in formatted_docs if ndid != did and ndom != pos_dom
                ] or [txt for ndid, txt, _ in formatted_docs if ndid != did]
                for neg_offset in range(2):
                    if len(pairs) >= num_pairs or not neg_pool:
                        break
                    neg_idx = (idx * 5 + neg_offset) % len(neg_pool)
                    pairs.append((q_text, neg_pool[neg_idx]))
                    neg_count += 1
                idx += 1

            return pairs[:num_pairs], {
                "source": str(corpus_path),
                "domain": "corpus_derived",
                "positive_pairs": pos_count,
                "negative_pairs": neg_count,
            }

    # Jeu deterministe de paires techniques de calibration (longueurs variees : 20 a 220 tokens)
    technical_queries = [
        "How does Reciprocal Rank Fusion (RRF) combine dense and sparse retrieval in Qdrant?",
        "How to configure ONNX Runtime intra_op_num_threads for CPU inference?",
        "Why does Cross-Encoder reranking improve NDCG@10 over bi-encoder cosine similarity?",
        "How to handle HTTP 422 Unprocessable Entity validation errors in FastAPI Pydantic v2?",
        "What is the difference between dynamic and static INT8 quantization in ONNX Runtime?",
        "How to troubleshoot error code QDRANT_HNSW_EF_128 when recall drops on technical IDs?",
        "Why run CPU-bound model inference inside a ThreadPoolExecutor with asyncio?",
        "How does dynamic batch padding reduce redundant FLOPs in MiniLM Cross-Encoders?",
        "What is the mathematical formula for Normalized Discounted Cumulative Gain (NDCG@10)?",
        "How does BM25 inverse document frequency (IDF) weight rare technical tokens?",
    ]
    technical_passages = [
        (
            "Reciprocal Rank Fusion (RRF) merges rankings from multiple retrievers using the "
            "formula sum(1 / (k + rank_i)) where k is typically set to 60. Unlike convex linear "
            "combinations, RRF does not require score calibration between cosine similarity "
            "and unbounded BM25 scores."
        ),
        (
            "In ONNX Runtime, SessionOptions.intra_op_num_threads controls the number of "
            "threads used to parallelize computation inside each operator such as MatMul "
            "or Attention. Setting it to the number of physical CPU cores avoids hyperthreading "
            "contention and stabilizes P95 latency."
        ),
        (
            "A Cross-Encoder concatenates the query and document into [CLS] query [SEP] "
            "document [SEP] and applies full self-attention across all token pairs at every layer, "
            "capturing fine-grained semantic interactions that independent bi-encoders miss."
        ),
        (
            "FastAPI relies on Pydantic v2 written in Rust (pydantic-core) to validate "
            "incoming JSON payloads. When a required field is missing or fails type constraints, "
            "FastAPI automatically returns an HTTP 422 code with a detailed error location array."
        ),
        (
            "Dynamic INT8 quantization pre-quantizes linear layer weights to 8-bit integers "
            "offline while computing activation scale and zero-point dynamically at runtime "
            "via DynamicQuantizeLinear and MatMulInteger, preserving ranking accuracy."
        ),
        (
            "When querying a Qdrant HNSW index, the hnsw_ef parameter controls the size of "
            "the dynamic candidate list during graph traversal. Increasing hnsw_ef from 64 to "
            "128 improves recall at the cost of slightly higher CPU latency."
        ),
        (
            "Calling a synchronous CPU-bound function like session.run() directly inside an "
            "async def endpoint blocks the single-threaded asyncio event loop, delaying all "
            "concurrent SSE streams. Use loop.run_in_executor with a ThreadPoolExecutor instead."
        ),
        (
            "Sorting candidate pairs by token length before batching ensures that short "
            "passages are grouped together and padded only to the longest element of their "
            "mini-batch rather than the global maximum sequence length of 512 tokens."
        ),
        (
            "NDCG@K divides the Discounted Cumulative Gain DCG@K = sum((2^rel_i - 1) / "
            "log2(i + 1)) by the Ideal DCG (IDCG@K) obtained by sorting all relevant documents "
            "in descending order of ground-truth relevance."
        ),
        (
            "BM25 scores lexical overlap by saturating term frequency with parameter k1 and "
            "normalizing document length with parameter b, while multiplying by the Inverse "
            "Document Frequency (IDF) so exact function names and error codes receive weight."
        ),
    ]

    idx = 0
    while len(pairs) < num_pairs:
        q_idx = idx % len(technical_queries)
        p_idx = (idx // len(technical_queries) + idx) % len(technical_passages)
        repeat_factor = 1 + (idx % 3)
        passage_variant = " ".join([technical_passages[p_idx]] * repeat_factor)
        pairs.append((technical_queries[q_idx], passage_variant))
        idx += 1

    return pairs[:num_pairs], {
        "source": "fallback_synthetic",
        "domain": "technical_rag_fallback",
        "positive_pairs": None,
        "negative_pairs": None,
    }


class CrossEncoderCalibrationReader(CalibrationDataReader):
    """Lecteur de donnees de calibration conforme a l'API onnxruntime.quantization."""

    def __init__(
        self,
        tokenizer: Any,
        pairs: list[tuple[str, str]],
        input_names: list[str],
        max_length: int = 256,
        batch_size: int = 8,
    ) -> None:
        self.batches: list[dict[str, np.ndarray]] = []
        queries = [p[0] for p in pairs]
        docs = [p[1] for p in pairs]

        for start in range(0, len(pairs), batch_size):
            end = min(start + batch_size, len(pairs))
            try:
                enc = tokenizer(
                    queries[start:end],
                    docs[start:end],
                    padding="longest",
                    truncation="only_second",
                    max_length=max_length,
                    return_tensors="np",
                )
            except ValueError:
                enc = tokenizer(
                    queries[start:end],
                    docs[start:end],
                    padding="longest",
                    truncation="longest_first",
                    max_length=max_length,
                    return_tensors="np",
                )
            feed: dict[str, np.ndarray] = {}
            for name in input_names:
                if name in enc:
                    feed[name] = np.ascontiguousarray(enc[name], dtype=np.int64)
                elif name == "token_type_ids":
                    feed[name] = np.zeros_like(enc["input_ids"], dtype=np.int64)
            self.batches.append(feed)

        self._iterator: Iterator[dict[str, np.ndarray]] = iter(self.batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iterator, None)

    def rewind(self) -> None:
        self._iterator = iter(self.batches)


CALIBRATION_METHODS: dict[str, CalibrationMethod] = {
    "minmax": CalibrationMethod.MinMax,
    "entropy": CalibrationMethod.Entropy,
    "percentile": CalibrationMethod.Percentile,
}


def export_and_quantize(
    model_id: str,
    output_dir: Path,
    max_length: int = 256,
    calibration_samples: int = 200,
    cache_dir: Path | None = None,
    corpus_path: Path | None = None,
    queries_path: Path | None = None,
    calibration_method: str = "minmax",
) -> dict[str, Any]:
    """Exporte le Cross-Encoder en ONNX FP32, genere les versions INT8 et verifie la parite."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_str = str(cache_dir) if cache_dir else None

    t0 = time.perf_counter()

    logger.info("1/5 - Telechargement et chargement du modele PyTorch '%s'...", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_str, use_fast=True)
    pt_model = AutoModelForSequenceClassification.from_pretrained(
        model_id, cache_dir=cache_str, torch_dtype=torch.float32
    )
    pt_model.eval()
    hf_config = AutoConfig.from_pretrained(model_id, cache_dir=cache_str)

    # Sauvegarde du tokenizer dans output_dir pour permettre l'execution offline
    tokenizer.save_pretrained(str(output_dir))

    logger.info("2/5 - Exportation ONNX FP32...")
    fp32_onnx_path = output_dir / "model_fp32.onnx"
    hf_config.save_pretrained(str(output_dir))

    dummy_input = tokenizer(
        "Reciprocal Rank Fusion hybrid retrieval",
        "Dense vector search with BM25 sparse lexical scoring in Qdrant.",
        return_tensors="pt",
    )
    inputs_tuple = (
        dummy_input["input_ids"],
        dummy_input["attention_mask"],
    )
    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"},
    }
    if "token_type_ids" in dummy_input:
        inputs_tuple = inputs_tuple + (dummy_input["token_type_ids"],)
        input_names.append("token_type_ids")
        dynamic_axes["token_type_ids"] = {0: "batch_size", 1: "sequence_length"}

    torch.onnx.export(
        pt_model,
        inputs_tuple,
        str(fp32_onnx_path),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )

    # Pre-traitement d'inference de forme recommande par ONNX Runtime avant quantification
    preprocessed_path = output_dir / "model_fp32_preproc.onnx"
    try:
        quant_pre_process(
            input_model_path=str(fp32_onnx_path),
            output_model_path=str(preprocessed_path),
            skip_symbolic_shape=True,
        )
        base_for_quant = preprocessed_path
    except Exception as exc:
        logger.warning(
            "quant_pre_process a rencontre un avertissement (%s) ; "
            "utilisation directe de model_fp32.onnx.",
            exc,
        )
        base_for_quant = fp32_onnx_path

    logger.info("3/5 - Quantification dynamique INT8 (poids QInt8 sur MatMul / Gemm)...")
    dyn_int8_path = output_dir / "model_int8_dynamic.onnx"
    quantize_dynamic(
        model_input=str(base_for_quant),
        model_output=str(dyn_int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=True,
        reduce_range=False,
        weight_type=QuantType.QInt8,
    )

    method_key = calibration_method.lower()
    if method_key not in CALIBRATION_METHODS:
        raise ValueError(
            f"Unsupported calibration method '{calibration_method}'. "
            f"Expected one of: {list(CALIBRATION_METHODS)}."
        )
    ort_calib_method = CALIBRATION_METHODS[method_key]

    logger.info(
        "4/5 - Quantification statique INT8 avec calibration %s sur %d paires...",
        ort_calib_method.name,
        calibration_samples,
    )
    calib_pairs, calib_meta = build_calibration_pairs(
        num_pairs=calibration_samples,
        corpus_path=corpus_path,
        queries_path=queries_path,
    )

    # Inspection des noms d'entrees sur le modele FP32
    fp32_sess = ort.InferenceSession(str(fp32_onnx_path), providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in fp32_sess.get_inputs()]

    calib_reader = CrossEncoderCalibrationReader(
        tokenizer=tokenizer,
        pairs=calib_pairs,
        input_names=input_names,
        max_length=max_length,
        batch_size=8,
    )

    static_int8_path = output_dir / "model_int8_static.onnx"
    quantize_static(
        model_input=str(base_for_quant),
        model_output=str(static_int8_path),
        calibration_data_reader=calib_reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=True,
        reduce_range=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=ort_calib_method,
    )

    if preprocessed_path.exists():
        preprocessed_path.unlink()

    logger.info("5/5 - Verification de parite numerique et de correlation des rangs...")
    eval_pairs = calib_pairs[:50]
    queries = [p[0] for p in eval_pairs]
    docs = [p[1] for p in eval_pairs]

    encoded_pt = tokenizer(
        queries,
        docs,
        padding="longest",
        truncation="longest_first",
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.inference_mode():
        pt_logits = pt_model(**encoded_pt).logits.view(-1).cpu().numpy().astype(np.float32)

    def _run_ort(onnx_file: Path) -> np.ndarray:
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        names = [inp.name for inp in sess.get_inputs()]
        feed: dict[str, np.ndarray] = {}
        for name in names:
            if name in encoded_pt:
                feed[name] = np.ascontiguousarray(encoded_pt[name].numpy(), dtype=np.int64)
            elif name == "token_type_ids":
                feed[name] = np.zeros_like(encoded_pt["input_ids"].numpy(), dtype=np.int64)
        out = sess.run(None, feed)[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)

    ort_fp32_logits = _run_ort(fp32_onnx_path)
    ort_dyn_logits = _run_ort(dyn_int8_path)
    ort_stat_logits = _run_ort(static_int8_path)

    fp32_max_abs_diff = float(np.max(np.abs(pt_logits - ort_fp32_logits)))
    fp32_mean_abs_diff = float(np.mean(np.abs(pt_logits - ort_fp32_logits)))

    rho_dyn, _ = spearmanr(pt_logits, ort_dyn_logits)
    rho_stat, _ = spearmanr(pt_logits, ort_stat_logits)

    size_fp32_mb = round(fp32_onnx_path.stat().st_size / (1024 * 1024), 2)
    size_dyn_mb = round(dyn_int8_path.stat().st_size / (1024 * 1024), 2)
    size_stat_mb = round(static_int8_path.stat().st_size / (1024 * 1024), 2)

    manifest: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "source_model_id": model_id,
        "commit_hash": getattr(hf_config, "_commit_hash", "unknown"),
        "max_length": max_length,
        "calibration_samples": calibration_samples,
        "calibration": {
            "source": calib_meta["source"],
            "domain": calib_meta["domain"],
            "method": ort_calib_method.name,
            "num_pairs": len(calib_pairs),
            "positive_pairs": calib_meta["positive_pairs"],
            "negative_pairs": calib_meta["negative_pairs"],
        },
        "input_names": input_names,
        "output_names": [o.name for o in fp32_sess.get_outputs()],
        "files": {
            "onnx_fp32": {"filename": fp32_onnx_path.name, "size_mb": size_fp32_mb},
            "onnx_int8_dynamic": {"filename": dyn_int8_path.name, "size_mb": size_dyn_mb},
            "onnx_int8_static": {"filename": static_int8_path.name, "size_mb": size_stat_mb},
        },
        "verification_50_pairs": {
            "pytorch_vs_onnx_fp32_max_abs_diff": round(fp32_max_abs_diff, 7),
            "pytorch_vs_onnx_fp32_mean_abs_diff": round(fp32_mean_abs_diff, 7),
            "pytorch_vs_int8_dynamic_spearman_rho": round(float(rho_dyn), 5),
            "pytorch_vs_int8_static_spearman_rho": round(float(rho_stat), 5),
        },
        "software_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnxruntime": ort.__version__,
        },
        "total_export_seconds": round(time.perf_counter() - t0, 2),
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info(
        "Export et quantification termines avec succes en %.2f s",
        manifest["total_export_seconds"],
    )
    logger.info(
        "Tailles : FP32=%.2f MB | INT8_Dyn=%.2f MB | INT8_Static=%.2f MB",
        size_fp32_mb,
        size_dyn_mb,
        size_stat_mb,
    )
    logger.info(
        "Parite FP32 max_diff=%.2e | Spearman INT8_Dyn=%.4f | Spearman INT8_Static=%.4f",
        fp32_max_abs_diff,
        float(rho_dyn),
        float(rho_stat),
    )

    if fp32_max_abs_diff > 1e-3:
        raise RuntimeError(
            f"Alerte de parite ONNX FP32 : ecart maximal trop eleve "
            f"({fp32_max_abs_diff:.4e} > 1e-3)."
        )

    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export ONNX et quantification INT8 du Cross-Encoder."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=settings.reranker_model_name,
        help="Identifiant Hugging Face du Cross-Encoder.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.reranker_models_dir,
        help="Repertoire de sortie pour les modeles ONNX.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=settings.reranker_max_length,
        help="Longueur maximale de tokenisation.",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=200,
        help="Nombre de paires pour la calibration statique INT8.",
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        default=Path("data/corpus.jsonl"),
        help="Optional path to domain corpus JSONL file.",
    )
    parser.add_argument(
        "--queries-path",
        type=Path,
        default=Path("data/queries.jsonl"),
        help="Optional path to domain queries JSONL file.",
    )
    parser.add_argument(
        "--calibration-method",
        type=str,
        choices=["minmax", "entropy", "percentile"],
        default="minmax",
        help="Calibration method for static QDQ quantization.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_and_quantize(
        model_id=args.model_id,
        output_dir=args.output_dir,
        max_length=args.max_length,
        calibration_samples=args.calibration_samples,
        cache_dir=settings.cache_dir,
        corpus_path=args.corpus_path,
        queries_path=args.queries_path,
        calibration_method=args.calibration_method,
    )
