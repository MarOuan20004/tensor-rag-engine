#!/usr/bin/env python3
"""Harnais de benchmark reproductible du Cross-Encoder (Latence CPU + Qualite de classement).

Compare sur les memes requetes, les memes candidats (K=50) et les memes qrels :
1. Stage 1 seul (Ordre initial issu de la recherche hybride RRF)
2. PyTorch FP32 (Reference)
3. ONNX Runtime FP32
4. ONNX Runtime INT8 Dynamique
5. ONNX Runtime INT8 Statique (Calibre)

Mesure separement :
- Temps de chargement initial du modele (ms)
- Latence d'inference isolee : P50, P95, P99, Moyenne, Ecart-type, QPS (apres warmup)
- Empreinte memoire RSS du processus (MB)
- Qualite : NDCG@10, MRR@10, Recall@10, Correlation de Spearman par requete vs PyTorch FP32
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil
import torch
import transformers
from scipy.stats import spearmanr

from tensor_rag.config import settings
from tensor_rag.reranker_onnx import CrossEncoderReranker
from tensor_rag.schemas import RerankCandidate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("benchmark_reranker")


def compute_ndcg_at_k(ranked_doc_ids: list[str], qrels: dict[str, int], k: int = 10) -> float:
    """Calcule le NDCG@k pour une requete."""
    if not qrels:
        return 0.0
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        rel = qrels.get(doc_id, 0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(idx + 1.0)

    ideal_rels = sorted([r for r in qrels.values() if r > 0], reverse=True)[:k]
    idcg = sum(
        (2.0**r - 1.0) / math.log2(idx + 1.0)
        for idx, r in enumerate(ideal_rels, start=1)
    )
    return (dcg / idcg) if idcg > 0.0 else 0.0


def compute_mrr_at_k(ranked_doc_ids: list[str], qrels: dict[str, int], k: int = 10) -> float:
    """Calcule le Reciprocal Rank (MRR@k) pour une requete."""
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / float(idx)
    return 0.0


def compute_recall_at_k(
    ranked_doc_ids: list[str], qrels: dict[str, int], k: int = 10
) -> float:
    """Calcule le Recall@k pour une requete."""
    relevant_ids = {doc_id for doc_id, rel in qrels.items() if rel > 0}
    if not relevant_ids:
        return 0.0
    hits = sum(1 for doc_id in ranked_doc_ids[:k] if doc_id in relevant_ids)
    return float(hits) / float(len(relevant_ids))


def safe_spearman_per_query(ref_scores: np.ndarray, target_scores: np.ndarray) -> float:
    """Calcule la correlation de rang de Spearman entre deux vecteurs de scores sur une requete.

    Gere explicitement les cas degeneres (vecteurs constants) et les egalites (rangs moyens).
    """
    if ref_scores.size != target_scores.size or ref_scores.size < 2:
        return 1.0
    ref_std = float(np.std(ref_scores))
    tgt_std = float(np.std(target_scores))
    if ref_std < 1e-12 and tgt_std < 1e-12:
        return 1.0
    if ref_std < 1e-12 or tgt_std < 1e-12:
        return 0.0
    rho, _ = spearmanr(ref_scores, target_scores)
    return 0.0 if np.isnan(rho) else float(rho)


def build_benchmark_dataset(
    num_queries: int = 60,
    candidates_per_query: int = 50,
    dataset_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Charge ou construit un jeu deterministe de requetes avec K candidats et jugements qrels."""
    if dataset_path is not None and dataset_path.is_file():
        logger.info("Chargement du jeu d'evaluation depuis %s", dataset_path)
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        return data[:num_queries]

    corpus_file = Path("data/corpus.jsonl")
    queries_file = Path("data/queries.jsonl")
    if corpus_file.is_file() and queries_file.is_file():
        try:
            corpus_all = [
                json.loads(line)
                for line in corpus_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            domain_docs = [
                d for d in corpus_all if not d["doc_id"].startswith("DOC-DISTRACTOR")
            ]
            corpus_data = {d["doc_id"]: d for d in corpus_all}
            queries_data = [
                json.loads(line)
                for line in queries_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

            real_dataset: list[dict[str, Any]] = []
            for q_idx in range(min(num_queries, len(queries_data))):
                q_item = queries_data[q_idx]
                q_text = str(q_item.get("query_text") or q_item.get("query"))
                rel_ids_ordered = [
                    rid for rid in q_item.get("relevant_doc_ids", []) if rid in corpus_data
                ]
                rel_ids = set(rel_ids_ordered)
                rel_docs = [corpus_data[rid] for rid in rel_ids_ordered]
                rel_domains = {d.get("domain") for d in rel_docs if d.get("domain")}
                other_docs = [
                    d
                    for d in domain_docs
                    if d["doc_id"] not in rel_ids and d.get("domain") not in rel_domains
                ]
                if not other_docs:
                    other_docs = [d for d in corpus_all if d["doc_id"] not in rel_ids]

                candidates: list[dict[str, Any]] = []
                qrels: dict[str, int] = {}
                other_idx = (q_idx * 13) % max(1, len(other_docs))

                gold_h_pos = 5 + (q_idx % 8)
                gold_m_pos = 15 + (q_idx % 10)

                for r in range(1, candidates_per_query + 1):
                    if r == gold_h_pos and len(rel_docs) > 0:
                        doc = rel_docs[0]
                        rel_val = 2
                    elif r == gold_m_pos and len(rel_docs) > 1:
                        doc = rel_docs[1]
                        rel_val = 1
                    else:
                        doc = other_docs[other_idx % len(other_docs)]
                        other_idx += 1
                        rel_val = 0

                    doc_id = doc["doc_id"]
                    title_part = doc.get("title", "")
                    body_part = doc.get("text", "")
                    full_text = f"{title_part}\n{body_part}".strip()
                    init_score = round(1.0 / (60.0 + r), 6)

                    candidates.append(
                        {
                            "doc_id": doc_id,
                            "text": full_text,
                            "initial_rank": r,
                            "initial_score": init_score,
                        }
                    )
                    qrels[doc_id] = rel_val

                real_dataset.append(
                    {
                        "query_id": q_item.get("query_id", f"Q{q_idx + 1:03d}"),
                        "query": q_text,
                        "candidates": candidates,
                        "qrels": qrels,
                    }
                )

            if len(real_dataset) >= num_queries:
                return real_dataset[:num_queries]
        except Exception as exc:
            logger.warning(
                "Echec du chargement depuis data/ (%s) ; fallback sur dataset synthetique.",
                exc,
            )

    topics = [
        {
            "query": (
                "How does Qdrant Reciprocal Rank Fusion combine dense and sparse BM25 vectors?"
            ),
            "gold_high": (
                "Qdrant implements Reciprocal Rank Fusion (RRF) natively on the server via the "
                "Prefetch API. It combines the top-K dense HNSW results and top-K sparse BM25 "
                "results using score = sum(1 / (60 + rank_i)) without requiring score calibration."
            ),
            "gold_med": (
                "Hybrid search combines semantic embeddings such as BAAI/bge-small-en-v1.5 with "
                "lexical sparse representations to capture both conceptual similarity and exact "
                "keywords."
            ),
            "distractor_template": (
                "Vector database shard replication and Raft consensus protocol entry #{idx}: "
                "disk-based payload indexing and WAL segment flushing configuration parameters."
            ),
        },
        {
            "query": (
                "Why execute ONNX Runtime session.run inside a ThreadPoolExecutor in FastAPI?"
            ),
            "gold_high": (
                "Because ONNX Runtime session.run() is a synchronous CPU-bound C++ call that "
                "releases the GIL or computes heavily on CPU cores; calling it directly inside "
                "an async def endpoint freezes the asyncio event loop and blocks concurrent "
                "SSE connections."
            ),
            "gold_med": (
                "FastAPI supports both async def coroutines running on the main event loop and "
                "standard def functions executed in an external threadpool managed by AnyIO."
            ),
            "distractor_template": (
                "HTTP/2 connection pooling and TLS handshake negotiation timeout #{idx}: "
                "configuring keep-alive headers in Uvicorn and Gunicorn worker processes."
            ),
        },
        {
            "query": (
                "How does dynamic INT8 quantization preserve Cross-Encoder ranking quality?"
            ),
            "gold_high": (
                "Dynamic INT8 quantization pre-quantizes linear weights to 8-bit integers "
                "offline while computing activation min/max ranges dynamically per mini-batch "
                "at runtime via DynamicQuantizeLinear and MatMulInteger, preventing activation "
                "outlier clipping."
            ),
            "gold_med": (
                "Quantizing a MiniLM Cross-Encoder from FP32 to INT8 reduces model size by "
                "roughly 4x and accelerates matrix multiplications on CPU instructions like "
                "AVX2 and VNNI."
            ),
            "distractor_template": (
                "Floating point gradient accumulation and mixed-precision FP16 loss scaling "
                "#{idx}: configuring AdamW optimizer beta parameters during pre-training."
            ),
        },
        {
            "query": (
                "How to prevent temporal data leakage during time-series cross-validation?"
            ),
            "gold_high": (
                "To prevent temporal data leakage, use an ExpandingWindowTimeSplit where all "
                "rolling window features are strictly shifted by the forecast horizon "
                "(shift(horizon)) and scalers or calibrators are fitted exclusively on "
                "past training folds."
            ),
            "gold_med": (
                "Standard random k-fold cross-validation leaks future target information into "
                "lag features when applied to autocorrelated supply chain demand series."
            ),
            "distractor_template": (
                "Database schema migration script #{idx}: creating foreign key constraints on "
                "SKU warehouse inventory tables in PostgreSQL."
            ),
        },
        {
            "query": (
                "Why does length-sorted batching speed up Cross-Encoder inference on CPU?"
            ),
            "gold_high": (
                "Sorting query-document pairs by token length before batching groups short "
                "passages together so dynamic padding pads each mini-batch only to its local "
                "maximum length instead of padding all pairs to the longest document in the "
                "candidate pool."
            ),
            "gold_med": (
                "Transformer self-attention complexity scales quadratically with sequence "
                "length L, so reducing unnecessary [PAD] tokens directly reduces CPU compute time."
            ),
            "distractor_template": (
                "Tokenizer vocabulary serialization format #{idx}: WordPiece prefix subword "
                "splitting rules and special token IDs in BERT configuration files."
            ),
        },
    ]

    dataset: list[dict[str, Any]] = []
    for q_idx in range(num_queries):
        topic = topics[q_idx % len(topics)]
        query_text = f"{topic['query']} (case #{q_idx + 1})"

        candidates: list[dict[str, Any]] = []
        qrels: dict[str, int] = {}

        gold_high_rank = 5 + (q_idx % 8)
        gold_med_rank = 15 + (q_idx % 10)

        for rank in range(1, candidates_per_query + 1):
            doc_id = f"q{q_idx + 1:03d}_doc{rank:03d}"
            init_score = round(1.0 / (60.0 + rank), 6)

            if rank == gold_high_rank:
                text = topic["gold_high"]
                qrels[doc_id] = 2
            elif rank == gold_med_rank:
                text = topic["gold_med"]
                qrels[doc_id] = 1
            else:
                repeat = 1 + ((rank + q_idx) % 3)
                base_dist = topic["distractor_template"].format(idx=rank)
                text = " ".join([base_dist] * repeat)
                qrels[doc_id] = 0

            candidates.append(
                {
                    "doc_id": doc_id,
                    "text": text,
                    "initial_rank": rank,
                    "initial_score": init_score,
                }
            )

        dataset.append(
            {
                "query_id": f"Q{q_idx + 1:03d}",
                "query": query_text,
                "candidates": candidates,
                "qrels": qrels,
            }
        )

    return dataset


def get_cpu_description() -> str:
    """Extrait le nom du processeur local."""
    try:
        if Path("/proc/cpuinfo").is_file():
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if "model name" in line.lower():
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def run_benchmark(
    backends: list[str],
    num_queries: int = 60,
    warmup_queries: int = 10,
    candidates_per_query: int = 30,
    batch_size: int = 16,
    max_length: int = 256,
    top_k: int = 10,
    output_json: Path = Path("benchmarks/results/reranker_bench.json"),
    output_md: Path = Path("benchmarks/results/reranker_bench.md"),
) -> dict[str, Any]:
    """Execute le protocole complet de benchmark et sauvegarde les rapports JSON et Markdown."""
    dataset = build_benchmark_dataset(
        num_queries=num_queries, candidates_per_query=candidates_per_query
    )
    warmup_slice = dataset[: min(warmup_queries, len(dataset))]

    # Evaluation de la baseline Stage 1 (ordre initial RRF sans Cross-Encoder)
    stage1_ndcg = [
        compute_ndcg_at_k(
            [c["doc_id"] for c in item["candidates"]], item["qrels"], k=top_k
        )
        for item in dataset
    ]
    stage1_mrr = [
        compute_mrr_at_k(
            [c["doc_id"] for c in item["candidates"]], item["qrels"], k=top_k
        )
        for item in dataset
    ]
    stage1_recall = [
        compute_recall_at_k(
            [c["doc_id"] for c in item["candidates"]], item["qrels"], k=top_k
        )
        for item in dataset
    ]

    results_by_backend: dict[str, Any] = {
        "stage1_hybrid_rrf_baseline": {
            "backend": "stage1_hybrid_rrf",
            "load_time_ms": None,
            "latency_p50_ms": None,
            "latency_p95_ms": None,
            "latency_p99_ms": None,
            "latency_mean_ms": None,
            "latency_std_ms": None,
            "throughput_qps": None,
            "rss_memory_mb": None,
            "ndcg_at_10": round(float(np.mean(stage1_ndcg)), 4),
            "mrr_at_10": round(float(np.mean(stage1_mrr)), 4),
            "recall_at_10": round(float(np.mean(stage1_recall)), 4),
            "spearman_mean_vs_fp32": None,
            "spearman_min_vs_fp32": None,
        }
    }

    fp32_reference_scores_per_query: dict[str, np.ndarray] = {}
    process = psutil.Process(os.getpid())

    for backend_name in backends:
        logger.info("Evaluation du backend '%s' sur %d requetes...", backend_name, num_queries)
        CrossEncoderReranker.clear_cache()
        gc.collect()

        cfg = settings.model_copy(
            update={
                "reranker_backend": backend_name,
                "reranker_batch_size": batch_size,
                "reranker_max_length": max_length,
                "reranker_top_k": candidates_per_query,
            }
        )

        # 1. Mesure isolee du temps de chargement du modele
        t_load_start = time.perf_counter()
        reranker = CrossEncoderReranker.from_settings(
            cfg=cfg, backend_override=backend_name, use_cache=False
        )
        load_time_ms = (time.perf_counter() - t_load_start) * 1000.0

        # 2. Phase de chauffe (Warm-up) non comptabilisee dans les percentiles de latence
        for w_item in warmup_slice:
            _ = reranker.rerank(
                query=w_item["query"],
                candidates=w_item["candidates"],
                top_k=candidates_per_query,
            )

        # 3. Phase de mesure chronometree sur les num_queries requetes
        latencies_ms: list[float] = []
        ndcg_scores: list[float] = []
        mrr_scores: list[float] = []
        recall_scores: list[float] = []
        spearman_scores: list[float] = []

        t_bench_start = time.perf_counter()
        for item in dataset:
            qid = item["query_id"]
            cands = [RerankCandidate.model_validate(c) for c in item["candidates"]]

            resp = reranker.rerank(
                query=item["query"],
                candidates=cands,
                top_k=candidates_per_query,
            )
            latencies_ms.append(resp.rerank_latency_ms)

            ranked_ids = [r.doc_id for r in resp.results]
            ndcg_scores.append(compute_ndcg_at_k(ranked_ids, item["qrels"], k=top_k))
            mrr_scores.append(compute_mrr_at_k(ranked_ids, item["qrels"], k=top_k))
            recall_scores.append(compute_recall_at_k(ranked_ids, item["qrels"], k=top_k))

            score_by_init_rank = {r.initial_rank: r.rerank_score for r in resp.results}
            aligned_scores = np.array(
                [score_by_init_rank[r] for r in range(1, len(cands) + 1)],
                dtype=np.float32,
            )

            if backend_name == "pytorch_fp32":
                fp32_reference_scores_per_query[qid] = aligned_scores
                spearman_scores.append(1.0)
            elif qid in fp32_reference_scores_per_query:
                rho = safe_spearman_per_query(
                    fp32_reference_scores_per_query[qid], aligned_scores
                )
                spearman_scores.append(rho)

        total_bench_sec = time.perf_counter() - t_bench_start
        rss_mb = process.memory_info().rss / (1024.0 * 1024.0)

        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        p50 = float(np.percentile(lat_arr, 50))
        p95 = float(np.percentile(lat_arr, 95))
        p99 = float(np.percentile(lat_arr, 99))
        mean_lat = float(np.mean(lat_arr))
        std_lat = float(np.std(lat_arr))
        qps = float(len(dataset) / total_bench_sec) if total_bench_sec > 0 else 0.0

        results_by_backend[backend_name] = {
            "backend": backend_name,
            "load_time_ms": round(load_time_ms, 2),
            "latency_p50_ms": round(p50, 2),
            "latency_p95_ms": round(p95, 2),
            "latency_p99_ms": round(p99, 2),
            "latency_mean_ms": round(mean_lat, 2),
            "latency_std_ms": round(std_lat, 2),
            "throughput_qps": round(qps, 2),
            "rss_memory_mb": round(rss_mb, 1),
            "ndcg_at_10": round(float(np.mean(ndcg_scores)), 4),
            "mrr_at_10": round(float(np.mean(mrr_scores)), 4),
            "recall_at_10": round(float(np.mean(recall_scores)), 4),
            "spearman_mean_vs_fp32": (
                round(float(np.mean(spearman_scores)), 4) if spearman_scores else None
            ),
            "spearman_min_vs_fp32": (
                round(float(np.min(spearman_scores)), 4) if spearman_scores else None
            ),
        }

    # Calcul des gains relatifs par rapport a pytorch_fp32
    if "pytorch_fp32" in results_by_backend:
        ref = results_by_backend["pytorch_fp32"]
        for b_name, metrics in results_by_backend.items():
            if b_name == "stage1_hybrid_rrf_baseline":
                continue
            p50_gain = (
                (ref["latency_p50_ms"] - metrics["latency_p50_ms"])
                / ref["latency_p50_ms"]
                * 100.0
                if ref["latency_p50_ms"] > 0
                else 0.0
            )
            p95_gain = (
                (ref["latency_p95_ms"] - metrics["latency_p95_ms"])
                / ref["latency_p95_ms"]
                * 100.0
                if ref["latency_p95_ms"] > 0
                else 0.0
            )
            ndcg_delta_pts = (metrics["ndcg_at_10"] - ref["ndcg_at_10"]) * 100.0
            metrics["p50_latency_reduction_pct_vs_fp32"] = round(p50_gain, 2)
            metrics["p95_latency_reduction_pct_vs_fp32"] = round(p95_gain, 2)
            metrics["ndcg10_delta_points_vs_fp32"] = round(ndcg_delta_pts, 3)

    static_qdq_calibration: dict[str, Any] | None = None
    manifest_path = settings.reranker_models_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest_data.get("calibration"), dict):
                static_qdq_calibration = manifest_data["calibration"]
        except Exception as exc:
            logger.warning("Unable to read %s calibration metadata: %s", manifest_path, exc)

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "hardware": {
            "cpu_model": get_cpu_description(),
            "architecture": platform.machine(),
            "logical_cores": os.cpu_count(),
            "ort_intra_op_threads": settings.ort_intra_op_threads,
            "ort_inter_op_threads": settings.ort_inter_op_threads,
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnxruntime": ort.__version__,
        },
        "protocol": {
            "model_name": settings.reranker_model_name,
            "num_queries": num_queries,
            "warmup_queries": warmup_queries,
            "candidates_per_query": candidates_per_query,
            "batch_size": batch_size,
            "max_length": max_length,
            "length_sort": settings.reranker_length_sort,
            "top_k": top_k,
            "static_qdq_calibration": static_qdq_calibration,
        },
        "results": results_by_backend,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_content = format_markdown_report(report)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(md_content, encoding="utf-8")

    logger.info("Rapports de benchmark sauvegardes dans %s et %s", output_json, output_md)
    return report


def format_markdown_report(report: dict[str, Any]) -> str:
    """Genere un rapport Markdown lisible pour le README et l'audit technique."""
    hw = report["hardware"]
    sw = report["software"]
    proto = report["protocol"]
    res = report["results"]

    cpu_desc = (
        f"- **CPU** : `{hw['cpu_model']}` ({hw['architecture']}, "
        f"{hw['logical_cores']} coeurs logiques, `intra_op_threads={hw['ort_intra_op_threads']}`)"
    )
    versions_desc = (
        f"- **Versions** : Python `{sw['python']}`, PyTorch `{sw['torch']}`, "
        f"Transformers `{sw['transformers']}`, ONNX Runtime `{sw['onnxruntime']}`"
    )
    proto_desc = (
        f"- **Protocole** : `{proto['num_queries']}` requetes "
        f"(+ `{proto['warmup_queries']}` warmup), `{proto['candidates_per_query']}` "
        f"candidats/requete, `batch_size={proto['batch_size']}`, "
        f"`max_length={proto['max_length']}`, `length_sort={proto['length_sort']}`"
    )
    table_header = (
        "| Backend | Load (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Gain P95 vs FP32 | "
        "NDCG@10 | MRR@10 | Recall@10 | Spearman vs FP32 | RAM (MB) |"
    )
    lines = [
        "# Cross-Encoder Re-Ranking Benchmark Report (PyTorch vs ONNX INT8)",
        "",
        f"- **Date (UTC)** : `{report['timestamp_utc']}`",
        cpu_desc,
        versions_desc,
        proto_desc,
        "",
        "## Tableau Comparatif des Performances",
        "",
        table_header,
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for b_name, m in res.items():
        gain_str = (
            f"{m.get('p95_latency_reduction_pct_vs_fp32', 0.0):+.1f}%"
            if "p95_latency_reduction_pct_vs_fp32" in m
            else "—"
        )
        sp_str = (
            f"{m['spearman_mean_vs_fp32']:.4f}"
            if m.get("spearman_mean_vs_fp32") is not None
            and b_name != "stage1_hybrid_rrf_baseline"
            else "—"
        )
        load_str = f"{m['load_time_ms']:.1f}" if m.get("load_time_ms") is not None else "—"
        p50_str = f"**{m['latency_p50_ms']:.2f}**" if m.get("latency_p50_ms") is not None else "—"
        p95_str = f"**{m['latency_p95_ms']:.2f}**" if m.get("latency_p95_ms") is not None else "—"
        p99_str = f"{m['latency_p99_ms']:.2f}" if m.get("latency_p99_ms") is not None else "—"
        ram_str = f"{m['rss_memory_mb']:.1f}" if m.get("rss_memory_mb") is not None else "—"
        lines.append(
            f"| `{m['backend']}` | {load_str} | {p50_str} | "
            f"{p95_str} | {p99_str} | {gain_str} | "
            f"**{m['ndcg_at_10']:.4f}** | {m['mrr_at_10']:.4f} | {m['recall_at_10']:.4f} | "
            f"{sp_str} | {ram_str} |"
        )

    lines.extend(
        [
            "",
            "> **Protocol Note:** `stage1_hybrid_rrf` displays `—` for rerank latency because "
            "candidates are pre-constructed without cross-encoder inference. Relevant documents "
            "are injected at deterministic initial ranks (5–24) across a small demo corpus to "
            "isolate reranker lifting and FP32-vs-INT8 parity; saturated `MRR@10 = 1.0000` "
            "reflects this synthetic candidate pool rather than an open-domain IR benchmark "
            "(see `benchmarks/results/beir_scifact.md` for real-world BEIR SciFact results).",
        ]
    )

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark reproductible du Cross-Encoder.")
    parser.add_argument(
        "--backends",
        nargs="+",
        default=[
            "pytorch_fp32",
            "onnx_fp32",
            "onnx_int8_dynamic",
            "onnx_int8_static",
        ],
        help="Liste des backends a comparer.",
    )
    parser.add_argument(
        "--num-queries",
        type=int,
        default=60,
        help="Nombre de requetes mesurees.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Nombre de requetes de chauffe.",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=30,
        help="Candidats par requete (top-K Stage 1).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Taille de mini-batch.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Longueur max de sequence.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        backends=args.backends,
        num_queries=args.num_queries,
        warmup_queries=args.warmup,
        candidates_per_query=args.candidates,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
