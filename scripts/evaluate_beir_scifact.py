#!/usr/bin/env python3
"""Real-world retrieval and ONNX INT8 reranking benchmark on BEIR SciFact."""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import transformers
from qdrant_client import QdrantClient

# Ensure scripts/ imports cleanly regardless of working directory invocation
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from evaluate_retrieval import (  # noqa: E402
    compute_ndcg_at_k,
    compute_recall_at_k,
    compute_rr_at_k,
    get_cpu_description,
)

from tensor_rag.config import settings  # noqa: E402
from tensor_rag.ingestion import HybridIngestor, load_corpus_jsonl  # noqa: E402
from tensor_rag.reranker_onnx import CrossEncoderReranker  # noqa: E402
from tensor_rag.retrieval import HybridRetriever  # noqa: E402
from tensor_rag.schemas import RetrievalMode  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("evaluate_beir_scifact")


def load_scifact_queries(queries_path: Path) -> list[dict[str, Any]]:
    """Load held-out SciFact test queries and relevant doc sets."""
    if not queries_path.is_file():
        raise FileNotFoundError(
            f"SciFact queries not found: {queries_path}. "
            "Run `python scripts/download_beir_scifact.py` first."
        )
    queries: list[dict[str, Any]] = []
    with queries_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries


def _summarize_metrics(
    config_name: str,
    stage: str,
    recalls_5: list[float],
    recalls_10: list[float],
    recalls_30: list[float],
    rrs_10: list[float],
    ndcgs_10: list[float],
    latencies_ms: list[float],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    row: dict[str, Any] = {
        "config": config_name,
        "stage": stage,
        "num_queries": len(ndcgs_10),
        "recall_at_5": round(float(np.mean(recalls_5)), 4),
        "recall_at_10": round(float(np.mean(recalls_10)), 4),
        "recall_at_30": round(float(np.mean(recalls_30)), 4),
        "mrr_at_10": round(float(np.mean(rrs_10)), 4),
        "ndcg_at_10": round(float(np.mean(ndcgs_10)), 4),
        "latency_mean_ms": round(float(np.mean(lat_arr)), 2),
        "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
    }
    if extra:
        row.update(extra)
    return row


def evaluate_stage1_mode(
    retriever: HybridRetriever,
    queries: list[dict[str, Any]],
    mode: RetrievalMode,
    candidates_k: int = 30,
) -> dict[str, Any]:
    """Evaluate a Stage 1 Qdrant retrieval mode across all SciFact test queries."""
    for q in queries[:5]:
        retriever.search(q["query_text"], mode=mode, top_k=candidates_k)

    recalls_5: list[float] = []
    recalls_10: list[float] = []
    recalls_30: list[float] = []
    rrs_10: list[float] = []
    ndcgs_10: list[float] = []
    latencies_ms: list[float] = []

    for q in queries:
        rel_set = set(q["relevant_doc_ids"])
        t0 = time.perf_counter()
        results = retriever.search(q["query_text"], mode=mode, top_k=candidates_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        ret_ids = [r.doc_id for r in results]
        recalls_5.append(compute_recall_at_k(ret_ids, rel_set, k=5))
        recalls_10.append(compute_recall_at_k(ret_ids, rel_set, k=10))
        recalls_30.append(compute_recall_at_k(ret_ids, rel_set, k=candidates_k))
        rrs_10.append(compute_rr_at_k(ret_ids, rel_set, k=10))
        ndcgs_10.append(compute_ndcg_at_k(ret_ids, rel_set, k=10))
        latencies_ms.append(elapsed_ms)

    return _summarize_metrics(
        config_name=mode.value,
        stage="stage1",
        recalls_5=recalls_5,
        recalls_10=recalls_10,
        recalls_30=recalls_30,
        rrs_10=rrs_10,
        ndcgs_10=ndcgs_10,
        latencies_ms=latencies_ms,
    )


def evaluate_stage2_rerank(
    retriever: HybridRetriever,
    reranker: CrossEncoderReranker,
    queries: list[dict[str, Any]],
    candidates_k: int = 30,
) -> dict[str, Any]:
    """Evaluate Stage 1 Hybrid RRF followed by Cross-Encoder ONNX INT8 reranking."""
    for q in queries[:5]:
        cands = retriever.search(
            q["query_text"], mode=RetrievalMode.HYBRID_RRF, top_k=candidates_k
        )
        reranker.rerank(query=q["query_text"], candidates=cands, top_k=candidates_k)

    recalls_5: list[float] = []
    recalls_10: list[float] = []
    recalls_30: list[float] = []
    rrs_10: list[float] = []
    ndcgs_10: list[float] = []
    stage1_ms_list: list[float] = []
    rerank_ms_list: list[float] = []
    e2e_ms_list: list[float] = []

    total = len(queries)
    for idx, q in enumerate(queries, start=1):
        rel_set = set(q["relevant_doc_ids"])
        t0 = time.perf_counter()
        cands = retriever.search(
            q["query_text"], mode=RetrievalMode.HYBRID_RRF, top_k=candidates_k
        )
        t_stage1 = (time.perf_counter() - t0) * 1000.0

        rerank_resp = reranker.rerank(
            query=q["query_text"], candidates=cands, top_k=candidates_k
        )
        t_e2e = (time.perf_counter() - t0) * 1000.0

        ret_ids = [r.doc_id for r in rerank_resp.results]
        recalls_5.append(compute_recall_at_k(ret_ids, rel_set, k=5))
        recalls_10.append(compute_recall_at_k(ret_ids, rel_set, k=10))
        recalls_30.append(compute_recall_at_k(ret_ids, rel_set, k=candidates_k))
        rrs_10.append(compute_rr_at_k(ret_ids, rel_set, k=10))
        ndcgs_10.append(compute_ndcg_at_k(ret_ids, rel_set, k=10))
        stage1_ms_list.append(t_stage1)
        rerank_ms_list.append(rerank_resp.rerank_latency_ms)
        e2e_ms_list.append(t_e2e)

        if idx % 50 == 0 or idx == total:
            logger.info("Stage 2 SciFact rerank progress: %d/%d queries", idx, total)

    rerank_arr = np.asarray(rerank_ms_list, dtype=np.float64)
    stage1_arr = np.asarray(stage1_ms_list, dtype=np.float64)
    return _summarize_metrics(
        config_name=f"hybrid_rrf + {reranker.backend.backend_name}",
        stage="stage2_e2e",
        recalls_5=recalls_5,
        recalls_10=recalls_10,
        recalls_30=recalls_30,
        rrs_10=rrs_10,
        ndcgs_10=ndcgs_10,
        latencies_ms=e2e_ms_list,
        extra={
            "stage1_p50_ms": round(float(np.percentile(stage1_arr, 50)), 2),
            "stage1_p95_ms": round(float(np.percentile(stage1_arr, 95)), 2),
            "rerank_p50_ms": round(float(np.percentile(rerank_arr, 50)), 2),
            "rerank_p95_ms": round(float(np.percentile(rerank_arr, 95)), 2),
        },
    )


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format BEIR SciFact evaluation results into Markdown."""
    hw = report["hardware"]
    sw = report["software"]
    ds = report["dataset"]
    rows = report["results"]

    lines = [
        "# TensorRAG-Engine — Real-World BEIR SciFact Benchmark Report",
        "",
        f"- **Date (UTC)** : `{report['timestamp_utc']}`",
        f"- **Hardware** : `{hw['cpu']}` (`{hw['logical_cores']}` logical cores, "
        f"`ort_intra_op_threads={hw['ort_intra_op_threads']}`)",
        f"- **Software** : Python `{sw['python']}`, PyTorch `{sw['torch']}`, "
        f"Transformers `{sw['transformers']}`, ONNX Runtime `{sw['onnxruntime']}`",
        f"- **Dataset** : `BEIR/SciFact` (`{ds['corpus_docs']}` PubMed abstracts indexed from "
        f"`{ds['raw_corpus_docs']}`, `{ds['test_queries']}` held-out test queries)",
        f"- **Qdrant** : `{report['qdrant_mode']}` (collection `{report['collection_name']}`, "
        f"indexed in `{report['ingest_seconds']:.1f}s`, `candidates_k={report['candidates_k']}`)",
        "",
        "## Retrieval & Reranking Quality + Latency (300 Held-Out Queries)",
        "",
        "| Configuration | Recall@5 | Recall@10 | Recall@30 | MRR@10 | NDCG@10 | Mean (ms) | "
        "P50 (ms) | P95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['config']}` | {r['recall_at_5']:.4f} | {r['recall_at_10']:.4f} | "
            f"{r['recall_at_30']:.4f} | {r['mrr_at_10']:.4f} | **{r['ndcg_at_10']:.4f}** | "
            f"{r['latency_mean_ms']:.2f} | {r['latency_p50_ms']:.2f} | {r['latency_p95_ms']:.2f} |"
        )

    stage2_rows = [r for r in rows if r["stage"] == "stage2_e2e"]
    rrf_row = next((r for r in rows if r["config"] == "hybrid_rrf"), None)
    if stage2_rows and rrf_row:
        s2 = stage2_rows[0]
        ndcg_delta = (s2["ndcg_at_10"] - rrf_row["ndcg_at_10"]) * 100.0
        lines.extend(
            [
                "",
                "## Stage 1 vs Stage 2 Summary",
                "",
                f"- **Reranking delta vs `hybrid_rrf`:** `{ndcg_delta:+.2f}` NDCG@10 points "
                f"(`{rrf_row['ndcg_at_10']:.4f}` -> `{s2['ndcg_at_10']:.4f}`)",
                f"- **Stage 2 E2E latency split:** Stage 1 `P50={s2['stage1_p50_ms']:.2f} ms` / "
                f"`P95={s2['stage1_p95_ms']:.2f} ms` + Cross-Encoder INT8 "
                f"`P50={s2['rerank_p50_ms']:.2f} ms` / `P95={s2['rerank_p95_ms']:.2f} ms`",
            ]
        )

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Dense, BM25, Hybrid RRF/DBSF, and ONNX INT8 reranking on BEIR SciFact."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/beir_scifact"))
    parser.add_argument("--collection", type=str, default="tensor_rag_beir_scifact_v1")
    parser.add_argument("--candidates-k", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--reranker-backend", type=str, default="onnx_int8_dynamic")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--in-memory", action="store_true")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument(
        "--output-json", type=Path, default=Path("benchmarks/results/beir_scifact.json")
    )
    parser.add_argument(
        "--output-md", type=Path, default=Path("benchmarks/results/beir_scifact.md")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus_path = args.data_dir / "corpus.jsonl"
    queries_path = args.data_dir / "queries_test.jsonl"
    manifest_path = args.data_dir / "manifest.json"

    chunks = load_corpus_jsonl(corpus_path)
    queries = load_scifact_queries(queries_path)
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )

    cfg = settings.model_copy(
        update={
            "collection_name": args.collection,
            "qdrant_collection": args.collection,
            "reranker_backend": args.reranker_backend,
            "reranker_batch_size": args.batch_size,
            "reranker_max_length": args.max_length,
            "retrieval_top_k": args.candidates_k,
            "default_top_k": args.top_k,
        }
    )

    if args.in_memory:
        qdrant_mode = "in_memory"
        client = QdrantClient(location=":memory:")
    else:
        qdrant_mode = "docker_server"
        client = QdrantClient(
            host=cfg.qdrant_host,
            port=cfg.qdrant_port,
            grpc_port=cfg.qdrant_grpc_port,
            prefer_grpc=cfg.qdrant_prefer_grpc,
            timeout=30,
            check_compatibility=False,
        )

    ingestor = HybridIngestor(client=client, cfg=cfg)
    ingest_seconds = 0.0
    already_indexed = (
        not args.in_memory
        and args.skip_ingest
        and client.collection_exists(collection_name=args.collection)
        and client.get_collection(args.collection).points_count == len(chunks)
    )
    if already_indexed:
        logger.info(
            "Reusing existing Qdrant collection '%s' (%d points)",
            args.collection,
            len(chunks),
        )
    else:
        logger.info(
            "Recreating Qdrant collection '%s' and indexing %d SciFact abstracts...",
            args.collection,
            len(chunks),
        )
        t_ing0 = time.perf_counter()
        ingestor.recreate_hybrid_collection()
        batch_chunk = 500
        for start in range(0, len(chunks), batch_chunk):
            sub = chunks[start : start + batch_chunk]
            ingestor.index_documents(sub, batch_size=64)
            logger.info("[ingest] %d/%d indexed", min(start + len(sub), len(chunks)), len(chunks))
        ingest_seconds = time.perf_counter() - t_ing0
        logger.info("Indexed %d SciFact docs in %.1fs", len(chunks), ingest_seconds)

    retriever = HybridRetriever(
        client=client,
        cfg=cfg,
        dense_embedder=ingestor.dense_embedder,
        sparse_embedder=ingestor.sparse_embedder,
    )

    results: list[dict[str, Any]] = []
    for mode in (
        RetrievalMode.DENSE_ONLY,
        RetrievalMode.BM25_ONLY,
        RetrievalMode.HYBRID_RRF,
        RetrievalMode.HYBRID_DBSF,
    ):
        logger.info("Evaluating Stage 1 '%s' on %d SciFact queries...", mode.value, len(queries))
        results.append(
            evaluate_stage1_mode(
                retriever=retriever,
                queries=queries,
                mode=mode,
                candidates_k=args.candidates_k,
            )
        )

    logger.info(
        "Evaluating Stage 2 (hybrid_rrf K=%d -> %s) on %d SciFact queries...",
        args.candidates_k,
        args.reranker_backend,
        len(queries),
    )
    reranker = CrossEncoderReranker.from_settings(cfg=cfg, use_cache=False)
    results.append(
        evaluate_stage2_rerank(
            retriever=retriever,
            reranker=reranker,
            queries=queries,
            candidates_k=args.candidates_k,
        )
    )

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "hardware": {
            "cpu": get_cpu_description(),
            "logical_cores": os.cpu_count(),
            "ort_intra_op_threads": cfg.ort_intra_op_threads,
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnxruntime": ort.__version__,
        },
        "dataset": {
            "name": "beir/scifact",
            "raw_corpus_docs": manifest.get("raw_corpus_docs", len(chunks)),
            "corpus_docs": len(chunks),
            "test_queries": len(queries),
            "sampling_rule": manifest.get("sampling_rule", "unknown"),
        },
        "qdrant_mode": qdrant_mode,
        "collection_name": args.collection,
        "ingest_seconds": round(ingest_seconds, 2),
        "candidates_k": args.candidates_k,
        "top_k": args.top_k,
        "results": results,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = format_markdown_report(report)
    args.output_md.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    logger.info("Saved SciFact reports to %s and %s", args.output_json, args.output_md)


if __name__ == "__main__":
    main()
