#!/usr/bin/env python3
"""Official latency, TTFT, and SSE streaming throughput benchmark harness for TensorRAG-Engine.

Protocols supported (--mode):
- live_qdrant: End-to-End FastAPI SSE with real FastEmbed (Dense BGE + Sparse BM25) and live
  Docker Qdrant hybrid search + ONNX INT8 reranking.
- in_memory: Isolates Cross-Encoder CPU reranking & async SSE concurrency (load_embedders=False,
  in-memory corpus without Qdrant network calls).
- both (default): Runs live_qdrant and in_memory sequentially on identical queries and corpus.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import logging
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import onnxruntime as ort
import psutil
import torch
import transformers
from fastembed import SparseTextEmbedding, TextEmbedding

from tensor_rag import __version__
from tensor_rag.api import EngineRuntimeState, create_app
from tensor_rag.config import settings
from tensor_rag.generator import GroundedLLMGenerator
from tensor_rag.ingestion import load_corpus_jsonl
from tensor_rag.reranker_onnx import CrossEncoderReranker
from tensor_rag.retrieval import DEFAULT_FALLBACK_CORPUS, HybridRetriever
from tensor_rag.schemas import DocumentChunk

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("run_latency_bench")


class _OfflineAsyncQdrantClient:
    """Offline async Qdrant stub ensuring in-memory isolation never hits localhost:6333."""

    async def query_points(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("in_memory_isolation_mode")

    async def close(self) -> None:
        return None


class _OfflineSyncQdrantClient:
    """Offline sync Qdrant stub paired with _OfflineAsyncQdrantClient."""

    def query_points(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("in_memory_isolation_mode")

    def close(self) -> None:
        return None


def get_cpu_description() -> str:
    """Return host CPU model string from /proc/cpuinfo or platform fallback."""
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8").splitlines():
                if "model name" in line.lower():
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def load_benchmark_corpus(target_size: int = 30) -> tuple[list[DocumentChunk], str]:
    """Load Travel & Airlines corpus.jsonl when available, else expanded fallback corpus."""
    if settings.corpus_path.is_file():
        chunks = load_corpus_jsonl(settings.corpus_path)
        if len(chunks) >= target_size:
            return chunks, f"{settings.corpus_path} ({len(chunks)} docs)"

    expanded: list[DocumentChunk] = []
    for idx in range(target_size):
        base = DEFAULT_FALLBACK_CORPUS[idx % len(DEFAULT_FALLBACK_CORPUS)]
        repeat = 1 + (idx % 3)
        expanded.append(
            DocumentChunk(
                doc_id=f"{base.doc_id}_part{idx + 1:02d}",
                title=f"{base.title} (Section {idx + 1})",
                text=" ".join([base.text] * repeat),
                metadata=dict(base.metadata),
            )
        )
    return expanded, f"expanded_fallback ({len(expanded)} docs)"


def build_query_workload(num_queries: int = 200) -> list[str]:
    """Load real benchmark queries from data/queries.jsonl (cycling deterministically)."""
    if settings.queries_path.is_file():
        raw_queries: list[str] = []
        for line in settings.queries_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            q_text = str(item.get("query_text") or item.get("query") or "").strip()
            if q_text:
                raw_queries.append(q_text)
        if raw_queries:
            return [raw_queries[i % len(raw_queries)] for i in range(num_queries)]

    templates = [
        "How does Qdrant Reciprocal Rank Fusion combine dense and sparse BM25 scores?",
        "Why execute ONNX Runtime session.run inside a ThreadPoolExecutor in FastAPI?",
        "How does INT8 dynamic quantization reduce P95 latency on Cross-Encoder models?",
        "What causes error code ERR_QDRANT_TIMEOUT_504 during hybrid prefetch queries?",
        "How does length-sorted dynamic batching reduce padding overhead in MiniLM?",
        "How is Retrieval TTFT measured on the Server-Sent Events POST /v1/query/stream endpoint?",
        "What is the optimal intra_op_num_threads setting for ONNX Runtime on CPU?",
        "Why use Reciprocal Rank Fusion instead of a linear combination of cosine and BM25?",
    ]
    return [templates[i % len(templates)] for i in range(num_queries)]


async def consume_sse_stream_and_measure(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
) -> dict[str, float]:
    """Send POST /v1/query/stream and measure exact client TTFT at SSE event: citations."""
    t0 = time.perf_counter()
    client_ttft_ms: float | None = None
    citations_data: dict[str, Any] = {}
    current_event = ""

    async with client.stream("POST", "/v1/query/stream", json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                raw_data = line.split(":", 1)[1].strip()
                if current_event == "citations" and client_ttft_ms is None:
                    client_ttft_ms = (time.perf_counter() - t0) * 1000.0
                    citations_data = json.loads(raw_data)

    total_client_ms = (time.perf_counter() - t0) * 1000.0
    bd = citations_data.get("latency_breakdown", {})

    return {
        "embedding_ms": float(bd.get("embedding_ms", 0.0)),
        "qdrant_hybrid_ms": float(bd.get("qdrant_hybrid_ms", 0.0)),
        "rerank_ms": float(bd.get("rerank_ms", 0.0)),
        "server_retrieval_ttft_ms": float(bd.get("retrieval_ttft_ms", 0.0)),
        "client_sse_ttft_ms": float(
            client_ttft_ms if client_ttft_ms is not None else total_client_ms
        ),
        "total_stream_ms": float(total_client_ms),
    }


def summarize_distribution(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "std_ms": round(float(np.std(arr)), 2),
    }


async def benchmark_single_configuration(
    retriever_mode: Literal["live_qdrant", "in_memory"],
    config_label: str,
    backend_name: str,
    length_sort: bool,
    batch_size: int,
    pool_workers: int,
    warmup_queries: list[str],
    eval_queries: list[str],
    candidates_k: int,
    top_k: int,
    concurrency: int,
    corpus_chunks: list[DocumentChunk],
    dense_embedder: TextEmbedding | None,
    sparse_embedder: SparseTextEmbedding | None,
) -> dict[str, Any]:
    """Run warm-up + 200 sequential + concurrent SSE requests for one config & protocol."""
    logger.info(
        "=== [%s] Configuration: %s (backend=%s) ===",
        retriever_mode,
        config_label,
        backend_name,
    )
    CrossEncoderReranker.clear_cache()
    gc.collect()

    cfg = settings.model_copy(
        update={
            "reranker_backend": backend_name,
            "reranker_length_sort": length_sort,
            "reranker_batch_size": batch_size,
            "reranker_top_k": top_k,
            "cpu_pool_max_workers": pool_workers,
            "enable_query_cache": False,
            "llm_provider": "deterministic_extractive",
        }
    )

    t_load0 = time.perf_counter()
    reranker = CrossEncoderReranker.from_settings(
        cfg=cfg, backend_override=backend_name, use_cache=False
    )
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    if retriever_mode == "live_qdrant":
        retriever = HybridRetriever(
            cfg=cfg,
            dense_embedder=dense_embedder,
            sparse_embedder=sparse_embedder,
            fallback_corpus=corpus_chunks,
            load_embedders=True,
        )
        exists = await retriever.async_client.collection_exists(cfg.collection_name)
        if not exists:
            await retriever.close()
            raise RuntimeError(
                f"Live Qdrant collection '{cfg.collection_name}' does not exist. "
                "Run `python -m tensor_rag.ingestion` first."
            )
        info = await retriever.async_client.get_collection(cfg.collection_name)
        points_count = int(info.points_count or 0)
        if points_count < candidates_k:
            await retriever.close()
            raise RuntimeError(
                f"Live Qdrant collection '{cfg.collection_name}' only has {points_count} "
                f"points (< candidates_k={candidates_k})."
            )
    else:
        retriever = HybridRetriever(
            client=_OfflineSyncQdrantClient(),  # type: ignore[arg-type]
            async_client=_OfflineAsyncQdrantClient(),  # type: ignore[arg-type]
            cfg=cfg,
            fallback_corpus=corpus_chunks,
            load_embedders=False,
        )

    generator = GroundedLLMGenerator(cfg=cfg)
    cpu_pool = ThreadPoolExecutor(
        max_workers=pool_workers,
        thread_name_prefix=f"bench_{retriever_mode}_{backend_name}",
    )

    runtime_state = EngineRuntimeState(
        cfg=cfg,
        retriever=retriever,
        default_reranker=reranker,
        generator=generator,
        cpu_pool=cpu_pool,
    )
    app = create_app(cfg=cfg, custom_state=runtime_state)
    transport = httpx.ASGITransport(app=app)
    process = psutil.Process(os.getpid())

    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://benchmark") as client:
            for wq in warmup_queries:
                await consume_sse_stream_and_measure(
                    client,
                    {
                        "query": wq,
                        "retrieval_mode": "hybrid_rrf",
                        "candidates_k": candidates_k,
                        "top_k": top_k,
                        "reranker_backend": backend_name,
                        "generate_answer": True,
                    },
                )

            emb_list: list[float] = []
            qdr_list: list[float] = []
            rerank_list: list[float] = []
            ttft_list: list[float] = []
            total_list: list[float] = []

            t_seq_start = time.perf_counter()
            for eq in eval_queries:
                m = await consume_sse_stream_and_measure(
                    client,
                    {
                        "query": eq,
                        "retrieval_mode": "hybrid_rrf",
                        "candidates_k": candidates_k,
                        "top_k": top_k,
                        "reranker_backend": backend_name,
                        "generate_answer": True,
                    },
                )
                emb_list.append(m["embedding_ms"])
                qdr_list.append(m["qdrant_hybrid_ms"])
                rerank_list.append(m["rerank_ms"])
                ttft_list.append(m["client_sse_ttft_ms"])
                total_list.append(m["total_stream_ms"])

            seq_elapsed_sec = time.perf_counter() - t_seq_start
            seq_qps = (
                len(eval_queries) / seq_elapsed_sec if seq_elapsed_sec > 0 else 0.0
            )

            concurrent_queries = eval_queries[: max(concurrency * 3, 30)]
            conc_ttft_list: list[float] = []
            t_conc_start = time.perf_counter()

            for idx in range(0, len(concurrent_queries), concurrency):
                batch_qs = concurrent_queries[idx : idx + concurrency]
                tasks = [
                    consume_sse_stream_and_measure(
                        client,
                        {
                            "query": q,
                            "retrieval_mode": "hybrid_rrf",
                            "candidates_k": candidates_k,
                            "top_k": top_k,
                            "reranker_backend": backend_name,
                            "generate_answer": True,
                        },
                    )
                    for q in batch_qs
                ]
                batch_metrics = await asyncio.gather(*tasks)
                for bm in batch_metrics:
                    conc_ttft_list.append(bm["client_sse_ttft_ms"])

            conc_elapsed_sec = time.perf_counter() - t_conc_start
            conc_qps = (
                len(concurrent_queries) / conc_elapsed_sec if conc_elapsed_sec > 0 else 0.0
            )
            rss_mb = process.memory_info().rss / (1024.0 * 1024.0)

    finally:
        await retriever.close()
        cpu_pool.shutdown(wait=True)

    return {
        "protocol_mode": retriever_mode,
        "config_label": config_label,
        "backend": backend_name,
        "length_sort": length_sort,
        "batch_size": batch_size,
        "pool_workers": pool_workers,
        "load_time_ms": round(load_ms, 2),
        "rss_memory_mb": round(rss_mb, 1),
        "sequential_qps": round(seq_qps, 2),
        "concurrent_qps": round(conc_qps, 2),
        "embedding_latency": summarize_distribution(emb_list),
        "qdrant_hybrid_latency": summarize_distribution(qdr_list),
        "rerank_latency": summarize_distribution(rerank_list),
        "sse_retrieval_ttft": summarize_distribution(ttft_list),
        "concurrent_sse_ttft": summarize_distribution(conc_ttft_list),
        "end_to_end_stream": summarize_distribution(total_list),
    }


def _apply_relative_gains(configs: list[dict[str, Any]]) -> None:
    if not configs:
        return
    base_ttft_p95 = configs[0]["sse_retrieval_ttft"]["p95_ms"]
    base_rerank_p95 = configs[0]["rerank_latency"]["p95_ms"]
    for c in configs:
        ttft_p95 = c["sse_retrieval_ttft"]["p95_ms"]
        rerank_p95 = c["rerank_latency"]["p95_ms"]
        c["ttft_p95_reduction_pct_vs_baseline"] = round(
            ((base_ttft_p95 - ttft_p95) / base_ttft_p95 * 100.0)
            if base_ttft_p95 > 0
            else 0.0,
            2,
        )
        c["rerank_p95_reduction_pct_vs_baseline"] = round(
            ((base_rerank_p95 - rerank_p95) / base_rerank_p95 * 100.0)
            if base_rerank_p95 > 0
            else 0.0,
            2,
        )


def _format_protocol_tables(
    section_title: str,
    subtitle: str,
    configs: list[dict[str, Any]],
) -> list[str]:
    t1_header = (
        "| Configuration | Rerank P50 (ms) | Rerank P95 (ms) | SSE TTFT P50 (ms) | "
        "SSE TTFT P95 (ms) | SSE TTFT P99 (ms) | Gain P95 vs FP32 | "
        "Debit Seq (QPS) | Debit Conc-10 (QPS) | RAM (MB) |"
    )
    t1_sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"

    t2_header = (
        "| Configuration | Embedding P95 (ms) | Qdrant Hybrid P95 (ms) | "
        "Cross-Encoder Rerank P95 (ms) | SSE Citations TTFT P95 (ms) | Total Stream P95 (ms) |"
    )
    t2_sep = "| :--- | :---: | :---: | :---: | :---: | :---: |"

    lines = [
        section_title,
        "",
        subtitle,
        "",
        t1_header,
        t1_sep,
    ]
    for c in configs:
        gain = c.get("ttft_p95_reduction_pct_vs_baseline", 0.0)
        gain_str = (
            f"{gain:+.1f}%"
            if c["config_label"] != "1_baseline_pytorch_fp32_sync"
            else "Ref (0.0%)"
        )
        lines.append(
            f"| `{c['config_label']}` | {c['rerank_latency']['p50_ms']:.2f} | "
            f"**{c['rerank_latency']['p95_ms']:.2f}** | "
            f"**{c['sse_retrieval_ttft']['p50_ms']:.2f}** | "
            f"**{c['sse_retrieval_ttft']['p95_ms']:.2f}** | "
            f"{c['sse_retrieval_ttft']['p99_ms']:.2f} | "
            f"**{gain_str}** | {c['sequential_qps']:.2f} | "
            f"{c['concurrent_qps']:.2f} | {c['rss_memory_mb']:.1f} |"
        )

    lines.extend(
        [
            "",
            "### Decomposition Granulaire P95 (Embedding + Qdrant + Cross-Encoder = TTFT)",
            "",
            t2_header,
            t2_sep,
        ]
    )
    for c in configs:
        lines.append(
            f"| `{c['config_label']}` | {c['embedding_latency']['p95_ms']:.2f} | "
            f"{c['qdrant_hybrid_latency']['p95_ms']:.2f} | "
            f"{c['rerank_latency']['p95_ms']:.2f} | "
            f"**{c['sse_retrieval_ttft']['p95_ms']:.2f}** | "
            f"{c['end_to_end_stream']['p95_ms']:.2f} |"
        )
    lines.append("")
    return lines


def generate_markdown_summary(report: dict[str, Any]) -> str:
    """Format dual-protocol latency & SSE TTFT report into benchmarks/results/latest.md."""
    proto = report["protocol"]
    hw = report["hardware"]
    sw = report["software"]

    lines = [
        f"# TensorRAG-Engine v{__version__} - Latency & SSE TTFT Benchmark Report",
        "",
        f"- **Date (UTC)** : `{report['timestamp_utc']}`",
        f"- **Materiel** : `{hw['cpu']}` (`{hw['logical_cores']}` coeurs logiques, "
        f"`ort_intra_op_threads={hw['ort_intra_op_threads']}`)",
        f"- **Versions** : Python `{sw['python']}`, PyTorch `{sw['torch']}`, "
        f"Transformers `{sw['transformers']}`, ONNX Runtime `{sw['onnxruntime']}`",
        f"- **Protocole** : `{proto['num_queries']}` requetes mesurees apres "
        f"`{proto['warmup_queries']}` requetes de warm-up, `{proto['candidates_k']}` "
        f"candidats/requete -> Top-`{proto['top_k']}`, Concurrence = `{proto['concurrency']}`, "
        f"Dataset = `{proto['dataset']}`",
        "",
    ]

    live_configs = report.get("end_to_end_live_qdrant", [])
    if live_configs:
        lines.extend(
            _format_protocol_tables(
                section_title=(
                    "## 1. End-to-End (Live Docker Qdrant) — Primary TTFT "
                    f"({proto['num_queries']} Queries, K={proto['candidates_k']})"
                ),
                subtitle=(
                    "> Real FastEmbed (`BAAI/bge-small-en-v1.5` + `Qdrant/bm25`) query encoding "
                    "and live Docker `qdrant/qdrant:v1.16.0` hybrid RRF search + Cross-Encoder "
                    "reranking inside FastAPI ASGI (`deterministic_extractive` generation)."
                ),
                configs=live_configs,
            )
        )

    in_mem_configs = report.get("in_memory_reranker_isolation", [])
    if in_mem_configs:
        lines.extend(
            _format_protocol_tables(
                section_title=(
                    "## 2. In-Memory (Isolates Cross-Encoder Reranker, `load_embedders=False`) "
                    f"({proto['num_queries']} Queries, K={proto['candidates_k']})"
                ),
                subtitle=(
                    "> Same 200 queries and 120-document corpus executed with FastEmbed disabled "
                    "and an offline Qdrant stub to isolate CPU reranking and async SSE concurrency "
                    "overhead without Stage 1 embedding or Qdrant server calls."
                ),
                configs=in_mem_configs,
            )
        )

    lines.append(
        "> **Protocol Summary:** End-to-End (Live Docker Qdrant) is the primary user-facing TTFT "
        "metric because it includes real Dense+BM25 query embedding and Qdrant hybrid search; "
        "In-Memory is retained separately to isolate Stage 2 CPU reranking speedups."
    )
    return "\n".join(lines) + "\n"


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    warmup_qs = build_query_workload(args.warmup)
    eval_qs = build_query_workload(args.num_queries)
    corpus_chunks, dataset_desc = load_benchmark_corpus(target_size=max(args.candidates_k, 30))

    onnx_dir = settings.reranker_models_dir
    has_onnx = (onnx_dir / "model_fp32.onnx").is_file() and (
        onnx_dir / "model_int8_dynamic.onnx"
    ).is_file()
    if not has_onnx:
        raise FileNotFoundError(
            f"Artefacts ONNX introuvables dans '{onnx_dir}'. "
            "Executez d'abord : python scripts/quantize_models.py"
        )

    specs = [
        ("1_baseline_pytorch_fp32_sync", "pytorch_fp32", False, args.batch_size, 1),
        ("2_onnx_fp32", "onnx_fp32", False, args.batch_size, args.concurrency_workers),
        (
            "3_onnx_int8_async_batched",
            "onnx_int8_dynamic",
            True,
            args.batch_size,
            args.concurrency_workers,
        ),
    ]

    dense_embedder: TextEmbedding | None = None
    sparse_embedder: SparseTextEmbedding | None = None
    if args.mode in ("both", "live_qdrant"):
        logger.info(
            "Pre-loading FastEmbed models (%s, %s)...",
            settings.dense_model_name,
            settings.sparse_model_name,
        )
        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        dense_embedder = TextEmbedding(
            model_name=settings.dense_model_name,
            cache_dir=str(settings.cache_dir),
        )
        sparse_embedder = SparseTextEmbedding(
            model_name=settings.sparse_model_name,
            cache_dir=str(settings.cache_dir),
        )

    live_results: list[dict[str, Any]] = []
    if args.mode in ("both", "live_qdrant"):
        for label, backend, l_sort, b_size, workers in specs:
            res = await benchmark_single_configuration(
                retriever_mode="live_qdrant",
                config_label=label,
                backend_name=backend,
                length_sort=l_sort,
                batch_size=b_size,
                pool_workers=workers,
                warmup_queries=warmup_qs,
                eval_queries=eval_qs,
                candidates_k=args.candidates_k,
                top_k=args.top_k,
                concurrency=args.concurrency,
                corpus_chunks=corpus_chunks,
                dense_embedder=dense_embedder,
                sparse_embedder=sparse_embedder,
            )
            live_results.append(res)
        _apply_relative_gains(live_results)

    in_mem_results: list[dict[str, Any]] = []
    if args.mode in ("both", "in_memory"):
        for label, backend, l_sort, b_size, workers in specs:
            res = await benchmark_single_configuration(
                retriever_mode="in_memory",
                config_label=label,
                backend_name=backend,
                length_sort=l_sort,
                batch_size=b_size,
                pool_workers=workers,
                warmup_queries=warmup_qs,
                eval_queries=eval_qs,
                candidates_k=args.candidates_k,
                top_k=args.top_k,
                concurrency=args.concurrency,
                corpus_chunks=corpus_chunks,
                dense_embedder=None,
                sparse_embedder=None,
            )
            in_mem_results.append(res)
        _apply_relative_gains(in_mem_results)

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "hardware": {
            "cpu": get_cpu_description(),
            "logical_cores": os.cpu_count(),
            "ort_intra_op_threads": settings.ort_intra_op_threads,
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnxruntime": ort.__version__,
        },
        "protocol": {
            "mode": args.mode,
            "num_queries": args.num_queries,
            "warmup_queries": args.warmup,
            "candidates_k": args.candidates_k,
            "top_k": args.top_k,
            "batch_size": args.batch_size,
            "concurrency": args.concurrency,
            "dataset": dataset_desc,
        },
        "end_to_end_live_qdrant": live_results,
        "in_memory_reranker_isolation": in_mem_results,
        "configurations": live_results if live_results else in_mem_results,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_text = generate_markdown_summary(report)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md_text, encoding="utf-8")

    logger.info(
        "Benchmark termine. Rapports ecrits dans %s et %s",
        args.output_json,
        args.output_md,
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Latency, TTFT, and SSE streaming throughput benchmark."
    )
    parser.add_argument(
        "--mode",
        choices=["both", "live_qdrant", "in_memory"],
        default="both",
        help="Benchmark protocol: live_qdrant, in_memory, or both (default: both).",
    )
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--candidates-k", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--concurrency-workers", type=int, default=4)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("benchmarks/results/latest.json"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("benchmarks/results/latest.md"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
