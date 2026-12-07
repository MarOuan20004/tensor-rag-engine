#!/usr/bin/env python3
"""Official latency, TTFT, and SSE streaming throughput benchmark harness for TensorRAG-Engine.

Protocol:
- 20 warmup queries + 200 measured queries per configuration.
- Compares 3 configurations:
  (1) Baseline PyTorch FP32 (length_sort=False)
  (2) ONNX Runtime FP32
  (3) ONNX Runtime INT8 Dynamic + Async ThreadPoolExecutor + Dynamic Batching (length_sort=True)
- Measures exact stage latency decomposition:
  Embedding ms + Qdrant Hybrid ms + ONNX Rerank ms = Retrieval TTFT ms (SSE Event #1)
- Executes concurrent load test (concurrency=10) to validate event-loop non-blocking behavior.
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
from typing import Any

import httpx
import numpy as np
import onnxruntime as ort
import psutil
import torch
import transformers

from tensor_rag import __version__
from tensor_rag.api import EngineRuntimeState, create_app
from tensor_rag.config import settings
from tensor_rag.generator import GroundedLLMGenerator
from tensor_rag.reranker_onnx import CrossEncoderReranker
from tensor_rag.retrieval import DEFAULT_FALLBACK_CORPUS, HybridRetriever
from tensor_rag.schemas import DocumentChunk

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("run_latency_bench")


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


def build_expanded_corpus(target_size: int = 30) -> list[DocumentChunk]:
    """Construit un pool de candidats techniques de longueurs variees pour le benchmark."""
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
    return expanded


def build_query_workload(num_queries: int = 200) -> list[str]:
    """Genere 200 requetes techniques reproductibles."""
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
    return [f"{templates[i % len(templates)]} [req_id={i + 1}]" for i in range(num_queries)]


async def consume_sse_stream_and_measure(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
) -> dict[str, float]:
    """Envoie une requete POST /v1/query/stream et mesure exactement l'arrivee du 1er event SSE."""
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
) -> dict[str, Any]:
    """Execute le benchmark complet (Warm-up + 200 requetes + salve concurrente)
    pour une configuration.
    """
    logger.info(
        "=== Benchmark Configuration : %s (backend=%s) ===",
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

    corpus = build_expanded_corpus(target_size=max(candidates_k, 30))
    retriever = HybridRetriever(cfg=cfg, fallback_corpus=corpus, load_embedders=False)
    generator = GroundedLLMGenerator(cfg=cfg)
    cpu_pool = ThreadPoolExecutor(
        max_workers=pool_workers,
        thread_name_prefix=f"bench_{backend_name}",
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
            # Warm-up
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

            # Sequential measured queries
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

            # Concurrent load test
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


def generate_markdown_summary(report: dict[str, Any]) -> str:
    """Formate le rapport Markdown officiel benchmarks/results/latest.md."""
    proto = report["protocol"]
    hw = report["hardware"]
    sw = report["software"]
    configs = report["configurations"]

    hw_desc = (
        f"- **Materiel** : `{hw['cpu']}` (`{hw['logical_cores']}` coeurs logiques, "
        f"`ort_intra_op_threads={hw['ort_intra_op_threads']}`)"
    )
    sw_desc = (
        f"- **Versions** : Python `{sw['python']}`, PyTorch `{sw['torch']}`, "
        f"Transformers `{sw['transformers']}`, ONNX Runtime `{sw['onnxruntime']}`"
    )
    proto_desc = (
        f"- **Protocole** : `{proto['num_queries']}` requetes mesurees apres "
        f"`{proto['warmup_queries']}` requetes de warm-up, "
        f"`{proto['candidates_k']}` candidats/requete "
        f"-> Top-`{proto['top_k']}`, Concurrence = `{proto['concurrency']}`"
    )

    t1_header = (
        "| Configuration | Rerank P50 (ms) | Rerank P95 (ms) | SSE TTFT P50 (ms) | "
        "SSE TTFT P95 (ms) | SSE TTFT P99 (ms) | Gain P95 vs FP32 | "
        "Debit Seq (QPS) | Debit Conc-10 (QPS) | RAM (MB) |"
    )
    t1_sep = (
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )

    lines = [
        f"# TensorRAG-Engine v{__version__} - Latency & SSE TTFT Benchmark Report",
        "",
        f"- **Date (UTC)** : `{report['timestamp_utc']}`",
        hw_desc,
        sw_desc,
        proto_desc,
        "",
        "## 1. Comparaison des 3 Configurations (200 Requetes, K=30 Candidats)",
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
        c_line = (
            f"| `{c['config_label']}` | {c['rerank_latency']['p50_ms']:.2f} | "
            f"**{c['rerank_latency']['p95_ms']:.2f}** | "
            f"**{c['sse_retrieval_ttft']['p50_ms']:.2f}** | "
            f"**{c['sse_retrieval_ttft']['p95_ms']:.2f}** | "
            f"{c['sse_retrieval_ttft']['p99_ms']:.2f} | "
            f"**{gain_str}** | {c['sequential_qps']:.2f} | "
            f"{c['concurrent_qps']:.2f} | {c['rss_memory_mb']:.1f} |"
        )
        lines.append(c_line)

    t2_header = (
        "| Configuration | Embedding P95 (ms) | Qdrant Hybrid P95 (ms) | "
        "Cross-Encoder Rerank P95 (ms) | SSE Citations TTFT P95 (ms) | Total Stream P95 (ms) |"
    )
    t2_sep = "| :--- | :---: | :---: | :---: | :---: | :---: |"

    lines.extend(
        [
            "",
            "## 2. Decomposition Granulaire de Latence P95 "
            "(Embedding + Qdrant + ONNX Rerank = TTFT)",
            "",
            t2_header,
            t2_sep,
        ]
    )

    for c in configs:
        t2_line = (
            f"| `{c['config_label']}` | {c['embedding_latency']['p95_ms']:.2f} | "
            f"{c['qdrant_hybrid_latency']['p95_ms']:.2f} | "
            f"{c['rerank_latency']['p95_ms']:.2f} | "
            f"**{c['sse_retrieval_ttft']['p95_ms']:.2f}** | "
            f"{c['end_to_end_stream']['p95_ms']:.2f} |"
        )
        lines.append(t2_line)

    lines.extend(
        [
            "",
            "> **Protocol Note:** This harness executes FastAPI ASGI in-process using the "
            "in-memory fallback retriever (`load_embedders=False`) to isolate CPU cross-encoder "
            "reranking and async SSE concurrency overhead without external network jitter.",
        ]
    )

    return "\n".join(lines) + "\n"


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    warmup_qs = build_query_workload(args.warmup)
    eval_qs = build_query_workload(args.num_queries)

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
        (
            "2_onnx_fp32",
            "onnx_fp32",
            False,
            args.batch_size,
            args.concurrency_workers,
        ),
        (
            "3_onnx_int8_async_batched",
            "onnx_int8_dynamic",
            True,
            args.batch_size,
            args.concurrency_workers,
        ),
    ]

    config_results: list[dict[str, Any]] = []
    for label, backend, l_sort, b_size, workers in specs:
        res = await benchmark_single_configuration(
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
        )
        config_results.append(res)

    base_ttft_p95 = config_results[0]["sse_retrieval_ttft"]["p95_ms"]
    base_rerank_p95 = config_results[0]["rerank_latency"]["p95_ms"]
    for c in config_results:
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
            "num_queries": args.num_queries,
            "warmup_queries": args.warmup,
            "candidates_k": args.candidates_k,
            "top_k": args.top_k,
            "batch_size": args.batch_size,
            "concurrency": args.concurrency,
        },
        "configurations": config_results,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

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
        "--num-queries",
        type=int,
        default=200,
        help="Nombre de requetes (defaut : 200).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Requetes de chauffe (defaut : 20).",
    )
    parser.add_argument(
        "--candidates-k",
        type=int,
        default=30,
        help="Candidats Stage 1 (defaut : 30).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Passages retournes Stage 2 (defaut : 5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Taille de mini-batch Cross-Encoder.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Requetes SSE simultanees.",
    )
    parser.add_argument(
        "--concurrency-workers",
        type=int,
        default=4,
        help="Workers ThreadPoolExecutor.",
    )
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
