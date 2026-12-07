"""Automated Information Retrieval benchmark comparing Dense, BM25, Hybrid RRF, and DBSF."""

import argparse
import json
import math
import platform
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

from tensor_rag.config import settings
from tensor_rag.ingestion import HybridIngestor, load_corpus_jsonl
from tensor_rag.retrieval import HybridRetriever
from tensor_rag.schemas import BenchmarkQuery, RetrievalMetricsSummary, RetrievalMode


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


def load_queries_jsonl(queries_path: Path) -> list[BenchmarkQuery]:
    """Load annotated benchmark queries from JSONL."""
    if not queries_path.exists():
        raise FileNotFoundError(
            f"Fichier requetes introuvable : {queries_path}. "
            "Executez d'abord `python3 scripts/generate_benchmark_corpus.py`."
        )
    queries: list[BenchmarkQuery] = []
    with queries_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(BenchmarkQuery.model_validate_json(line))
    return queries


def compute_recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute Recall@K for a single query."""
    if not relevant_ids:
        return 0.0
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def compute_rr_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute Reciprocal Rank at K (RR@K) for a single query."""
    for idx, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / idx
    return 0.0


def compute_ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute binary NDCG@K for a single query."""
    if not relevant_ids:
        return 0.0
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(k, len(relevant_ids))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_mode(
    retriever: HybridRetriever,
    queries: list[BenchmarkQuery],
    mode: RetrievalMode,
    top_k: int = 10,
) -> RetrievalMetricsSummary:
    """Run all benchmark queries for a given RetrievalMode and aggregate metrics."""
    # Warm-up sur 3 requetes pour stabiliser les caches ONNX et Qdrant
    for q in queries[:3]:
        retriever.search(q.query_text, mode=mode, top_k=top_k)

    recalls_5: list[float] = []
    recalls_10: list[float] = []
    rrs_10: list[float] = []
    ndcgs_10: list[float] = []
    latencies_ms: list[float] = []
    cat_ndcgs: dict[str, list[float]] = defaultdict(list)

    for q in queries:
        rel_set = set(q.relevant_doc_ids)
        t0 = time.perf_counter()
        results = retriever.search(q.query_text, mode=mode, top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        ret_ids = [r.doc_id for r in results]
        r5 = compute_recall_at_k(ret_ids, rel_set, k=5)
        r10 = compute_recall_at_k(ret_ids, rel_set, k=10)
        rr10 = compute_rr_at_k(ret_ids, rel_set, k=10)
        ndcg10 = compute_ndcg_at_k(ret_ids, rel_set, k=10)

        recalls_5.append(r5)
        recalls_10.append(r10)
        rrs_10.append(rr10)
        ndcgs_10.append(ndcg10)
        latencies_ms.append(elapsed_ms)
        cat_ndcgs[q.category.value].append(ndcg10)

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    return RetrievalMetricsSummary(
        mode=mode,
        num_queries=len(queries),
        recall_at_5=round(float(np.mean(recalls_5)), 4),
        recall_at_10=round(float(np.mean(recalls_10)), 4),
        mrr_at_10=round(float(np.mean(rrs_10)), 4),
        ndcg_at_10=round(float(np.mean(ndcgs_10)), 4),
        latency_mean_ms=round(float(np.mean(lat_arr)), 2),
        latency_p50_ms=round(float(np.percentile(lat_arr, 50)), 2),
        latency_p95_ms=round(float(np.percentile(lat_arr, 95)), 2),
        by_category_ndcg_at_10={
            cat: round(float(np.mean(vals)), 4) for cat, vals in cat_ndcgs.items()
        },
    )


def format_markdown_report(
    summaries: list[RetrievalMetricsSummary],
    category_counts: dict[str, int],
    qdrant_mode: str,
) -> str:
    """Format benchmark summaries into a clean Markdown report."""
    total_queries = summaries[0].num_queries if summaries else 0
    lex_n = category_counts.get("exact_lexical", 0)
    sem_n = category_counts.get("semantic_paraphrase", 0)
    mix_n = category_counts.get("mixed_hybrid", 0)
    lines = [
        "# TensorRAG-Engine - Stage 1 Hybrid Retrieval Benchmark Report",
        "",
        f"- **Date (UTC)** : `{datetime.now(UTC).isoformat()}`",
        f"- **CPU** : `{get_cpu_description()}` | Python `{platform.python_version()}`",
        f"- **Qdrant Mode** : `{qdrant_mode}`",
        "",
        f"## 1. Global Retrieval Quality & Latency ({total_queries} Queries)",
        "",
        "| Mode | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Mean (ms) | P50 (ms) | P95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.mode.value}` | {s.recall_at_5:.4f} | {s.recall_at_10:.4f} | "
            f"{s.mrr_at_10:.4f} | **{s.ndcg_at_10:.4f}** | {s.latency_mean_ms:.2f} | "
            f"{s.latency_p50_ms:.2f} | {s.latency_p95_ms:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Stratified NDCG@10 by Query Category",
            "",
            f"| Mode | Exact Lexical ({lex_n}) | Semantic Paraphrase ({sem_n}) "
            f"| Mixed Hybrid ({mix_n}) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for s in summaries:
        lex = s.by_category_ndcg_at_10.get("exact_lexical", 0.0)
        sem = s.by_category_ndcg_at_10.get("semantic_paraphrase", 0.0)
        mix = s.by_category_ndcg_at_10.get("mixed_hybrid", 0.0)
        lines.append(f"| `{s.mode.value}` | {lex:.4f} | {sem:.4f} | {mix:.4f} |")

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1 Hybrid Retrieval benchmark.")
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Use ephemeral QdrantClient(location=':memory:') and ingest corpus.jsonl locally.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the full Stage 1 retrieval benchmark across all 4 retrieval modes."""
    args = parse_args()
    queries = load_queries_jsonl(settings.queries_path)
    category_counts = Counter(q.category.value for q in queries)

    if args.in_memory:
        qdrant_mode = "in_memory"
        client = QdrantClient(location=":memory:")
        ingestor = HybridIngestor(client=client, cfg=settings)
        ingestor.recreate_hybrid_collection()
        chunks = load_corpus_jsonl(settings.corpus_path)
        ingestor.index_documents(chunks)
        retriever = HybridRetriever(
            client=client,
            cfg=settings,
            dense_embedder=ingestor.dense_embedder,
            sparse_embedder=ingestor.sparse_embedder,
        )
    else:
        qdrant_mode = "docker_server"
        client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            grpc_port=settings.qdrant_grpc_port,
            prefer_grpc=settings.qdrant_prefer_grpc,
            check_compatibility=False,
        )
        retriever = HybridRetriever(client=client, cfg=settings)

    modes = [
        RetrievalMode.DENSE_ONLY,
        RetrievalMode.BM25_ONLY,
        RetrievalMode.HYBRID_RRF,
        RetrievalMode.HYBRID_DBSF,
    ]

    summaries: list[RetrievalMetricsSummary] = []
    for mode in modes:
        print(f"[BENCHMARK] Evaluating mode '{mode.value}' on {len(queries)} queries...")
        summary = evaluate_mode(retriever, queries, mode=mode, top_k=settings.default_top_k)
        summaries.append(summary)

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    json_path = settings.results_dir / "stage1_retrieval_metrics.json"
    md_path = settings.results_dir / "stage1_retrieval_report.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump([s.model_dump(mode="json") for s in summaries], f, indent=2)

    md_report = format_markdown_report(
        summaries, category_counts=dict(category_counts), qdrant_mode=qdrant_mode
    )
    md_path.write_text(md_report, encoding="utf-8")

    print("\n" + md_report)
    print(f"[OK] Rapport JSON sauvegarde : {json_path}")
    print(f"[OK] Rapport Markdown sauvegarde : {md_path}")


if __name__ == "__main__":
    main()
