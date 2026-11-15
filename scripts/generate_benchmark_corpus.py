"""Deterministic generator for the TensorRAG-Engine technical benchmark corpus.

Produces:
- data/corpus.jsonl: 180 technical documents (60 core + 120 realistic distractors)
- data/queries.jsonl: 120 annotated queries across 3 categories:
  * 40 exact_lexical (error codes, C++/Python symbols, RFC/CLI flags)
  * 40 semantic_paraphrase (conceptual questions without keyword overlap)
  * 40 mixed_hybrid (combining domain concepts and specific parameters)
"""

import json
from pathlib import Path

from tensor_rag.config import settings
from tensor_rag.schemas import BenchmarkQuery, DocumentChunk, QueryCategory


def build_core_specs() -> list[dict[str, str]]:
    """Return 20 rich technical specifications with unique identifiers and concepts."""
    return [
        {
            "id_prefix": "DOC-ORT",
            "domain": "onnx_runtime",
            "code": "ERR_ORT_EP_0x8004",
            "symbol": "GraphOptimizationLevel::ORT_ENABLE_ALL",
            "title": "ONNX Runtime Execution Provider Initialization and Graph Fusion",
            "exact_fact": (
                "Diagnostic code ERR_ORT_EP_0x8004 triggers when the AVX512-VNNI INT8 execution "
                "provider fails to allocate aligned arena memory during GraphOptimizationLevel::"
                "ORT_ENABLE_ALL. Resolve this fault by setting intra_op_num_threads to physical "
                "core count and disabling arena extension strategy BFCArena."
            ),
            "semantic_concept": (
                "Accelerating transformer inference on central processors requires merging "
                "consecutive matrix operations and layer normalizations into single computational "
                "kernels while preventing thread contention across processor sockets."
            ),
            "lexical_q": (
                "How to fix error code ERR_ORT_EP_0x8004 with GraphOptimizationLevel::"
                "ORT_ENABLE_ALL?"
            ),
            "semantic_q": (
                "What is the best way to speed up neural network execution on CPU by merging "
                "layer layers and avoiding thread bottlenecks?"
            ),
            "hybrid_q": (
                "Preventing CPU thread contention during ONNX graph fusion when BFCArena fails"
            ),
        },
        {
            "id_prefix": "DOC-QDR",
            "domain": "qdrant_engine",
            "code": "QDRANT_HNSW_EF_7721",
            "symbol": "SparseVectorParams(modifier=Modifier.IDF)",
            "title": "Qdrant Hybrid Storage Engine HNSW and Inverted Index Architecture",
            "exact_fact": (
                "Warning QDRANT_HNSW_EF_7721 indicates that hnsw_ef parameter is set below the "
                "requested top_k prefetch limit. Meanwhile, lexical scoring requires configuring "
                "SparseVectorParams(modifier=Modifier.IDF) at collection creation to apply "
                "inverse document frequency."
            ),
            "semantic_concept": (
                "Combining approximate proximity graphs for continuous representations with "
                "inverted term lists inside a single storage engine eliminates network "
                "synchronization overhead between separate search databases."
            ),
            "lexical_q": (
                "What causes warning QDRANT_HNSW_EF_7721 and how to configure "
                "SparseVectorParams(modifier=Modifier.IDF)?"
            ),
            "semantic_q": (
                "Why is it advantageous to store both continuous vector graphs and inverted "
                "word lists inside a unified database?"
            ),
            "hybrid_q": (
                "Unified vector database configuration when hnsw_ef is lower than prefetch depth"
            ),
        },
        {
            "id_prefix": "DOC-HPC",
            "domain": "cpp_hpc",
            "code": "SIMD_ALIGN_FAULT_0x3F",
            "symbol": "Eigen::SparseMatrix<double, Eigen::RowMajor>",
            "title": "Sparse Matrix Assembly and OpenMP Thread-Local Injection in C++",
            "exact_fact": (
                "Memory exception SIMD_ALIGN_FAULT_0x3F occurs on unaligned 32-byte boundaries "
                "when iterating over Eigen::SparseMatrix<double, Eigen::RowMajor>. Utilizing "
                "direct O(1) valuePtr() et innerIndexPtr() buffers with OpenMP thread_local "
                "accumulators yields a 46x speedup."
            ),
            "semantic_concept": (
                "Replacing dynamic triplet insertion with pre-allocated compressed row pointers "
                "in biomechanical finite element simulations drastically reduces computation "
                "time from minutes to under two seconds."
            ),
            "lexical_q": (
                "Debugging SIMD_ALIGN_FAULT_0x3F on Eigen::SparseMatrix<double, "
                "Eigen::RowMajor> valuePtr()"
            ),
            "semantic_q": (
                "How can biomechanical simulations achieve massive acceleration by avoiding "
                "dynamic memory allocation during matrix assembly?"
            ),
            "hybrid_q": (
                "Achieving 46x speedup in finite element assembly with OpenMP thread_local and "
                "RowMajor buffers"
            ),
        },
        {
            "id_prefix": "DOC-FAPI",
            "domain": "async_fastapi",
            "code": "ASYNC_LOOP_BLOCK_902",
            "symbol": "loop.run_in_executor(cpu_thread_pool, session.run)",
            "title": "Non-Blocking AsyncIO Event Loop Offloading for CPU-Bound Inference",
            "exact_fact": (
                "Telemetry alert ASYNC_LOOP_BLOCK_902 fires when synchronous neural scoring "
                "stalls the uvloop reactor for more than 50 milliseconds. Always wrap blocking "
                "C++ inference inside loop.run_in_executor(cpu_thread_pool, session.run) to "
                "protect Server-Sent Events streaming."
            ),
            "semantic_concept": (
                "Running heavy mathematical computations directly inside an asynchronous web "
                "handler freezes concurrent client connections and causes severe tail latency "
                "spikes on real-time streams."
            ),
            "lexical_q": (
                "Why does alert ASYNC_LOOP_BLOCK_902 trigger and how to use loop."
                "run_in_executor(cpu_thread_pool, session.run)?"
            ),
            "semantic_q": (
                "How do you prevent heavy math calculations from freezing concurrent web "
                "connections and degrading tail response times?"
            ),
            "hybrid_q": (
                "Protecting Server-Sent Events tail latency from uvloop stalls using a dedicated "
                "thread pool"
            ),
        },
        {
            "id_prefix": "DOC-KV",
            "domain": "llm_systems",
            "code": "KV_CACHE_OOM_0x1B",
            "symbol": "torch.einsum('bhqd,bhkd->bhqk', q_step, k_cache)",
            "title": "Autoregressive Decoder KV-Cache Complexity and Memory Bandwidth",
            "exact_fact": (
                "Exception KV_CACHE_OOM_0x1B arises when past key-value tensors exceed "
                "contiguous VRAM pages during incremental decoding via "
                "torch.einsum('bhqd,bhkd->bhqk', q_step, k_cache). Caching keys and values "
                "reduces per-step complexity from quadratic O(T^2) to linear O(T)."
            ),
            "semantic_concept": (
                "Storing previously computed attention projections during text generation avoids "
                "redundant calculations of past tokens, shifting the hardware bottleneck from "
                "arithmetic throughput to memory transfer speed."
            ),
            "lexical_q": (
                "Resolving KV_CACHE_OOM_0x1B during "
                "torch.einsum('bhqd,bhkd->bhqk', q_step, k_cache)"
            ),
            "semantic_q": (
                "Why does saving intermediate attention states during text generation change the "
                "bottleneck from compute to memory bandwidth?"
            ),
            "hybrid_q": (
                "Reducing autoregressive decoding step complexity from O(T^2) to O(T) without "
                "triggering VRAM OOM"
            ),
        },
        {
            "id_prefix": "DOC-QLO",
            "domain": "peft_qlora",
            "code": "BNB_NF4_DEQUANT_404",
            "symbol": "BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4')",
            "title": "4-Bit NormalFloat Quantization and Double Quantization in QLoRA",
            "exact_fact": (
                "Kernel error BNB_NF4_DEQUANT_404 happens if compute dtype is not set to bfloat16 "
                "or float16 inside BitsAndBytesConfig(load_in_4bit=True, "
                "bnb_4bit_quant_type='nf4') with rank r=16 and alpha=32."
            ),
            "semantic_concept": (
                "Adapting billion-parameter language models on consumer graphics cards is made "
                "possible by freezing compressed base weights in information-theoretically optimal "
                "cuatrobit buckets while training small low-rank matrices."
            ),
            "lexical_q": (
                "Fix BNB_NF4_DEQUANT_404 in BitsAndBytesConfig(load_in_4bit=True, "
                "bnb_4bit_quant_type='nf4')"
            ),
            "semantic_q": (
                "How can large language models be fine-tuned on small GPUs by freezing compressed "
                "weights and training tiny adapter layers?"
            ),
            "hybrid_q": (
                "Fine-tuning frozen 4-bit NormalFloat models with low-rank adapters r=16 "
                "and double quantization"
            ),
        },
        {
            "id_prefix": "DOC-CAT",
            "domain": "mlops_supply",
            "code": "CAT_QUANTILE_CROSS_88",
            "symbol": "loss_function='MultiQuantile:alpha=0.1,0.5,0.9'",
            "title": "Multi-Horizon Probabilistic Demand Forecasting with CatBoost",
            "exact_fact": (
                "Validation failure CAT_QUANTILE_CROSS_88 is raised when predicted p10 exceeds p50 "
                "under loss_function='MultiQuantile:alpha=0.1,0.5,0.9'. Enforce isotonic "
                "postsorting and evaluate accuracy via Pinball Loss and Mean Absolute Scaled "
                "Error (MASE)."
            ),
            "semantic_concept": (
                "Estimating future product demand across multiple time horizons requires "
                "predicting confidence intervals rather than single point averages so inventory "
                "planners can hedge against stockout risks."
            ),
            "lexical_q": (
                "How to handle CAT_QUANTILE_CROSS_88 when training with "
                "loss_function='MultiQuantile:alpha=0.1,0.5,0.9'?"
            ),
            "semantic_q": (
                "Why should supply chain forecasting models output confidence intervals instead "
                "of single average predictions?"
            ),
            "hybrid_q": (
                "Preventing quantile crossing in multi-horizon demand forecasting evaluated with "
                "Pinball Loss and MASE"
            ),
        },
        {
            "id_prefix": "DOC-CAL",
            "domain": "prob_calibration",
            "code": "CALIB_ECE_DRIFT_301",
            "symbol": "CalibratedClassifierCV(method='isotonic', cv='prefit')",
            "title": "Post-Hoc Probability Calibration for Decision-Making Under Uncertainty",
            "exact_fact": (
                "Monitor alarm CALIB_ECE_DRIFT_301 triggers when Expected Calibration Error "
                "exceeds 0.08. Applying CalibratedClassifierCV(method='isotonic', cv='prefit') "
                "on a held-out temporal fold aligns predicted probabilities with empirical "
                "stockout frequencies."
            ),
            "semantic_concept": (
                "Gradient boosted decision trees excel at ranking risky items but distort raw "
                "probability estimates, which biases downstream economic optimization unless a "
                "calibration mapping is applied."
            ),
            "lexical_q": (
                "When does CALIB_ECE_DRIFT_301 trigger and how to apply "
                "CalibratedClassifierCV(method='isotonic', cv='prefit')?"
            ),
            "semantic_q": (
                "Why do tree-based classifiers produce distorted probability scores that bias "
                "expected cost calculations?"
            ),
            "hybrid_q": (
                "Reducing Expected Calibration Error and Brier score on temporal folds for boosted "
                "tree classifiers"
            ),
        },
        {
            "id_prefix": "DOC-AG",
            "domain": "agent_guardrails",
            "code": "GUARD_HITL_BLOCK_5000",
            "symbol": "ExecutionStatus.PENDING_HUMAN_APPROVAL",
            "title": "Deterministic Financial Guardrails and Human-in-the-Loop Escalation",
            "exact_fact": (
                "Policy rule GUARD_HITL_BLOCK_5000 intercepts any autonomous reorder proposal "
                "exceeding 5000 EUR or requesting expedited air freight, forcing transition to "
                "ExecutionStatus.PENDING_HUMAN_APPROVAL and logging a signed audit entry in "
                "agent_traces.jsonl."
            ),
            "semantic_concept": (
                "Deploying automated decision systems in industrial operations requires strict "
                "financial ceilings and mandatory operator sign-off for high-stakes commitments."
            ),
            "lexical_q": (
                "What triggers policy rule GUARD_HITL_BLOCK_5000 and sets ExecutionStatus."
                "PENDING_HUMAN_APPROVAL?"
            ),
            "semantic_q": (
                "How do you safely restrict autonomous software agents from making expensive "
                "financial commitments without human review?"
            ),
            "hybrid_q": (
                "Enforcing a 5000 EUR financial ceiling and JSONL audit logging for autonomous "
                "reorder proposals"
            ),
        },
        {
            "id_prefix": "DOC-EPI",
            "domain": "highdim_stats",
            "code": "LEAK_P_GG_N_0x99",
            "symbol": (
                "Pipeline([('selector', SelectKBest()), ('pca', PCA()), ('reg', ElasticNetCV())])"
            ),
            "title": "Preventing Selection Bias in High-Dimensional Statistical Learning (p >> n)",
            "exact_fact": (
                "Audit violation LEAK_P_GG_N_0x99 flags feature filtering performed outside "
                "cross-validation folds. Encapsulating preprocessing inside "
                "Pipeline([('selector', SelectKBest()), ('pca', PCA()), ('reg', ElasticNetCV())]) "
                "guarantees unbiased Nested CV R2 estimates on CpG methylation matrices."
            ),
            "semantic_concept": (
                "When the number of measured biological variables vastly exceeds the patient "
                "sample size, screening features across the whole dataset before splitting creates "
                "severe optimistic bias."
            ),
            "lexical_q": (
                "Why does audit violation LEAK_P_GG_N_0x99 require Pipeline([('selector', "
                "SelectKBest()), ('pca', PCA()), ('reg', ElasticNetCV())])?"
            ),
            "semantic_q": (
                "What statistical mistake causes falsely high accuracy when analyzing datasets "
                "with thousands of variables and very few samples?"
            ),
            "hybrid_q": (
                "Avoiding feature selection leakage in Nested CV when p >> n on CpG methylation "
                "arrays"
            ),
        },
    ]


def generate_corpus_and_queries() -> tuple[list[DocumentChunk], list[BenchmarkQuery]]:
    """Generate 180 deterministic documents and 120 stratified benchmark queries."""
    specs = build_core_specs()
    documents: list[DocumentChunk] = []
    queries: list[BenchmarkQuery] = []

    q_counter = 1

    # Pour chacune des 10 specifications de base, on genere 4 variantes techniques (40 groupes)
    # Chaque groupe produit 3 documents distincts (exact, semantique, mixte) = 120 documents cibles
    # + 60 documents distracteurs = 180 documents au total.
    for variant_idx in range(1, 5):
        for spec in specs:
            suffix = f"V{variant_idx}"
            code_var = f"{spec['code']}_{suffix}"
            sym_var = f"{spec['symbol']} [rev={variant_idx}]"

            doc_exact_id = f"{spec['id_prefix']}-EXACT-{suffix}"
            doc_sem_id = f"{spec['id_prefix']}-SEM-{suffix}"
            doc_mix_id = f"{spec['id_prefix']}-MIX-{suffix}"

            # 1. Document oriente faits exacts et symboles techniques
            documents.append(
                DocumentChunk(
                    doc_id=doc_exact_id,
                    title=f"{spec['title']} - Reference Code {code_var}",
                    text=(
                        f"Technical Specification {code_var}. Symbol reference: {sym_var}. "
                        f"{spec['exact_fact']} Verification revision {variant_idx}."
                    ),
                    domain=spec["domain"],
                    metadata={"variant": variant_idx, "type": "exact"},
                )
            )

            # 2. Document oriente explication conceptuelle et semantique (sans le code d'erreur)
            documents.append(
                DocumentChunk(
                    doc_id=doc_sem_id,
                    title=f"Architectural Concepts: {spec['title']} (Part {variant_idx})",
                    text=(
                        f"{spec['semantic_concept']} In production environment tier {variant_idx}, "
                        f"architects prioritize deterministic latency, statistical rigor, and "
                        f"decoupled system boundaries to ensure operational resilience."
                    ),
                    domain=spec["domain"],
                    metadata={"variant": variant_idx, "type": "semantic"},
                )
            )

            # 3. Document hybride combinant concept et parametres
            documents.append(
                DocumentChunk(
                    doc_id=doc_mix_id,
                    title=f"Production Guide {suffix}: {spec['title']}",
                    text=(
                        f"Operational guide for tier {variant_idx} ({code_var}): "
                        f"{spec['semantic_concept']} Concrete implementation relies on "
                        f"{spec['exact_fact']}"
                    ),
                    domain=spec["domain"],
                    metadata={"variant": variant_idx, "type": "hybrid"},
                )
            )

            # Requete 1 : Exact Lexical (40 requetes au total)
            queries.append(
                BenchmarkQuery(
                    query_id=f"Q{q_counter:03d}",
                    query_text=f"{spec['lexical_q']} (code {code_var}, {sym_var})",
                    category=QueryCategory.EXACT_LEXICAL,
                    relevant_doc_ids=[doc_exact_id, doc_mix_id],
                )
            )
            q_counter += 1

            # Requete 2 : Semantic Paraphrase (40 requetes au total)
            queries.append(
                BenchmarkQuery(
                    query_id=f"Q{q_counter:03d}",
                    query_text=f"{spec['semantic_q']} in tier {variant_idx} architecture",
                    category=QueryCategory.SEMANTIC_PARAPHRASE,
                    relevant_doc_ids=[doc_sem_id, doc_mix_id],
                )
            )
            q_counter += 1

            # Requete 3 : Mixed Hybrid (40 requetes au total)
            queries.append(
                BenchmarkQuery(
                    query_id=f"Q{q_counter:03d}",
                    query_text=f"{spec['hybrid_q']} for {code_var} in tier {variant_idx}",
                    category=QueryCategory.MIXED_HYBRID,
                    relevant_doc_ids=[doc_mix_id, doc_exact_id],
                )
            )
            q_counter += 1

    # Ajout de 60 documents distracteurs plausibles pour tester la selectivite du moteur
    for d_idx in range(1, 61):
        documents.append(
            DocumentChunk(
                doc_id=f"DOC-DISTRACTOR-{d_idx:03d}",
                title=f"General Infrastructure Maintenance Bulletin #{d_idx:03d}",
                text=(
                    f"Routine cluster maintenance bulletin {d_idx:03d}. Standard network switch "
                    f"firmware update, POSIX filesystem inode check, NTP clock synchronization, "
                    f"and TLS certificate rotation for internal staging nodes."
                ),
                domain="infrastructure_ops",
                metadata={"type": "distractor", "index": d_idx},
            )
        )

    return documents, queries


def save_jsonl(items: list, path: Path) -> None:
    """Serialize a list of Pydantic models to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=False) + "\n")


def main() -> None:
    """Generate and persist the benchmark corpus and annotated queries."""
    documents, queries = generate_corpus_and_queries()
    save_jsonl(documents, settings.corpus_path)
    save_jsonl(queries, settings.queries_path)
    print(f"[OK] Corpus genere : {len(documents)} documents -> {settings.corpus_path}")
    print(f"[OK] Requetes generees : {len(queries)} requetes -> {settings.queries_path}")


if __name__ == "__main__":
    main()
