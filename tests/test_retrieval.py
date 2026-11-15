"""Unit and integration tests for hybrid dense and lexical retrieval."""

import pytest
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient

from tensor_rag.config import Settings
from tensor_rag.ingestion import HybridIngestor, deterministic_point_uuid
from tensor_rag.retrieval import HybridRetriever
from tensor_rag.schemas import DocumentChunk, RetrievalMode


@pytest.fixture(scope="module")
def shared_embedders(tmp_path_factory: pytest.TempPathFactory):
    """Instantiate FastEmbed Dense and BM25 models once per test module."""
    cache_dir = str(tmp_path_factory.mktemp("model_cache"))
    dense = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", cache_dir=cache_dir)
    sparse = SparseTextEmbedding(model_name="Qdrant/bm25", cache_dir=cache_dir)
    return dense, sparse


@pytest.fixture()
def ephemeral_retriever(shared_embedders) -> HybridRetriever:
    """Create an isolated in-memory Qdrant collection populated with test documents."""
    dense_emb, sparse_emb = shared_embedders
    client = QdrantClient(location=":memory:")
    cfg = Settings(collection_name="test_ephemeral_hybrid", default_top_k=5, prefetch_limit=10)

    ingestor = HybridIngestor(
        client=client,
        cfg=cfg,
        dense_embedder=dense_emb,
        sparse_embedder=sparse_emb,
    )
    ingestor.recreate_hybrid_collection()

    sample_docs = [
        DocumentChunk(
            doc_id="DOC-EXACT-ERR",
            title="ONNX Execution Provider Fault Code",
            text=(
                "Fatal exception ERR_ORT_EP_0x8004 occurs in QLinearMatMul when "
                "GraphOptimizationLevel::ORT_ENABLE_ALL is active on unaligned memory."
            ),
            domain="onnx_runtime",
        ),
        DocumentChunk(
            doc_id="DOC-SEMANTIC-CPU",
            title="Neural Network Processor Optimization",
            text=(
                "Speeding up deep learning inference on central processing units requires "
                "fusing adjacent operators and minimizing thread synchronization overhead."
            ),
            domain="onnx_runtime",
        ),
        DocumentChunk(
            doc_id="DOC-HPC-EIGEN",
            title="Sparse Matrix C++ Assembly",
            text=(
                "Using Eigen::SparseMatrix<double, Eigen::RowMajor> with direct valuePtr() "
                "injection accelerates finite element biomechanical simulations by 46x."
            ),
            domain="cpp_hpc",
        ),
        DocumentChunk(
            doc_id="DOC-NOISE-1",
            title="Cafeteria Weekly Menu",
            text="Monday lunch includes roasted vegetables, pasta salad, and fresh fruit.",
            domain="general",
        ),
    ]
    count = ingestor.index_documents(sample_docs)
    assert count == 4

    return HybridRetriever(
        client=client,
        cfg=cfg,
        dense_embedder=dense_emb,
        sparse_embedder=sparse_emb,
    )


def test_deterministic_uuid_idempotence() -> None:
    """Verify that deterministic_point_uuid returns identical UUIDv5 for identical doc_id."""
    u1 = deterministic_point_uuid("DOC-ORT-EXACT-V1")
    u2 = deterministic_point_uuid("DOC-ORT-EXACT-V1")
    u3 = deterministic_point_uuid("DOC-ORT-EXACT-V2")
    assert u1 == u2
    assert u1 != u3


def test_exact_identifier_retrieved_by_bm25_and_hybrid(
    ephemeral_retriever: HybridRetriever,
) -> None:
    """Verify that exact error code ERR_ORT_EP_0x8004 ranks #1 in BM25 and Hybrid RRF."""
    query = "ERR_ORT_EP_0x8004 QLinearMatMul"

    bm25_res = ephemeral_retriever.search(query, mode=RetrievalMode.BM25_ONLY, top_k=3)
    assert len(bm25_res) >= 1
    assert bm25_res[0].doc_id == "DOC-EXACT-ERR"

    rrf_res = ephemeral_retriever.search(query, mode=RetrievalMode.HYBRID_RRF, top_k=3)
    assert len(rrf_res) >= 1
    assert rrf_res[0].doc_id == "DOC-EXACT-ERR"


def test_semantic_paraphrase_retrieved_by_dense_and_hybrid(
    ephemeral_retriever: HybridRetriever,
) -> None:
    """Verify that a conceptual query without shared technical tokens retrieves DOC-SEMANTIC-CPU."""
    query = (
        "How to accelerate artificial intelligence models on standard processors by merging layers?"
    )

    dense_res = ephemeral_retriever.search(query, mode=RetrievalMode.DENSE_ONLY, top_k=3)
    assert any(r.doc_id == "DOC-SEMANTIC-CPU" for r in dense_res[:2])

    dbsf_res = ephemeral_retriever.search(query, mode=RetrievalMode.HYBRID_DBSF, top_k=3)
    assert any(r.doc_id == "DOC-SEMANTIC-CPU" for r in dbsf_res[:2])


def test_domain_metadata_filtering(ephemeral_retriever: HybridRetriever) -> None:
    """Verify that domain_filter restricts results strictly to the requested domain."""
    res = ephemeral_retriever.search(
        "matrix simulation or neural network",
        mode=RetrievalMode.HYBRID_RRF,
        top_k=4,
        domain_filter="cpp_hpc",
    )
    assert len(res) == 1
    assert res[0].doc_id == "DOC-HPC-EIGEN"
    assert res[0].domain == "cpp_hpc"


def test_empty_query_raises_value_error(ephemeral_retriever: HybridRetriever) -> None:
    """Verify that an empty or whitespace query raises a clean ValueError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        ephemeral_retriever.search("   ", mode=RetrievalMode.HYBRID_RRF)
