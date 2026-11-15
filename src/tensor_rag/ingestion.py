"""Deterministic dual-vector ingestion pipeline (Dense BGE + Sparse BM25 IDF) for Qdrant."""

import uuid
from collections.abc import Iterable
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from tensor_rag.config import Settings, settings
from tensor_rag.schemas import DocumentChunk


def deterministic_point_uuid(doc_id: str) -> str:
    """Generate a reproducible UUIDv5 from a string document identifier."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tensor_rag.{doc_id}"))


def load_corpus_jsonl(corpus_path: Path) -> list[DocumentChunk]:
    """Load and validate DocumentChunk records from a JSONL file."""
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus file not found: {corpus_path}. "
            "Generate corpus first via `python scripts/generate_benchmark_corpus.py`."
        )
    chunks: list[DocumentChunk] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(DocumentChunk.model_validate_json(line))
    return chunks


class HybridIngestor:
    """Manages Qdrant hybrid collection creation and dual Dense/BM25 indexing."""

    def __init__(
        self,
        client: QdrantClient,
        cfg: Settings = settings,
        dense_embedder: TextEmbedding | None = None,
        sparse_embedder: SparseTextEmbedding | None = None,
    ) -> None:
        self.client = client
        self.cfg = cfg
        self.cfg.cache_dir.mkdir(parents=True, exist_ok=True)

        self.dense_embedder = dense_embedder or TextEmbedding(
            model_name=self.cfg.dense_model_name,
            cache_dir=str(self.cfg.cache_dir),
        )
        self.sparse_embedder = sparse_embedder or SparseTextEmbedding(
            model_name=self.cfg.sparse_model_name,
            cache_dir=str(self.cfg.cache_dir),
        )

    def recreate_hybrid_collection(self) -> None:
        """Create or reset the Qdrant collection with named Dense and BM25 IDF vectors."""
        if self.client.collection_exists(collection_name=self.cfg.collection_name):
            self.client.delete_collection(collection_name=self.cfg.collection_name)

        self.client.create_collection(
            collection_name=self.cfg.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self.cfg.dense_dim,
                    distance=models.Distance.COSINE,
                    on_disk=False,
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

    def index_documents(self, chunks: Iterable[DocumentChunk], batch_size: int = 64) -> int:
        """Compute Dense + BM25 embeddings in batches and upsert points into Qdrant."""
        chunk_list = list(chunks)
        if not chunk_list:
            return 0

        texts = [f"{c.title}\n{c.text}" for c in chunk_list]
        dense_vectors = list(self.dense_embedder.embed(texts, batch_size=batch_size))
        sparse_vectors = list(self.sparse_embedder.embed(texts, batch_size=batch_size))

        points: list[models.PointStruct] = []
        for chunk, dense_vec, sparse_vec in zip(
            chunk_list, dense_vectors, sparse_vectors, strict=True
        ):
            points.append(
                models.PointStruct(
                    id=deterministic_point_uuid(chunk.doc_id),
                    vector={
                        "dense": dense_vec.tolist(),
                        "bm25": models.SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },
                    payload={
                        "doc_id": chunk.doc_id,
                        "title": chunk.title,
                        "text": chunk.text,
                        "domain": chunk.domain,
                        "metadata": chunk.metadata,
                    },
                )
            )

        for start_idx in range(0, len(points), batch_size):
            batch = points[start_idx : start_idx + batch_size]
            self.client.upsert(
                collection_name=self.cfg.collection_name,
                points=batch,
                wait=True,
            )

        return len(points)


def main() -> None:
    """CLI entrypoint to ingest the benchmark corpus into the local Qdrant server."""
    chunks = load_corpus_jsonl(settings.corpus_path)
    client = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        grpc_port=settings.qdrant_grpc_port,
        prefer_grpc=settings.qdrant_prefer_grpc,
        check_compatibility=False,
    )
    ingestor = HybridIngestor(client=client, cfg=settings)
    print(f"[1/2] Creating hybrid collection '{settings.collection_name}'...")
    ingestor.recreate_hybrid_collection()
    print(f"[2/2] Generating Dense + BM25 embeddings and indexing {len(chunks)} documents...")
    total = ingestor.index_documents(chunks)
    print(f"[OK] {total} documents successfully indexed into Qdrant.")


if __name__ == "__main__":
    main()
