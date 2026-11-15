"""Fast unit tests for Cross-Encoder re-ranking and dynamic batching."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from tensor_rag.reranker_onnx import (
    BaseCrossEncoderBackend,
    CrossEncoderReranker,
    ModelArtifactNotFoundError,
    ONNXRuntimeBackend,
    RerankerInferenceError,
    adapt_retrieval_candidates,
)
from tensor_rag.schemas import RerankCandidate, SearchResult


class DeterministicLexicalBackend(BaseCrossEncoderBackend):
    """Backend de test deterministe attribuant un score base sur le recouvrement lexical exact."""

    def __init__(self, fixed_scores: list[float] | None = None) -> None:
        self.backend_name = "mock_deterministic"
        self.model_name_or_path = "mock/cross-encoder-v1"
        self.max_length = 256
        self.fixed_scores = fixed_scores
        self.call_batches: list[int] = []

    def score_pairs(self, pairs: Sequence[tuple[str, str]], batch_size: int) -> np.ndarray:
        if not pairs:
            return np.empty(0, dtype=np.float32)

        scores: list[float] = []
        for idx, (query, doc) in enumerate(pairs):
            if idx % batch_size == 0:
                self.call_batches.append(min(batch_size, len(pairs) - idx))
            if self.fixed_scores is not None:
                scores.append(float(self.fixed_scores[idx]))
            else:
                q_tokens = set(query.lower().split())
                d_tokens = set(doc.lower().split())
                overlap = len(q_tokens.intersection(d_tokens))
                # Penalise legerement la longueur pour obtenir des scores distincts
                score = float(overlap) * 2.5 - 0.001 * len(doc)
                scores.append(score)
        return np.asarray(scores, dtype=np.float32)


def test_rerank_reorders_candidates_and_computes_rank_deltas() -> None:
    """Verifie que le re-ranker reclasse correctement les candidats et calcule rank_delta."""
    candidates = [
        SearchResult(
            doc_id="doc_irrelevant",
            text="recette de cuisine aux pommes",
            score=0.90,
            rank=1,
        ),
        SearchResult(
            doc_id="doc_partial",
            text="configuration de serveur qdrant en production",
            score=0.75,
            rank=2,
        ),
        SearchResult(
            doc_id="doc_exact",
            text="erreur ERR_504_TIMEOUT dans qdrant hybrid prefetch rrf",
            score=0.50,
            rank=3,
        ),
    ]

    backend = DeterministicLexicalBackend()
    reranker = CrossEncoderReranker(
        backend=backend, batch_size=2, top_k=3, length_sort=False
    )

    response = reranker.rerank(
        query="erreur ERR_504_TIMEOUT qdrant hybrid prefetch rrf",
        candidates=candidates,
    )

    assert response.num_candidates_input == 3
    assert response.top_k_returned == 3
    assert response.rerank_latency_ms >= 0.0

    # doc_exact (initialement rang 3) doit passer au rang 1 (rank_delta = 3 - 1 = +2)
    top1 = response.results[0]
    assert top1.doc_id == "doc_exact"
    assert top1.initial_rank == 3
    assert top1.final_rank == 1
    assert top1.rank_delta == 2
    assert top1.initial_score == pytest.approx(0.50)

    # Verification de la decroissance stricte des scores de re-ranking
    scores = [r.rerank_score for r in response.results]
    assert scores == sorted(scores, reverse=True)


def test_length_sort_preserves_exact_document_alignment() -> None:
    """Verifie que length_sort=True produit les memes scores et rangs que length_sort=False."""
    candidates = [
        RerankCandidate(
            doc_id=f"doc_{i}",
            text=("mot " * ((i * 7) % 23 + 1)) + (f"cible_{i}" if i % 2 == 0 else "autre"),
            initial_rank=i,
            initial_score=1.0 / i,
        )
        for i in range(1, 25)
    ]
    query = "mot cible_4 cible_12 cible_20"

    reranker_no_sort = CrossEncoderReranker(
        backend=DeterministicLexicalBackend(),
        batch_size=5,
        top_k=24,
        length_sort=False,
    )
    reranker_with_sort = CrossEncoderReranker(
        backend=DeterministicLexicalBackend(),
        batch_size=5,
        top_k=24,
        length_sort=True,
    )

    res_no_sort = reranker_no_sort.rerank(query=query, candidates=candidates)
    res_with_sort = reranker_with_sort.rerank(query=query, candidates=candidates)

    assert [r.doc_id for r in res_no_sort.results] == [
        r.doc_id for r in res_with_sort.results
    ]
    for r1, r2 in zip(res_no_sort.results, res_with_sort.results, strict=True):
        assert r1.rerank_score == pytest.approx(r2.rerank_score, abs=1e-6)
        assert r1.initial_rank == r2.initial_rank
        assert r1.final_rank == r2.final_rank


def test_tie_breaking_preserves_initial_rank_order() -> None:
    """En cas d'egalite parfaite des scores du Cross-Encoder, l'ordre initial doit etre conserve."""
    candidates = [
        RerankCandidate(doc_id="d1", text="texte a", initial_rank=1, initial_score=0.9),
        RerankCandidate(doc_id="d2", text="texte b", initial_rank=2, initial_score=0.8),
        RerankCandidate(doc_id="d3", text="texte c", initial_rank=3, initial_score=0.7),
    ]
    backend = DeterministicLexicalBackend(fixed_scores=[1.5, 1.5, 1.5])
    reranker = CrossEncoderReranker(
        backend=backend, batch_size=4, top_k=3, length_sort=False
    )

    resp = reranker.rerank(query="requete test", candidates=candidates)
    assert [r.doc_id for r in resp.results] == ["d1", "d2", "d3"]


def test_empty_candidates_and_invalid_inputs() -> None:
    """Verifie la gestion d'une liste vide de candidats et le rejet des requetes vides."""
    reranker = CrossEncoderReranker(
        backend=DeterministicLexicalBackend(), batch_size=4, top_k=5
    )

    empty_resp = reranker.rerank(query="requete valide", candidates=[])
    assert empty_resp.num_candidates_input == 0
    assert empty_resp.top_k_returned == 0
    assert empty_resp.results == []

    with pytest.raises(ValueError, match="cannot be empty"):
        reranker.rerank(query="   ", candidates=[])

    with pytest.raises(ValueError, match="top_k must be >= 1"):
        reranker.rerank(query="requete", candidates=[], top_k=0)


def test_nan_score_raises_reranker_inference_error() -> None:
    """Verifie qu'un score NaN produit par un backend defectueux leve RerankerInferenceError."""
    candidates = [RerankCandidate(doc_id="d1", text="passage", initial_rank=1)]
    bad_backend = DeterministicLexicalBackend(fixed_scores=[float("nan")])
    reranker = CrossEncoderReranker(backend=bad_backend, batch_size=4, top_k=1)

    with pytest.raises(RerankerInferenceError, match="NaN or Inf"):
        reranker.rerank(query="test", candidates=candidates)


def test_missing_onnx_file_raises_explicit_error(tmp_path: pytest.TempPathFactory) -> None:
    """Verifie que ONNXRuntimeBackend leve ModelArtifactNotFoundError si le fichier ONNX manque."""
    with pytest.raises(ModelArtifactNotFoundError, match="not found"):
        ONNXRuntimeBackend(model_dir=str(tmp_path), onnx_filename="inexistant.onnx")


def test_adapt_retrieval_candidates_supports_dicts_and_scored_points() -> None:
    """Verifie la conversion polymorphe des dictionnaires et des objets de type ScoredPoint."""

    class FakeScoredPoint:
        def __init__(self) -> None:
            self.id = "uuid-123"
            self.score = 0.42
            self.payload = {
                "doc_id": "custom_id_1",
                "text": "Contenu du point Qdrant",
                "source": "api",
            }

    raw = [
        {"id": "dict_doc", "content": "Texte depuis un dictionnaire", "score": 0.88},
        FakeScoredPoint(),
    ]
    adapted = adapt_retrieval_candidates(raw)
    assert len(adapted) == 2
    assert adapted[0].doc_id == "dict_doc"
    assert adapted[0].initial_rank == 1
    assert adapted[1].doc_id == "custom_id_1"
    assert adapted[1].initial_rank == 2
    assert adapted[1].metadata == {"source": "api"}
