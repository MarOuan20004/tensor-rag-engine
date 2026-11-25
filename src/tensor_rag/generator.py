"""Streaming LLM generator with strict context grounding and citation verification."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Sequence

import httpx

from tensor_rag.config import TensorRAGSettings, settings
from tensor_rag.schemas import CitationItem, RerankedDocument

logger = logging.getLogger(__name__)

CITATION_PATTERN = re.compile(r"\[Doc\s+(\d+)\]")
ABSTAIN_MARKER = "ABSTAIN_INSUFFICIENT_CONTEXT"
DEFAULT_RELEVANCE_THRESHOLD = -7.5


def build_citations_from_reranked(
    docs: Sequence[RerankedDocument],
) -> list[CitationItem]:
    """Convert cross-encoder reranked documents into CitationItem instances."""
    citations: list[CitationItem] = []
    for idx, doc in enumerate(docs, start=1):
        citations.append(
            CitationItem(
                citation_id=f"[Doc {idx}]",
                doc_id=doc.doc_id,
                title=doc.title,
                excerpt=doc.text,
                initial_rank=doc.initial_rank,
                final_rank=doc.final_rank,
                rank_delta=doc.rank_delta,
                rerank_score=round(float(doc.rerank_score), 4),
            )
        )
    return citations


def build_grounded_prompt(
    query: str, citations: Sequence[CitationItem]
) -> tuple[str, str]:
    """Construct grounded system and user prompts with citation enforcement."""
    system_prompt = (
        "You are a helpful, direct, and accurate AI assistant. Answer the user query smoothly, "
        "concisely, and conversationally in 1 to 3 natural sentences, strictly based on the "
        "provided context passages. Every factual statement MUST cite its source like "
        "[Doc 1] or [Doc 2]. Never invent document numbers. Avoid repeating administrative "
        "prefixes like 'Regulatory Code:' or 'Policy Code:'. If the context does not contain "
        f"the answer, reply with {ABSTAIN_MARKER}."
    )
    context_blocks = [
        f"{c.citation_id} (id={c.doc_id}, score={c.rerank_score:.3f}) {c.title}: {c.excerpt}"
        for c in citations
    ]
    context_str = "\n\n".join(context_blocks)
    user_prompt = (
        f"Context Passages:\n{context_str}\n\n"
        f"Question: {query}\n\n"
        "Grounded Answer:"
    )
    return system_prompt, user_prompt


def verify_citations(
    answer_text: str, citations: Sequence[CitationItem]
) -> tuple[list[str], bool, bool]:
    """Deterministically verify all [Doc i] citations in the generated response.

    Returns:
        Tuple (cited_doc_ids, all_citations_valid, abstained).
    """
    abstained = ABSTAIN_MARKER in answer_text or not citations
    if abstained:
        return [], True, True

    # Extract citation numbers from [Doc 1] or multi-citations like [Doc 1, Doc 2]
    raw_indices: list[int] = []
    for block in re.findall(r"\[Doc\s*([^\]]+)\]", answer_text, re.IGNORECASE):
        for num in re.findall(r"\d+", block):
            raw_indices.append(int(num))

    if not raw_indices:
        return [], False, False

    cited_doc_ids: list[str] = []
    all_valid = True
    max_idx = len(citations)

    for idx in raw_indices:
        if 1 <= idx <= max_idx:
            doc_id = citations[idx - 1].doc_id
            if doc_id not in cited_doc_ids:
                cited_doc_ids.append(doc_id)
        else:
            all_valid = False

    return cited_doc_ids, (all_valid and len(cited_doc_ids) > 0), False


class GroundedLLMGenerator:
    """Asynchronous generation client supporting SSE streaming and citation validation."""

    def __init__(self, cfg: TensorRAGSettings = settings) -> None:
        self.cfg = cfg

    async def stream_tokens(
        self, query: str, citations: Sequence[CitationItem]
    ) -> AsyncIterator[str]:
        """Yield generated tokens as an asynchronous stream."""
        if not citations:
            yield f"{ABSTAIN_MARKER}: No relevant technical passages found in corpus."
            return

        if self.cfg.llm_provider == "openai_compatible":
            try:
                async for token in self._stream_openai_compatible(query, citations):
                    yield token
                return
            except Exception as exc:
                logger.warning(
                    "External LLM call failed (%s). Falling back to extractive generator.",
                    exc,
                )

        async for token in self._stream_deterministic_extractive(query, citations):
            yield token

    async def _stream_deterministic_extractive(
        self, query: str, citations: Sequence[CitationItem]
    ) -> AsyncIterator[str]:
        """Deterministic extractive generator for local execution without external API keys."""
        top1 = citations[0]

        # Confidence abstention on out-of-domain queries
        if top1.rerank_score < DEFAULT_RELEVANCE_THRESHOLD:
            abstain_msg = (
                f"{ABSTAIN_MARKER}: The knowledge base does not contain relevant "
                f"documentation to answer this question (confidence score: "
                f"{top1.rerank_score:.2f} < threshold {DEFAULT_RELEVANCE_THRESHOLD:.1f})."
            )
            for word in abstain_msg.split(" "):
                await asyncio.sleep(0)
                yield f" {word}"
            return

        synthesized = f"Based on the highest-ranked technical evidence, {top1.excerpt} [Doc 1]"
        if len(citations) > 1:
            top2 = citations[1]
            first_sentence = top2.excerpt.split(".")[0].strip()
            synthesized += f" Additionally, {first_sentence}. [Doc 2]"

        words = synthesized.split(" ")
        for idx, word in enumerate(words):
            chunk = word if idx == 0 else f" {word}"
            await asyncio.sleep(0)
            yield chunk

    async def _stream_openai_compatible(
        self, query: str, citations: Sequence[CitationItem]
    ) -> AsyncIterator[str]:
        """Stream tokens from an OpenAI-compatible API endpoint (Ollama, vLLM, llama.cpp)."""
        system_prompt, user_prompt = build_grounded_prompt(query, citations)
        url = f"{self.cfg.llm_api_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.cfg.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.cfg.llm_model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.llm_temperature,
            "max_tokens": self.cfg.llm_max_tokens,
            "stream": True,
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    chunk_json = json.loads(data_str)
                    choices = chunk_json.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content")
                        if content:
                            yield str(content)

    async def generate_full(
        self, query: str, citations: Sequence[CitationItem]
    ) -> str:
        """Consume the token stream and return the full generated text."""
        parts: list[str] = []
        async for token in self.stream_tokens(query, citations):
            parts.append(token)
        return "".join(parts)
