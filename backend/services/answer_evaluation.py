"""Per-chunk evaluation data attached to chat answers (``INCLUDE_EVAL_DATA``)."""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Protocol, Sequence

from models.content import RetrievedContext
from models.evaluation import EvaluationData, EvaluationItem
from services.citations import format_citation_label

logger = logging.getLogger(__name__)

_MARKER_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class DocumentEmbedder(Protocol):
    """What evaluation needs from the vector store."""

    @property
    def embedding_model_name(self) -> str: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


def cosine_similarity(a: Any, b: Any) -> float:
    """Cosine similarity of two vectors; 0.0 if either has zero norm."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def extract_cited_markers(answer: str, max_marker: int) -> set[int]:
    """Return ``[n]`` markers (1..max_marker) that appear in the answer."""
    found: set[int] = set()
    for match in _MARKER_RE.finditer(answer or ""):
        for number in match.group(1).split(","):
            value = int(number)
            if 1 <= value <= max_marker:
                found.add(value)
    return found


async def build_evaluation(
    answer: str,
    contexts: Sequence[RetrievedContext],
    embedder: DocumentEmbedder | None,
) -> EvaluationData | None:
    """Build per-chunk evaluation data; never raises.

    ``similarity`` reuses the cosine already computed by vector search.
    ``answer_similarity`` embeds the answer plus all chunk texts in one
    batch and compares them locally; it is ``None`` if embedding fails.
    """
    try:
        cited = extract_cited_markers(answer, len(contexts))
        answer_sims: list[float | None] = [None] * len(contexts)
        model_name = "unknown"
        if embedder is not None:
            model_name = embedder.embedding_model_name
            if contexts:
                try:
                    texts = [c.embedding_text or c.source_text for c in contexts]
                    vectors = await embedder.embed_documents([answer, *texts])
                    if len(vectors) == len(contexts) + 1:
                        answer_sims = [
                            cosine_similarity(vectors[0], vec) for vec in vectors[1:]
                        ]
                except Exception as exc:  # evaluation must never fail the chat
                    logger.warning("Answer similarity unavailable: %s", exc)
        items = []
        for ctx, answer_sim in zip(contexts, answer_sims):
            meta = ctx.metadata
            items.append(
                EvaluationItem(
                    marker=ctx.rank,
                    rank=ctx.rank,
                    child_id=ctx.child_id,
                    parent_id=meta.get("parent_id"),
                    relation=ctx.relation,
                    similarity=ctx.similarity,
                    cited=ctx.rank in cited,
                    filename=str(meta.get("filename") or "unknown"),
                    section_id=meta.get("section_id"),
                    clause_path=meta.get("clause_path"),
                    heading=meta.get("heading"),
                    label=format_citation_label(meta),
                    chunk_text=ctx.source_text,
                    answer_similarity=answer_sim,
                )
            )
        return EvaluationData(query_embedding_model=model_name, retrieved=items)
    except Exception as exc:
        logger.warning("Evaluation data unavailable: %s", exc)
        return None
