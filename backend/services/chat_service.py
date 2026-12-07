"""Grounded RAG chat: retrieve, fit the context budget, generate, cite."""

from __future__ import annotations

import logging
from types import ModuleType
from typing import Any, List, Tuple

from config import settings
from models.content import ChatResult, RetrievedContext
from services import ollama_prompt
from services.answer_evaluation import DocumentEmbedder, build_evaluation
from services.citations import build_citations
from services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

_CHARS_PER_TOKEN = 3
_ANSWER_RESERVE_TOKENS = 1024


class ChatService:
    """Retrieve source children and generate a citation-aware answer.

    Parameters
    ----------
    retrieval_service:
        Hybrid retrieval orchestrator.
    llm_client:
        Async chat client (Ollama or Gemini) exposing ``chat(messages, think=)``.
    embedder:
        Used only to compute evaluation data (answer-vs-chunk similarity);
        ``None`` skips the embedding step.
    prompt:
        Prompt module (``ollama_prompt`` or ``gemini_prompt``).
    think:
        Ollama thinking option.
    num_ctx:
        Context window used for a conservative character budget.
    """

    def __init__(
        self,
        retrieval_service: RetrievalService,
        llm_client: Any,
        embedder: DocumentEmbedder | None = None,
        prompt: ModuleType = ollama_prompt,
        think: bool | None = None,
        num_ctx: int = 8192,
    ) -> None:
        self._retrieval_service = retrieval_service
        self._llm_client = llm_client
        self._embedder = embedder
        self._prompt = prompt
        self._think = think
        self._num_ctx = num_ctx

    def _select_within_budget(
        self, contexts: List[RetrievedContext], user_query: str
    ) -> Tuple[List[RetrievedContext], List[str]]:
        """Keep the ranked prefix whose complete labeled blocks fit."""
        total_chars = self._num_ctx * _CHARS_PER_TOKEN
        answer_chars = _ANSWER_RESERVE_TOKENS * _CHARS_PER_TOKEN
        budget = max(0, total_chars - self._prompt.fixed_chars(user_query) - answer_chars)
        kept: list[RetrievedContext] = []
        blocks: list[str] = []
        used = 0
        for context in contexts:
            rank = len(kept) + 1
            block = self._prompt.format_document(rank, context)
            cost = len(block) + (2 if blocks else 0)
            if used + cost > budget:
                break
            kept.append(context.model_copy(update={"rank": rank}))
            blocks.append(block)
            used += cost
        if len(kept) < len(contexts):
            logger.warning(
                "Context budget exceeded: kept %d of %d chunks (budget %d chars, "
                "num_ctx %d); dropped lowest-ranked chunks",
                len(kept),
                len(contexts),
                budget,
                self._num_ctx,
            )
        return kept, blocks

    async def query(self, user_query: str, top_k: int | None = None) -> ChatResult:
        """Retrieve, budget, generate, and return exactly-used citations."""
        retrieved = await self._retrieval_service.retrieve(
            user_query, top_k=top_k or settings.retrieval_top_k
        )
        kept, blocks = self._select_within_budget(retrieved, user_query)
        messages = self._prompt.build_messages(blocks, user_query)
        answer = await self._llm_client.chat(messages, think=self._think)
        evaluation = (
            await build_evaluation(answer, kept, self._embedder)
            if settings.include_eval_data
            else None
        )
        return ChatResult(
            answer=answer,
            contexts=kept,
            citations=build_citations(kept),
            evaluation=evaluation,
        )
