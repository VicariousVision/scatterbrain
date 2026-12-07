"""Ask the running backend each dataset question and cache the answers."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import httpx

from evaluation.dataset import (
    AnsweredQuestion,
    Question,
    read_jsonl,
    write_jsonl,
)

DEFAULT_BACKEND_URL = "http://localhost:8000"
CHAT_TIMEOUT_SECONDS = 600.0


class MissingEvaluationData(RuntimeError):
    """The backend answered without per-chunk data (``INCLUDE_EVAL_DATA=false``)."""


def ask(client: httpx.Client, question: Question) -> AnsweredQuestion:
    """Send one question to ``POST /chat/query``."""
    reply = client.post("/chat/query", json={"query": question.user_input})
    reply.raise_for_status()
    data = reply.json()
    evaluation = data.get("evaluation")
    if not evaluation:
        raise MissingEvaluationData(
            "The backend returned no 'evaluation' field. Set INCLUDE_EVAL_DATA=true "
            "in .env and restart the backend."
        )
    return AnsweredQuestion(
        question=question,
        response=data["response"],
        retrieved_contexts=[item["chunk_text"] for item in evaluation["retrieved"]],
        evaluation=evaluation,
    )


def collect_answers(
    questions: Sequence[Question],
    cache_path: Path,
    backend_url: str = DEFAULT_BACKEND_URL,
    client: httpx.Client | None = None,
    on_answer: Callable[[AnsweredQuestion], None] | None = None,
) -> list[AnsweredQuestion]:
    """Return an answer for every question, asking the backend only for new ones.

    The cache is rewritten after each new answer, so an interrupted run keeps
    its progress. Delete the cache file to ask everything again.
    """
    cached = {
        row["id"]: AnsweredQuestion.from_json(row)
        for row in (read_jsonl(cache_path) if cache_path.exists() else [])
    }
    owns_client = client is None
    client = client or httpx.Client(base_url=backend_url, timeout=CHAT_TIMEOUT_SECONDS)
    try:
        for question in questions:
            if question.id in cached:
                continue
            cached[question.id] = ask(client, question)
            write_jsonl(cache_path, (a.to_json() for a in cached.values()))
            if on_answer:
                on_answer(cached[question.id])
    finally:
        if owns_client:
            client.close()
    return [cached[q.id] for q in questions]
