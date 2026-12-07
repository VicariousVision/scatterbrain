"""Score answered questions with RAGAS.

The judge is a separate LLM that grades each answer. Two judges are supported:

- ``ollama`` (default): local, nothing leaves the machine. Needs the judge
  model pulled (``ollama pull qwen2.5:7b``) and ``nomic-embed-text``.
- ``gemini``: cloud. Needs ``GEMINI_API_KEY`` in ``.env``; questions, answers
  and chunk text are sent to Google.

This uses ``ragas.evaluate`` with the classic metric objects. In ragas 0.4 they
are deprecated in favour of ``ragas.metrics.collections``, but those do not
work with ``evaluate`` yet, so the classic ones are the supported batch path.
"""

from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass
from typing import Any, Sequence

from evaluation.dataset import AnsweredQuestion

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # must be set before ragas is imported

#: What each metric measures, for tables and plot labels.
METRICS: dict[str, str] = {
    "faithfulness": "Is every claim in the answer supported by the retrieved chunks?",
    "answer_relevancy": "Does the answer address the question that was asked?",
    "answer_correctness": "Does the answer agree with the reference answer?",
    "context_precision": "Are the useful chunks ranked above the useless ones?",
    "context_recall": "Do the retrieved chunks contain everything the reference needs?",
}
METRIC_NAMES = list(METRICS)

#: Question types in the bundled datasets (inferred from the questions).
QUESTION_TYPES = {
    1: "fact lookup",
    2: "definition",
    3: "scenario",
    4: "limit / amount",
    5: "procedure",
}

DEFAULT_JUDGE_MODELS = {"ollama": "qwen2.5:7b", "gemini": "gemini-3.5-flash-lite"}


@dataclass
class Judge:
    """The LLM and embeddings RAGAS uses to grade answers."""

    provider: str
    model: str
    llm: Any
    embeddings: Any
    max_workers: int


def build_judge(
    provider: str = "ollama",
    model: str | None = None,
    ollama_base_url: str | None = None,
    num_ctx: int = 16384,
) -> Judge:
    """Create the judge LLM and embeddings for ``provider`` (``ollama`` or ``gemini``)."""
    from dotenv import find_dotenv, load_dotenv
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    load_dotenv(find_dotenv(usecwd=True))
    provider = provider.strip().lower()
    model = model or os.getenv("JUDGE_MODEL") or DEFAULT_JUDGE_MODELS.get(provider)

    if provider == "ollama":
        from langchain_ollama import ChatOllama, OllamaEmbeddings

        base_url = ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        # num_ctx matters: Ollama's default window is small and would silently
        # cut off the retrieved chunks inside RAGAS prompts.
        chat = ChatOllama(model=model, base_url=base_url, temperature=0, num_ctx=num_ctx)
        emb = OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"), base_url=base_url
        )
        # A local model answers one request at a time; more workers only queue.
        return Judge(provider, model, LangchainLLMWrapper(chat), LangchainEmbeddingsWrapper(emb), 1)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("JUDGE=gemini needs GEMINI_API_KEY in the repo-root .env")
        # bypass_n / bypass_temperature: Gemini rejects multiple candidates.
        llm = LangchainLLMWrapper(
            ChatGoogleGenerativeAI(model=model), bypass_n=True, bypass_temperature=True
        )
        emb = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"))
        return Judge(provider, model, llm, emb, 2)

    raise ValueError(f"Unknown judge provider {provider!r}; use 'ollama' or 'gemini'")


def to_samples(answered: Sequence[AnsweredQuestion]) -> list[dict]:
    """RAGAS single-turn samples: question, answer, retrieved chunks, reference."""
    return [
        {
            "user_input": a.question.user_input,
            "response": a.response,
            "retrieved_contexts": a.retrieved_contexts,
            "reference": a.question.reference,
        }
        for a in answered
    ]


def score(answered: Sequence[AnsweredQuestion], judge: Judge, metric_names: Sequence[str] = METRIC_NAMES):
    """Run RAGAS and return one row per question with a column per metric.

    Extra columns: ``id``, ``type``, ``type_name`` and ``source_hit``. A metric
    is ``NaN`` where the judge failed (timeout or unparsable output).
    """
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas import metrics as legacy

    metrics = [getattr(legacy, name) for name in metric_names]
    run_config = RunConfig(max_workers=judge.max_workers, timeout=600, max_retries=10, max_wait=90)
    result = evaluate(
        EvaluationDataset.from_list(to_samples(answered)),
        metrics=metrics,
        llm=judge.llm,
        embeddings=judge.embeddings,
        run_config=run_config,
    )
    df = result.to_pandas()
    df.insert(0, "id", [a.question.id for a in answered])
    df.insert(1, "type", [a.question.type for a in answered])
    df.insert(2, "type_name", [QUESTION_TYPES.get(a.question.type, str(a.question.type)) for a in answered])
    df["source_hit"] = [source_hit(a) for a in answered]
    return df


def mean_by_type(df, metric_names: Sequence[str] = METRIC_NAMES):
    """Mean of each metric per question type."""
    return df.groupby("type_name")[list(metric_names)].mean()


# --- source hit: a cheap, judge-free retrieval check -------------------------

_CLAUSE_RE = re.compile(r"[A-K]\.\d+(?:\([A-Za-z0-9]+\))*")


def expected_clauses(source_sections: str) -> list[str]:
    """Clause ids named in a dataset's ``source_sections`` field (e.g. ``B.11(B)(i)``)."""
    return _CLAUSE_RE.findall(source_sections or "")


def source_hit(answered: AnsweredQuestion) -> bool | None:
    """Whether any retrieved chunk comes from a clause the question was written from.

    A retrieved ``B.4(A)(i)`` matches an expected ``B.4(A)`` and the other way
    round. ``None`` when the dataset row or the response has no clause data.
    """
    expected = expected_clauses(answered.question.source_sections)
    retrieved = [
        str(item.get("clause_path") or "")
        for item in (answered.evaluation or {}).get("retrieved", [])
    ]
    retrieved = [r for r in retrieved if r]
    if not expected or not retrieved:
        return None
    return any(r.startswith(e) or e.startswith(r) for e in expected for r in retrieved)
