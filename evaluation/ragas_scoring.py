"""Score answered questions with RAGAS, using Gemini as the judge.

Questions, answers and chunk text are sent to Google. Needs the packages in
``backend/requirements-eval.txt`` and ``GEMINI_API_KEY`` (read from ``.env``).
"""

from __future__ import annotations

import os
import warnings
from typing import Sequence

from evaluation.dataset import AnsweredQuestion

METRIC_NAMES = [
    "answer_correctness",
    "answer_relevancy",
    "faithfulness",
    "context_precision",
    "context_recall",
]
EMBEDDING_MODEL = "gemini-embedding-001"


def score(answered: Sequence[AnsweredQuestion], judge_model: str | None = None):
    """Return a DataFrame with one row per question and one column per metric."""
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"  # must be set before ragas is imported
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    from dotenv import find_dotenv, load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    load_dotenv(find_dotenv(usecwd=True))
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("Set GEMINI_API_KEY in the repo-root .env")
    model = judge_model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    # bypass_n / bypass_temperature: Gemini rejects multiple candidates and
    # fixes its own sampling.
    llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=model), bypass_n=True, bypass_temperature=True
    )
    embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    )
    # Few parallel calls plus retries keep free-tier 429s from turning scores into NaN.
    run_config = RunConfig(max_workers=2, timeout=300, max_retries=10, max_wait=90)

    samples = [
        {
            "user_input": a.question.user_input,
            "response": a.response,
            "retrieved_contexts": a.retrieved_contexts,
            "reference": a.question.reference,
        }
        for a in answered
    ]
    result = evaluate(
        EvaluationDataset.from_list(samples),
        metrics=[answer_correctness, answer_relevancy, faithfulness,
                 context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
    )
    df = result.to_pandas()
    df.insert(0, "id", [a.question.id for a in answered])
    df.insert(1, "type", [a.question.type for a in answered])
    return df


def mean_by_type(df):
    """Mean of each metric per question type."""
    return df.groupby("type")[METRIC_NAMES].mean()
