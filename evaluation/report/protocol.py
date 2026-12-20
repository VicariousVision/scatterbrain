"""Answer the RAGAS questions with scatterbrain and score them, one question at a time.

This is the protocol used for the Legal GraphRAG (scatter_graph) report, applied to
scatterbrain: the same 34-question dataset, the same five RAGAS metrics, the same judge
(``evaluation.ragas_scoring.build_judge``: local Ollama ``qwen2.5:7b``, temperature 0,
``num_ctx`` 16384, ``nomic-embed-text`` embeddings) and the same ``RunConfig``.

Each answer and each score is appended to a JSONL file as soon as it exists, so an
interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import httpx

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # before ragas is imported

from evaluation.ragas_scoring import METRIC_NAMES, METRICS, QUESTION_TYPES, expected_clauses  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATASET = REPO / "evaluation" / "data" / "ragas_dataset.jsonl"
RESULTS = HERE / "results"
ANSWERS = RESULTS / "answers.jsonl"
SCORES = RESULTS / "scores.jsonl"

__all__ = ["METRICS", "METRIC_NAMES", "QUESTION_TYPES"]

APP_URL = os.getenv("EVAL_APP_URL", "http://localhost:8000")
JUDGE_PROVIDER = "ollama"
JUDGE_MODEL = os.getenv("REPORT_JUDGE_MODEL", "qwen2.5:7b")

#: Scatterbrain's Ollama prompt has no fixed refusal sentence ("say so plainly"), so a
#: refusal is recognised by wording. The list was checked against every answer by hand.
_REFUSAL = re.compile(
    r"(can(?:no|')t find|could not find|couldn't find|unable to find|"
    r"do(?:es)? not (?:contain|provide|include|specify|mention|state)|"
    r"don't (?:contain|provide|include|specify|mention)|"
    r"not (?:enough|sufficient) information|no (?:relevant )?information (?:about|on|regarding))",
    re.IGNORECASE,
)


@dataclass
class Question:
    id: str
    type: int
    user_input: str
    reference: str
    reference_contexts: list[str]
    source_sections: str

    @property
    def type_name(self) -> str:
        return QUESTION_TYPES.get(self.type, str(self.type))


def load_dataset(path: Path = DATASET) -> list[Question]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [Question(**row) for row in rows]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def is_refusal(answer: str) -> bool:
    """True when the answer says the documents do not hold the answer.

    Only the opening of the answer is checked: a correct answer that later notes a
    detail the manual leaves out is not a refusal.
    """
    return bool(_REFUSAL.search(answer[:240]))


def app_config() -> dict[str, Any]:
    """The settings that shape an answer, read from the repo-root ``.env``."""
    from dotenv import dotenv_values

    env = dotenv_values(REPO / ".env")
    keys = {
        "llm_provider": ("LLM_PROVIDER", "ollama"),
        "llm_model": ("OLLAMA_MODEL", ""),
        "embedding_model": ("OLLAMA_EMBEDDING_MODEL", ""),
        "num_ctx": ("OLLAMA_NUM_CTX", ""),
        "retrieval_top_k": ("RETRIEVAL_TOP_K", ""),
        "retrieval_candidate_pool": ("RETRIEVAL_CANDIDATE_POOL", ""),
        "max_children_per_parent": ("RETRIEVAL_MAX_CHILDREN_PER_PARENT", ""),
        "max_children_per_section": ("RETRIEVAL_MAX_CHILDREN_PER_SECTION", ""),
    }
    return {name: env.get(key) or default for name, (key, default) in keys.items()}


# --- step 1: answers -------------------------------------------------------------------


def answer_all(questions: Iterable[Question], app_url: str = APP_URL, limit: int | None = None) -> None:
    """Ask each question once through ``POST /chat/query`` (single turn, no history)."""
    done = {row["id"] for row in read_jsonl(ANSWERS)}
    todo = [q for q in questions if q.id not in done][:limit]
    _log(f"{len(done)} answered already, {len(todo)} to go ({app_url})")
    config = app_config()
    with httpx.Client(base_url=app_url, timeout=900) as client:
        health = client.get("/health").json()
        if health.get("status") != "ok":
            raise SystemExit(f"The backend is not ready: {json.dumps(health)}")
        config["health_model"] = health.get("llm_model")
        for i, q in enumerate(todo, 1):
            started = time.perf_counter()
            reply = client.post("/chat/query", json={"query": q.user_input})
            reply.raise_for_status()
            body = reply.json()
            seconds = round(time.perf_counter() - started, 2)
            evaluation = body.get("evaluation") or {}
            retrieved = evaluation.get("retrieved") or []
            if not retrieved and body.get("retrieved_chunks"):
                raise SystemExit("No evaluation payload: set INCLUDE_EVAL_DATA=true and restart.")
            _append(
                ANSWERS,
                {
                    "id": q.id,
                    "response": body["response"],
                    "no_answer": is_refusal(body["response"]),
                    "retrieved_contexts": [item["chunk_text"] for item in retrieved],
                    "retrieved": [
                        {k: item.get(k) for k in ("marker", "relation", "similarity", "cited",
                                                  "clause_path", "section_id", "answer_similarity")}
                        for item in retrieved
                    ],
                    "n_citations": len(body.get("citations") or []),
                    "config": config,
                    "latency_s": seconds,
                },
            )
            flag = " (refused)" if is_refusal(body["response"]) else ""
            _log(f"answer {i}/{len(todo)} {q.id} in {seconds:.1f}s{flag}")


# --- step 2: RAGAS scores ----------------------------------------------------------------


def _clean(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def score_all(questions: Iterable[Question], limit: int | None = None) -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas import metrics as legacy

    from evaluation.ragas_scoring import build_judge

    by_id = {q.id: q for q in questions}
    answers = [a for a in read_jsonl(ANSWERS) if a["id"] in by_id]
    done = {row["id"] for row in read_jsonl(SCORES)}
    todo = [a for a in answers if a["id"] not in done][:limit]
    _log(f"{len(done)} scored already, {len(todo)} to go (judge {JUDGE_MODEL})")

    judge = build_judge(JUDGE_PROVIDER, JUDGE_MODEL)
    metrics = [getattr(legacy, name) for name in METRIC_NAMES]
    run_config = RunConfig(max_workers=judge.max_workers, timeout=600, max_retries=10, max_wait=90)
    for i, a in enumerate(todo, 1):
        q = by_id[a["id"]]
        started = time.perf_counter()
        sample = {
            "user_input": q.user_input,
            "response": a["response"],
            "retrieved_contexts": a["retrieved_contexts"],
            "reference": q.reference,
        }
        result = evaluate(
            EvaluationDataset.from_list([sample]),
            metrics=metrics,
            llm=judge.llm,
            embeddings=judge.embeddings,
            run_config=run_config,
            show_progress=False,
        )
        row = result.to_pandas().iloc[0]
        scores = {name: _clean(row.get(name)) for name in METRIC_NAMES}
        seconds = round(time.perf_counter() - started, 1)
        _append(SCORES, {"id": q.id, **scores, "judge_model": judge.model, "judge_seconds": seconds})
        shown = "  ".join(f"{k[:12]}={'-' if v is None else f'{v:.2f}'}" for k, v in scores.items())
        _log(f"score {i}/{len(todo)} {q.id} in {seconds:.0f}s  {shown}")


# --- judge-free retrieval checks -----------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def reference_coverage(reference_contexts: list[str], retrieved: list[str]) -> float | None:
    """Best share of the gold passage's words found in one retrieved excerpt (0 to 1).

    The same text check the scatter_graph report uses, so the two systems can be
    compared on it: for each gold passage, the retrieved excerpt that contains most of
    its distinct words; the mean over the gold passages.
    """
    if not reference_contexts or not retrieved:
        return None
    chunks = [_words(c) for c in retrieved]
    shares = []
    for ref in reference_contexts:
        ref_words = _words(ref)
        if not ref_words:
            continue
        shares.append(max(len(ref_words & c) / len(ref_words) for c in chunks))
    return sum(shares) / len(shares) if shares else None


def clause_hit(source_sections: str, retrieved: list[dict[str, Any]]) -> bool | None:
    """Scatterbrain's own ``source_hit``: a retrieved clause id matches a gold clause id."""
    expected = expected_clauses(source_sections)
    paths = [str(item.get("clause_path") or "") for item in retrieved]
    paths = [p for p in paths if p]
    if not expected or not paths:
        return None
    return any(p.startswith(e) or e.startswith(p) for e in expected for p in paths)
