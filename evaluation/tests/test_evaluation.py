"""Tests for the evaluation package (no backend, pandas or ragas needed)."""

from __future__ import annotations

import json

import httpx
import pytest

from evaluation import dataset as ds
from evaluation import retrieval_report as rr
from evaluation import runner


def _reply(question: str) -> dict:
    return {
        "response": f"answer to {question} [1]",
        "history": [],
        "evaluation": {
            "query_embedding_model": "m",
            "retrieved": [
                {"marker": 1, "rank": 1, "similarity": 0.8, "cited": True,
                 "answer_similarity": 0.7, "chunk_text": "chunk one", "clause_path": "B.4"},
                {"marker": 2, "rank": 2, "similarity": 0.5, "cited": False,
                 "chunk_text": "chunk two"},
            ],
        },
    }


def _client(calls: list[str], with_evaluation: bool = True) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        query = json.loads(request.content)["query"]
        calls.append(query)
        body = _reply(query)
        if not with_evaluation:
            body.pop("evaluation")
        return httpx.Response(200, json=body)

    return httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))


def test_bundled_datasets_load() -> None:
    for name in ("small", "full"):
        questions = ds.load_questions(ds.resolve_dataset(name))
        assert questions and all(q.id and q.user_input and q.reference for q in questions)
    assert len(ds.load_questions(ds.resolve_dataset("small"), limit=2)) == 2


def test_collect_answers_asks_only_new_questions_and_caches(tmp_path) -> None:
    questions = ds.load_questions(ds.resolve_dataset("small"), limit=3)
    cache = tmp_path / "answers.jsonl"
    calls: list[str] = []

    first = runner.collect_answers(questions[:2], cache, client=_client(calls))
    assert len(calls) == 2 and first[0].retrieved_contexts == ["chunk one", "chunk two"]

    again = runner.collect_answers(questions, cache, client=_client(calls))
    assert len(calls) == 3  # only the third question was new
    assert [a.question.id for a in again] == [q.id for q in questions]
    assert len(ds.read_jsonl(cache)) == 3


def test_missing_evaluation_data_is_a_clear_error(tmp_path) -> None:
    question = ds.load_questions(ds.resolve_dataset("small"), limit=1)
    with pytest.raises(runner.MissingEvaluationData, match="INCLUDE_EVAL_DATA"):
        runner.collect_answers(question, tmp_path / "c.jsonl", client=_client([], with_evaluation=False))


def test_split_json_objects_handles_concatenated_and_malformed_input() -> None:
    assert rr.split_json_objects('noise {"a": 1}\n{"b": {"c": 2}} tail') == [{"a": 1}, {"b": {"c": 2}}]
    with pytest.raises(ValueError, match="Malformed JSON"):
        rr.split_json_objects('{"a": ')


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Summarise the manual", "summary"),
        ("Compare A and B", "comparison"),
        ("List the codes", "list"),
        ("How much is the limit?", "factual"),
        ("Tell me stuff", "other"),
    ],
)
def test_classify_query(question: str, expected: str) -> None:
    assert rr.classify_query(question) == expected


def test_query_type_overrides_by_index_and_substring() -> None:
    assert rr.query_type("What is X?", 0, {0: "summary"}) == "summary"
    assert rr.query_type("What is working capital?", 5, {"working capital": "list"}) == "list"
    assert rr.query_type("What is X?", 5, {}) == "factual"


def test_extract_skips_responses_without_evaluation() -> None:
    logged: list[str] = []
    good = _reply("q")
    good["history"] = [{"role": "user", "content": "What is it?"}]
    chunks, responses = rr.extract([{"response": "old"}, good], log=logged.append)
    assert len(logged) == 1 and "#0" in logged[0]
    assert [r["resp"] for r in responses] == ["R1"] and responses[0]["question"] == "What is it?"
    assert [(c["marker"], c["cited"]) for c in chunks] == [(1, True), (2, False)]

    with pytest.raises(ValueError):
        rr.extract([{"response": "old"}], log=lambda _: None)


def test_cached_answers_feed_the_report(tmp_path) -> None:
    question = ds.load_questions(ds.resolve_dataset("small"), limit=1)
    answered = runner.collect_answers(question, tmp_path / "c.jsonl", client=_client([]))
    chunks, responses = rr.extract(rr.responses_from_answers(answered))
    assert responses[0]["question"] == question[0].user_input and len(chunks) == 2
