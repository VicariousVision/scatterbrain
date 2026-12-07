"""Question datasets and the cache of answers collected from the backend."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASETS = {
    "small": DATA_DIR / "ragas_dataset_small.jsonl",
    "full": DATA_DIR / "ragas_dataset.jsonl",
}


@dataclass(frozen=True)
class Question:
    """One evaluation question with its reference answer."""

    id: str
    type: int | str
    user_input: str
    reference: str
    reference_contexts: list[str] = field(default_factory=list)
    source_sections: str = ""


@dataclass
class AnsweredQuestion:
    """A question plus what the backend answered and retrieved for it.

    ``retrieved_contexts`` is the full text of every chunk the LLM was shown,
    in ``[n]`` marker order. ``evaluation`` is the backend's raw ``evaluation``
    payload (needed by the retrieval report), or ``None``.
    """

    question: Question
    response: str
    retrieved_contexts: list[str]
    evaluation: dict | None = None

    def to_json(self) -> dict:
        return {**asdict(self.question), "response": self.response,
                "retrieved_contexts": self.retrieved_contexts, "evaluation": self.evaluation}

    @classmethod
    def from_json(cls, row: dict) -> "AnsweredQuestion":
        return cls(
            question=_question_from_row(row),
            response=row["response"],
            retrieved_contexts=row["retrieved_contexts"],
            evaluation=row.get("evaluation"),
        )


def resolve_dataset(name_or_path: str) -> Path:
    """Map ``small``/``full`` to the bundled files; anything else is a path."""
    return DATASETS.get(name_or_path, Path(name_or_path))


def read_jsonl(path: Path) -> list[dict]:
    """Read one JSON object per non-blank line."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """Write one JSON object per line (UTF-8, no ASCII escaping)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_questions(path: Path, limit: int | None = None) -> list[Question]:
    """Load the first ``limit`` questions (all when ``None``)."""
    rows = read_jsonl(path)
    return [_question_from_row(row) for row in rows[:limit]]


def cache_path_for(dataset: Path) -> Path:
    """Where answers for ``dataset`` are cached (next to the dataset)."""
    return dataset.with_name(dataset.stem + "_answered.jsonl")


def _question_from_row(row: dict) -> Question:
    return Question(
        id=row["id"],
        type=row["type"],
        user_input=row["user_input"],
        reference=row["reference"],
        reference_contexts=row.get("reference_contexts") or [],
        source_sections=row.get("source_sections") or "",
    )
