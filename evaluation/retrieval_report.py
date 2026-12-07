"""Retrieval-quality report built from the ``evaluation`` field of chat responses.

Nothing is recomputed here: the backend adds per-chunk similarity data to
``POST /chat/query`` when ``INCLUDE_EVAL_DATA=true``, and this module only
tabulates and plots it. ``extract`` and the parsing helpers need no third-party
packages; ``summarize`` and the plots need pandas, numpy and matplotlib.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Sequence

from evaluation.dataset import AnsweredQuestion

_QUERY_TYPE_RULES = [
    ("summary", ["summarise", "summarize", "summary", "overview", "explain"]),
    ("comparison", ["compare", "difference", "versus", " vs ", "between"]),
    ("list", ["list", "which", "what are the", "enumerate"]),
    ("factual", ["what", "when", "who", "how much", "is there", "does"]),
]


def split_json_objects(text: str) -> list[dict]:
    """Return every top-level JSON object in ``text``, ignoring text between them.

    Raises
    ------
    ValueError
        If an object is malformed (message includes the offset and a snippet).
    """
    decoder, pos, found = json.JSONDecoder(), 0, []
    while True:
        pos = text.find("{", pos)
        if pos < 0:
            return found
        try:
            obj, pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed JSON at offset {pos}: {exc.msg}. Near: {text[pos:pos + 60]!r}"
            ) from exc
        found.append(obj)


def load_responses(raw: str | Iterable[str]) -> list[dict]:
    """Parse one string, or several, of concatenated ``ChatResponse`` JSON objects."""
    chunks = [raw] if isinstance(raw, str) else list(raw)
    return [obj for chunk in chunks for obj in split_json_objects(chunk)]


def responses_from_answers(answered: Iterable[AnsweredQuestion]) -> list[dict]:
    """Rebuild ChatResponse-shaped dicts from cached answers that carry evaluation data."""
    return [
        {
            "response": a.response,
            "history": [{"role": "user", "content": a.question.user_input}],
            "evaluation": a.evaluation,
        }
        for a in answered
    ]


def classify_query(question: str) -> str:
    """Cheap keyword classifier: summary / comparison / list / factual / other."""
    q = question.lower()
    for label, words in _QUERY_TYPE_RULES:
        if any(word in q for word in words):
            return label
    return "other"


def query_type(question: str, index: int, overrides: Mapping[int | str, str]) -> str:
    """Override by response index or question substring, else the classifier."""
    if index in overrides:
        return overrides[index]
    for key, value in overrides.items():
        if isinstance(key, str) and key.lower() in question.lower():
            return value
    return classify_query(question)


def last_user_question(history: Sequence[Any]) -> str:
    """Content of the last history item whose role is ``user``."""
    users = [h["content"] for h in history if isinstance(h, dict) and h.get("role") == "user"]
    return users[-1] if users else ""


def extract(
    responses: Sequence[dict],
    overrides: Mapping[int | str, str] | None = None,
    log=print,
) -> tuple[list[dict], list[dict]]:
    """Flatten responses into ``(chunk_rows, response_rows)``.

    Responses without an ``evaluation`` field (older backend, or
    ``INCLUDE_EVAL_DATA=false``) are skipped with a message.
    """
    overrides = overrides or {}
    chunk_rows: list[dict] = []
    resp_rows: list[dict] = []
    for idx, resp in enumerate(responses):
        evaluation = resp.get("evaluation") if isinstance(resp, dict) else None
        if not evaluation:
            log(f"Response #{idx} has no 'evaluation' field; ask it again with "
                "INCLUDE_EVAL_DATA=true.")
            continue
        rid = f"R{len(resp_rows) + 1}"
        question = last_user_question(resp.get("history", []))
        qtype = query_type(question, idx, overrides)
        resp_rows.append({"resp": rid, "query_type": qtype, "question": question,
                          "answer": resp.get("response", "")})
        for item in evaluation["retrieved"]:
            chunk_rows.append({
                "resp": rid, "query_type": qtype, "marker": item["marker"],
                "rank": item["rank"], "relation": item.get("relation", "primary"),
                "similarity": item["similarity"], "cited": item["cited"],
                "answer_similarity": item.get("answer_similarity"),
                "clause_path": item.get("clause_path"), "label": item.get("label"),
            })
    if not resp_rows:
        raise ValueError("None of the responses contain an 'evaluation' field.")
    return chunk_rows, resp_rows


def summarize(chunk_rows: list[dict], resp_rows: list[dict]):
    """Return ``(per_response, per_query_type)`` DataFrames."""
    import pandas as pd

    chunks = pd.DataFrame(chunk_rows)
    chunks["answer_similarity"] = pd.to_numeric(chunks["answer_similarity"])
    resp = pd.DataFrame(resp_rows)
    primary = chunks[chunks["relation"] == "primary"]
    cited = chunks[chunks["cited"]]
    cited_primary = cited[cited["relation"] == "primary"]

    summary = resp[["resp", "query_type"]].copy()
    summary["question"] = resp["question"].str.slice(0, 60)
    summary["retrieved"] = summary["resp"].map(chunks.groupby("resp").size())
    summary["cited"] = summary["resp"].map(cited.groupby("resp").size()).fillna(0).astype(int)
    summary["mean_sim_cited"] = summary["resp"].map(cited_primary.groupby("resp")["similarity"].mean())
    summary["max_sim_cited"] = summary["resp"].map(cited_primary.groupby("resp")["similarity"].max())
    summary["mean_sim_primary"] = summary["resp"].map(primary.groupby("resp")["similarity"].mean())
    summary["mean_answer_sim_cited"] = summary["resp"].map(cited.groupby("resp")["answer_similarity"].mean())
    by_type = summary.groupby("query_type").agg(
        responses=("resp", "count"),
        mean_sim_cited=("mean_sim_cited", "mean"),
        mean_answer_sim_cited=("mean_answer_sim_cited", "mean"),
    )
    return summary.round(3), by_type.round(3)


def plot_similarity_by_type(chunk_rows: list[dict]):
    """Graph 1: query-vs-chunk similarity per query type (primary hits only).

    Cited chunks are filled blue dots; non-cited are hollow grey.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    df = pd.DataFrame(chunk_rows)
    df = df[df["relation"] == "primary"]
    types = sorted(df["query_type"].unique())
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([df.loc[df.query_type == t, "similarity"] for t in types],
               positions=range(len(types)), widths=0.5, showfliers=False)
    for i, t in enumerate(types):
        for is_cited, style in ((False, dict(facecolors="none", edgecolors="grey")),
                                (True, dict(facecolors="tab:blue", edgecolors="navy"))):
            sub = df[(df.query_type == t) & (df.cited == is_cited)]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(sub)), sub["similarity"], s=45, zorder=3,
                       label=("cited" if is_cited else "not cited") if i == 0 else None, **style)
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels([f"{t}\n(n={(df.query_type == t).sum()})" for t in types])
    ax.set_ylabel("Cosine similarity (query vs chunk)")
    ax.set_title("Graph 1: retrieved[].similarity per query type")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_answer_vs_citations(chunk_rows: list[dict], resp_rows: list[dict]):
    """Graph 2: answer-vs-cited-chunk similarity bars and a response x marker heatmap."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    df = pd.DataFrame(chunk_rows)
    df["answer_similarity"] = pd.to_numeric(df["answer_similarity"])
    resp_df = pd.DataFrame(resp_rows)
    cited = df[df["cited"]].copy()
    cited["tag"] = cited["resp"] + "[" + cited["marker"].astype(str) + "]"
    types = sorted(resp_df["query_type"].unique())
    colors = {t: plt.cm.tab10(i) for i, t in enumerate(types)}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1.2]})
    ax1.bar(cited["tag"], cited["answer_similarity"].fillna(0),
            color=[colors[t] for t in cited["query_type"]])
    ax1.set_ylabel("Cosine similarity (answer vs cited chunk)")
    ax1.set_title("Graph 2a: answer vs cited chunks")
    ax1.tick_params(axis="x", rotation=60)
    ax1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors[t]) for t in types], labels=types)

    resps = list(resp_df["resp"])
    markers = list(range(1, int(df["marker"].max()) + 1))
    grid = np.full((len(resps), len(markers)), np.nan)
    for _, r in cited.iterrows():
        grid[resps.index(r["resp"]), int(r["marker"]) - 1] = r["answer_similarity"]
    cmap = plt.cm.viridis.copy()
    cmap.set_bad("lightgrey")
    im = ax2.imshow(np.ma.masked_invalid(grid), cmap=cmap, aspect="auto")
    ax2.set_xticks(range(len(markers)))
    ax2.set_xticklabels([f"[{m}]" for m in markers])
    ax2.set_yticks(range(len(resps)))
    ax2.set_yticklabels(resps)
    for (i, j), v in np.ndenumerate(grid):
        if not np.isnan(v):
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", color="white", fontsize=8)
    ax2.set_title("Graph 2b: response x citation (grey = not cited)")
    fig.colorbar(im, ax=ax2, label="answer vs chunk similarity")
    fig.tight_layout()
    return fig
