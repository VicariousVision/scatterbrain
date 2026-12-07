"""Graphs for a RAGAS score table (the DataFrame from ``ragas_scoring.score``).

Every function returns a matplotlib Figure so it can be shown in a notebook
or saved with ``fig.savefig(...)``.
"""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.ragas_scoring import METRIC_NAMES

_SHORT = {
    "faithfulness": "faithful",
    "answer_relevancy": "relevancy",
    "answer_correctness": "correctness",
    "context_precision": "ctx precision",
    "context_recall": "ctx recall",
}


def _metrics(df: pd.DataFrame, metric_names: Sequence[str] | None) -> list[str]:
    return [m for m in (metric_names or METRIC_NAMES) if m in df.columns]


def overall_bar(df: pd.DataFrame, metric_names: Sequence[str] | None = None):
    """Mean score per metric, with the value and the number of scored questions."""
    names = _metrics(df, metric_names)
    means = df[names].mean()
    counts = df[names].notna().sum()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = plt.cm.RdYlGn(means.fillna(0).to_numpy())
    bars = ax.bar([_SHORT.get(n, n) for n in names], means.fillna(0), color=colors, edgecolor="black")
    for bar, mean, n in zip(bars, means, counts):
        label = "n/a" if np.isnan(mean) else f"{mean:.2f}"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{label}\n(n={n})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("mean score (0–1)")
    ax.set_title(f"RAGAS scores: mean over {len(df)} question(s)")
    ax.axhline(1.0, color="grey", lw=0.5, ls="--")
    fig.tight_layout()
    return fig


def by_type_bars(df: pd.DataFrame, metric_names: Sequence[str] | None = None):
    """Grouped bars: mean of each metric per question type."""
    names = _metrics(df, metric_names)
    table = df.groupby("type_name")[names].mean()
    sizes = df.groupby("type_name").size()
    x = np.arange(len(names))
    width = 0.8 / max(len(table), 1)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, (type_name, row) in enumerate(table.iterrows()):
        ax.bar(x + i * width - 0.4 + width / 2, row.fillna(0), width,
               label=f"{type_name} (n={sizes[type_name]})")
    ax.set_xticks(x)
    ax.set_xticklabels([_SHORT.get(n, n) for n in names])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mean score")
    ax.set_title("RAGAS scores by question type")
    ax.legend(fontsize=8, ncol=min(len(table), 3), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    return fig


def question_heatmap(df: pd.DataFrame, metric_names: Sequence[str] | None = None):
    """One row per question, one column per metric. Grey cells = judge failed."""
    names = _metrics(df, metric_names)
    grid = df[names].to_numpy(dtype=float)
    labels = [f"{qid} · {t}" for qid, t in zip(df["id"], df["type_name"])]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(df) + 1.6))
    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad("lightgrey")
    im = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([_SHORT.get(n, n) for n in names], rotation=30, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Score per question")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    return fig


def distributions(df: pd.DataFrame, metric_names: Sequence[str] | None = None):
    """Box plot plus individual points per metric (spread, not just the mean)."""
    names = _metrics(df, metric_names)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    data = [df[n].dropna().to_numpy() for n in names]
    ax.boxplot(data, positions=range(len(names)), widths=0.5, showfliers=False)
    for i, values in enumerate(data):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=30, alpha=0.7, zorder=3)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([_SHORT.get(n, n) for n in names])
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Score distribution per metric")
    fig.tight_layout()
    return fig


def retrieval_vs_generation(df: pd.DataFrame):
    """Context recall (retrieval) against answer correctness (end result).

    Bottom-left: retrieval missed, so the answer could not be right.
    Top-left: right answer without full context (lucky or prior knowledge).
    Bottom-right: the context was there but the LLM got it wrong.
    """
    if not {"context_recall", "answer_correctness"} <= set(df.columns):
        raise ValueError("needs context_recall and answer_correctness columns")
    fig, ax = plt.subplots(figsize=(7, 6))
    for type_name, sub in df.groupby("type_name"):
        ax.scatter(sub["context_recall"], sub["answer_correctness"], s=70, label=type_name,
                   edgecolor="black", alpha=0.85)
        for _, row in sub.iterrows():
            ax.annotate(row["id"], (row["context_recall"], row["answer_correctness"]),
                        fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.axvline(0.5, color="grey", ls="--", lw=0.8)
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.text(0.02, 0.02, "retrieval missed", transform=ax.transAxes, color="firebrick")
    ax.text(0.98, 0.02, "LLM missed", transform=ax.transAxes, ha="right", color="darkorange")
    ax.text(0.98, 0.96, "good", transform=ax.transAxes, ha="right", color="green")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("context_recall (did retrieval find the facts?)")
    ax.set_ylabel("answer_correctness (is the answer right?)")
    ax.set_title("Where answers fail: retrieval or generation")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    fig.tight_layout()
    return fig


def source_hit_bar(df: pd.DataFrame):
    """Share of questions whose expected source clause was retrieved, per type."""
    known = df[df["source_hit"].notna()].copy()
    fig, ax = plt.subplots(figsize=(8, 4))
    if known.empty:
        ax.text(0.5, 0.5, "No clause data in the answers", ha="center", va="center")
        ax.set_axis_off()
        return fig
    known["source_hit"] = known["source_hit"].astype(bool)
    rate = known.groupby("type_name")["source_hit"].mean()
    ax.bar(rate.index, rate.to_numpy(), color="steelblue", edgecolor="black")
    for i, v in enumerate(rate):
        ax.text(i, v + 0.02, f"{v:.0%}", ha="center")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("questions with the expected clause retrieved")
    ax.set_title(f"Source hit rate (overall {known['source_hit'].mean():.0%}, n={len(known)})")
    fig.tight_layout()
    return fig


ALL_PLOTS = {
    "overall": overall_bar,
    "by_type": by_type_bars,
    "per_question": question_heatmap,
    "distribution": distributions,
    "retrieval_vs_generation": retrieval_vs_generation,
    "source_hit": source_hit_bar,
}
