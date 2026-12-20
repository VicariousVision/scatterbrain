"""Statistics, figures and LaTeX tables for ``evaluation/paper/report.tex``.

Inputs: ``results/answers.jsonl``, ``results/scores.jsonl`` and, for the paired comparison,
``data/scatter_graph_scores.csv`` (a copy of the Legal GraphRAG report's per-question scores).
Outputs (all regenerated on each run):

- ``paper/figures/*.pdf``            charts
- ``paper/tables/*.tex``             booktabs tables, included with \\input
- ``paper/tables/macros.tex``        numbers quoted in the text (\\nQuestions, \\meanFaithfulness, ...)
- ``results/scores.csv``             one row per question, every column
- ``results/summary.json``           the headline statistics
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .protocol import (  # noqa: E402
    ANSWERS,
    HERE,
    METRIC_NAMES,
    QUESTION_TYPES,
    RESULTS,
    SCORES,
    Question,
    clause_hit,
    read_jsonl,
    reference_coverage,
)

PAPER = Path(__file__).resolve().parents[1] / "paper"
BASELINE = HERE / "data" / "scatter_graph_scores.csv"
SYSTEMS = {"sb": "scatterbrain", "sg": "Legal GraphRAG"}
SYSTEM_COLORS = {"sb": "#4C72B0", "sg": "#DD8452"}
FIGURES = PAPER / "figures"
TABLES = PAPER / "tables"

LABELS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer relevancy",
    "answer_correctness": "Answer correctness",
    "context_precision": "Context precision",
    "context_recall": "Context recall",
}
SHORT = {
    "faithfulness": "Faith.",
    "answer_relevancy": "Relev.",
    "answer_correctness": "Correct.",
    "context_precision": "C.\\ prec.",
    "context_recall": "C.\\ recall",
}
HIT_THRESHOLD = 0.8
BOOTSTRAP = 10_000
SEED = 0

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)
TYPE_COLORS = dict(zip(QUESTION_TYPES.values(), plt.get_cmap("tab10").colors))


# --- data ------------------------------------------------------------------------------------


def load_frame(questions: Sequence[Question]) -> pd.DataFrame:
    answers = {a["id"]: a for a in read_jsonl(ANSWERS)}
    scores = {s["id"]: s for s in read_jsonl(SCORES)}
    rows = []
    for q in questions:
        if q.id not in scores:
            continue
        a, s = answers[q.id], scores[q.id]
        coverage = reference_coverage(q.reference_contexts, a["retrieved_contexts"])
        primary = [r for r in a["retrieved"] if r.get("relation") == "primary"]
        sims = [r["similarity"] for r in primary if r.get("similarity") is not None]
        rows.append(
            {
                "id": q.id,
                "type": q.type,
                "type_name": q.type_name,
                "question": q.user_input,
                "reference": q.reference,
                "response": a["response"],
                "no_answer": a["no_answer"],
                "latency_s": a["latency_s"],
                "answer_words": len(a["response"].split()),
                "n_contexts": len(a["retrieved_contexts"]),
                "context_chars": sum(len(c) for c in a["retrieved_contexts"]),
                "n_primary": len(primary),
                "n_cited": sum(bool(r.get("cited")) for r in a["retrieved"]),
                "top_similarity": max(sims) if sims else None,
                "clause_hit": clause_hit(q.source_sections, a["retrieved"]),
                "reference_coverage": coverage,
                "reference_hit": None if coverage is None else coverage >= HIT_THRESHOLD,
                "judge_seconds": s.get("judge_seconds"),
                **{m: s.get(m) for m in METRIC_NAMES},
            }
        )
    df = pd.DataFrame(rows)
    for m in METRIC_NAMES:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    return df


def bootstrap_ci(values: np.ndarray, n: int = BOOTSTRAP, seed: int = SEED) -> tuple[float, float]:
    """Percentile bootstrap 95 % interval of the mean."""
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def describe(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METRIC_NAMES:
        v = df[m].to_numpy(dtype=float)
        valid = v[~np.isnan(v)]
        lo, hi = bootstrap_ci(v)
        rows.append(
            {
                "metric": m,
                "n": len(valid),
                "mean": valid.mean(),
                "ci_low": lo,
                "ci_high": hi,
                "sd": valid.std(ddof=1),
                "median": np.median(valid),
                "min": valid.min(),
                "max": valid.max(),
                "share_ge_0_8": (valid >= 0.8).mean(),
                "mean_answered": df.loc[~df["no_answer"].astype(bool), m].mean(),
                "mean_refused": df.loc[df["no_answer"].astype(bool), m].mean(),
            }
        )
    return pd.DataFrame(rows).set_index("metric")


# --- LaTeX helpers ----------------------------------------------------------------------------

_TEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def tex(text: str) -> str:
    text = str(text).replace("**", "")  # Markdown bold in model answers
    text = re.sub(r"(^|\n)\s*[*-]\s+", r"\1 -- ", text)  # Markdown bullets
    text = re.sub(r"\s+", " ", text).strip()
    text = "".join(_TEX_ESCAPES.get(ch, ch) for ch in text)
    text = text.replace("·", r"$\cdot$")
    return text.replace("–", "--").replace("—", "---").replace("’", "'").replace("‘", "`")


def f2(x: float) -> str:
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def _write(name: str, body: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text(body.rstrip() + "\n")


def _macro_name(metric: str) -> str:
    return "".join(part.capitalize() for part in metric.split("_"))


# --- tables ------------------------------------------------------------------------------------


def table_overall(stats: pd.DataFrame) -> None:
    best = stats["mean"].idxmax()
    lines = [
        r"\begin{tabular}{lrrcrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{6}{c}{All questions} & \multicolumn{2}{c}{Mean by outcome} \\",
        r"\cmidrule(lr){3-8}\cmidrule(lr){9-10}",
        r"Metric & $n$ & Mean & 95\,\% CI & SD & Median & Min & $\geq 0.8$ & Answered & Refused \\",
        r"\midrule",
    ]
    for m, r in stats.iterrows():
        mean = f2(r["mean"])
        if m == best:
            mean = rf"\textbf{{{mean}}}"
        lines.append(
            f"{LABELS[m]} & {int(r['n'])} & {mean} & [{f2(r['ci_low'])}, {f2(r['ci_high'])}] & "
            f"{f2(r['sd'])} & {f2(r['median'])} & {f2(r['min'])} & {r['share_ge_0_8'] * 100:.0f}\\,\\% & "
            f"{f2(r['mean_answered'])} & {f2(r['mean_refused'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("overall.tex", "\n".join(lines))


def table_by_type(df: pd.DataFrame) -> None:
    grouped = df.groupby("type", sort=True)
    cols = " ".join(["r"] * len(METRIC_NAMES))
    lines = [
        rf"\begin{{tabular}}{{lr{cols}}}",
        r"\toprule",
        "Question type & $n$ & " + " & ".join(SHORT[m] for m in METRIC_NAMES) + r" \\",
        r"\midrule",
    ]
    means = grouped[METRIC_NAMES].mean()
    col_max = means.max()
    for t, sub in grouped:
        cells = []
        for m in METRIC_NAMES:
            v = sub[m].mean()
            cell = f2(v)
            if not np.isnan(v) and np.isclose(v, col_max[m]):
                cell = rf"\textbf{{{cell}}}"
            cells.append(cell)
        lines.append(f"{QUESTION_TYPES[t].capitalize()} & {len(sub)} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(
        f"All & {len(df)} & " + " & ".join(f2(df[m].mean()) for m in METRIC_NAMES) + r" \\"
    )
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("by_type.tex", "\n".join(lines))


def table_correlation(corr: pd.DataFrame) -> None:
    cols = " ".join(["r"] * len(METRIC_NAMES))
    lines = [
        rf"\begin{{tabular}}{{l{cols}}}",
        r"\toprule",
        " & " + " & ".join(SHORT[m] for m in METRIC_NAMES) + r" \\",
        r"\midrule",
    ]
    for i, a in enumerate(METRIC_NAMES):
        cells = [f2(corr.loc[a, b]) if j <= i else "" for j, b in enumerate(METRIC_NAMES)]
        lines.append(f"{LABELS[a]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("correlation.tex", "\n".join(lines))


def table_system(df: pd.DataFrame, config: dict) -> None:
    lat = df["latency_s"]
    cov = df["reference_coverage"].dropna()
    hits = df["reference_hit"].dropna().astype(bool)
    clause = df["clause_hit"].dropna().astype(bool)
    rows = [
        ("Questions asked", f"{len(df)}"),
        ("Refusals (answer says the documents lack it)", f"{int(df['no_answer'].sum())} ({df['no_answer'].mean() * 100:.0f}\\,\\%)"),
        ("Excerpts shown to the model per question", f"{df['n_contexts'].median():.0f} (median; {df['n_primary'].median():.0f} search hits)"),
        ("Context length per question (characters)", f"{df['context_chars'].median():,.0f} (median)".replace(",", "\\,")),
        ("Top-1 query--chunk cosine similarity", f"{df['top_similarity'].median():.2f} (median)"),
        ("Excerpts cited in the answer", f"{df['n_cited'].median():.0f} (median)"),
        ("Gold clause retrieved (clause-id match)", f"{clause.sum()}/{len(clause)} ({clause.mean() * 100:.0f}\\,\\%)"),
        ("Gold-passage word coverage", f"{cov.mean():.2f} (mean), {cov.median():.2f} (median)"),
        (f"Gold passage retrieved (coverage $\\geq {HIT_THRESHOLD}$)", f"{hits.sum()}/{len(hits)} ({hits.mean() * 100:.0f}\\,\\%)"),
        ("Answer length (words)", f"{df['answer_words'].median():.0f} (median)"),
        ("Answer latency (s)", f"{lat.median():.1f} median, IQR {lat.quantile(0.25):.1f}--{lat.quantile(0.75):.1f}"),
        ("Judge time per question (s)", f"{df['judge_seconds'].median():.0f} (median)"),
    ]
    lines = [r"\begin{tabular}{ll}", r"\toprule", r"Quantity & Value \\", r"\midrule"]
    lines += [f"{k} & {v} \\\\" for k, v in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("system.tex", "\n".join(lines))


def table_per_question(df: pd.DataFrame) -> None:
    cols = " ".join(["r"] * len(METRIC_NAMES))
    head = "ID & Type & " + " & ".join(SHORT[m] for m in METRIC_NAMES) + r" & Cov. \\"
    lines = [
        rf"\begin{{longtable}}{{ll{cols}r}}",
        r"\caption{Per-question RAGAS scores. Cov.\ is the gold-passage word coverage "
        r"(Section~\ref{sec:retrieval}). A dash marks a judge failure.}\label{tab:perq}\\",
        r"\toprule", head, r"\midrule", r"\endfirsthead",
        r"\toprule", head, r"\midrule", r"\endhead",
        r"\bottomrule", r"\endfoot",
    ]
    for _, r in df.iterrows():
        cells = " & ".join(f2(r[m]) for m in METRIC_NAMES)
        refused = r"$^\dagger$" if r["no_answer"] else ""
        lines.append(f"{r['id']}{refused} & {tex(r['type_name'])} & {cells} & {f2(r['reference_coverage'])} \\\\")
    lines.append(r"\end{longtable}")
    _write("per_question.tex", "\n".join(lines))


def table_worst(df: pd.DataFrame, k: int = 3) -> None:
    worst = df.dropna(subset=["answer_correctness"]).nsmallest(k, "answer_correctness")
    lines = []
    for _, r in worst.iterrows():
        response = r["response"]
        if len(response) > 700:
            response = response[:700].rsplit(" ", 1)[0] + " [...]"
        scores = ", ".join(f"{SHORT[m]} {f2(r[m])}" for m in METRIC_NAMES)
        lines += [
            r"\begin{tcolorbox}[title={" + f"{r['id']} ({tex(r['type_name'])})" + "}]",
            r"\textbf{Question.} " + tex(r["question"]) + r"\par\smallskip",
            r"\textbf{Reference.} " + tex(r["reference"]) + r"\par\smallskip",
            r"\textbf{System answer.} " + tex(response) + r"\par\smallskip",
            r"\textbf{Scores.} " + scores
            + f"; gold-passage coverage {f2(r['reference_coverage'])}.",
            r"\end{tcolorbox}",
            "",
        ]
    _write("worst.tex", "\n".join(lines))


def write_macros(df: pd.DataFrame, stats: pd.DataFrame, corr: pd.DataFrame, config: dict) -> dict:
    hits = df["reference_hit"].dropna().astype(bool)
    clause = df["clause_hit"].dropna().astype(bool)
    full_recall = df["context_recall"] >= 0.999
    macros = {
        "nQuestions": str(len(df)),
        "nTypes": str(df["type"].nunique()),
        "nRefusals": str(int(df["no_answer"].sum())),
        "appModel": tex(config.get("llm_model", "")),
        "appEmbedder": tex(config.get("embedding_model", "")),
        "topK": str(config.get("retrieval_top_k", "")),
        "candidatePool": str(config.get("retrieval_candidate_pool", "")),
        "numCtx": f"{int(config.get('num_ctx') or 0):,}".replace(",", "\\,"),
        "medianContexts": f"{df['n_contexts'].median():.0f}",
        "medianContextChars": f"{df['context_chars'].median():,.0f}".replace(",", "\\,"),
        "clauseHitCount": f"{clause.sum()}/{len(clause)}",
        "clauseHitRate": f"{clause.mean() * 100:.0f}",
        "nFullRecall": str(int(full_recall.sum())),
        "nFullRecallWrong": str(int((full_recall & (df["answer_correctness"] < 0.5)).sum())),
        "medianJudgeSeconds": f"{df['judge_seconds'].median():.0f}",
        "corrFaithCorrectness": f2(corr.loc["faithfulness", "answer_correctness"]),
        "corrPrecRecall": f2(corr.loc["context_precision", "context_recall"]),
        "nZeroRelevancy": str(int((df["answer_relevancy"] == 0).sum())),
        "nExcerpts": str(int(df["n_contexts"].sum())),
        "nSupportExcerpts": str(int((df["n_contexts"] - df["n_primary"]).sum())),
        "shareSupport": f"{(df['n_contexts'] - df['n_primary']).sum() / df['n_contexts'].sum() * 100:.0f}",
        "nFaithOne": str(int((df["faithfulness"] >= 0.999).sum())),
        "nCorrectHigh": str(int((df["answer_correctness"] >= 0.8).sum())),
        "nCorrectLow": str(int((df["answer_correctness"] < 0.5).sum())),
        "medianLatency": f"{df['latency_s'].median():.1f}",
        "hitRate": f"{hits.mean() * 100:.0f}",
        "hitCount": f"{hits.sum()}/{len(hits)}",
        "meanCoverage": f2(df["reference_coverage"].mean()),
        "corrRecallCorrectness": f2(corr.loc["context_recall", "answer_correctness"]),
        "corrCoverageRecall": f2(
            df[["reference_coverage", "context_recall"]].corr(method="spearman").iloc[0, 1]
        ),
        "nBootstrap": f"{BOOTSTRAP:,}".replace(",", "\\,"),
    }
    for m, r in stats.iterrows():
        name = _macro_name(m)
        macros[f"mean{name}"] = f2(r["mean"])
        macros[f"ciLow{name}"] = f2(r["ci_low"])
        macros[f"ciHigh{name}"] = f2(r["ci_high"])
        macros[f"median{name}"] = f2(r["median"])
        macros[f"n{name}"] = str(int(r["n"]))
        macros[f"meanAnswered{name}"] = f2(r["mean_answered"])
        macros[f"meanRefused{name}"] = f2(r["mean_refused"])
    by_type = df.groupby("type")["answer_correctness"].mean()
    macros["bestTypeCorrectness"] = tex(QUESTION_TYPES[int(by_type.idxmax())])
    macros["bestTypeCorrectnessValue"] = f2(by_type.max())
    macros["worstTypeCorrectness"] = tex(QUESTION_TYPES[int(by_type.idxmin())])
    macros["worstTypeCorrectnessValue"] = f2(by_type.min())
    return macros


def _write_macros(macros: dict) -> None:
    body = "% Generated by `python -m evaluation.report figures`. Do not edit.\n"
    body += "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items())
    _write("macros.tex", body)


# --- paired comparison with Legal GraphRAG -----------------------------------------------------


def load_baseline() -> pd.DataFrame | None:
    if not BASELINE.exists():
        return None
    base = pd.read_csv(BASELINE)
    for m in METRIC_NAMES:
        base[m] = pd.to_numeric(base[m], errors="coerce")
    return base


def paired_bootstrap_ci(diff: np.ndarray, n: int = BOOTSTRAP, seed: int = SEED) -> tuple[float, float]:
    return bootstrap_ci(diff, n=n, seed=seed)


def compare(df: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Per metric: both means, the paired mean difference (sb - sg), its bootstrap CI,
    a two-sided Wilcoxon signed-rank test and Holm-adjusted p-values, and win/tie/loss counts."""
    from scipy.stats import wilcoxon

    merged = df[["id", *METRIC_NAMES]].merge(base[["id", *METRIC_NAMES]], on="id", suffixes=("_sb", "_sg"))
    rows = []
    for m in METRIC_NAMES:
        pair = merged[[f"{m}_sb", f"{m}_sg"]].dropna()
        d = (pair[f"{m}_sb"] - pair[f"{m}_sg"]).to_numpy()
        lo, hi = paired_bootstrap_ci(d)
        nonzero = d[np.abs(d) > 1e-9]
        p = wilcoxon(nonzero).pvalue if len(nonzero) >= 6 else float("nan")
        # matched-pairs rank-biserial correlation as effect size
        ranks = pd.Series(np.abs(nonzero)).rank().to_numpy()
        rbc = (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum() if len(nonzero) else float("nan")
        rows.append(
            {
                "metric": m,
                "n": len(d),
                "mean_sb": pair[f"{m}_sb"].mean(),
                "mean_sg": pair[f"{m}_sg"].mean(),
                "diff": d.mean(),
                "ci_low": lo,
                "ci_high": hi,
                "p": p,
                "rbc": rbc,
                "wins": int((d > 1e-9).sum()),
                "ties": int((np.abs(d) <= 1e-9).sum()),
                "losses": int((d < -1e-9).sum()),
            }
        )
    out = pd.DataFrame(rows).set_index("metric")
    # Holm-Bonferroni over the five metrics
    order = out["p"].sort_values().index
    k = len(order)
    adj, running = {}, 0.0
    for i, m in enumerate(order):
        running = max(running, min(1.0, (k - i) * out.at[m, "p"]))
        adj[m] = running
    out["p_holm"] = pd.Series(adj)
    return out


def _p(p: float) -> str:
    if p is None or np.isnan(p):
        return "--"
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def table_comparison(cmp: pd.DataFrame) -> None:
    lines = [
        r"\begin{tabular}{lrrrcrrrc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Mean} & \multicolumn{2}{c}{Paired difference} & \multicolumn{3}{c}{Wilcoxon} & \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
        r"Metric & SB & GR & $\bar d$ & 95\,\% CI & $p$ & $p_{\text{Holm}}$ & $r_{rb}$ & W/T/L \\",
        r"\midrule",
    ]
    for m, r in cmp.iterrows():
        d = f"{r['diff']:+.2f}"
        if not np.isnan(r["p_holm"]) and r["p_holm"] < 0.05:
            d = rf"\textbf{{{d}}}"
        lines.append(
            f"{LABELS[m]} & {f2(r['mean_sb'])} & {f2(r['mean_sg'])} & {d} & "
            f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] & {_p(r['p'])} & {_p(r['p_holm'])} & "
            f"{r['rbc']:+.2f} & {int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("comparison.tex", "\n".join(lines))


def comparison_macros(df: pd.DataFrame, base: pd.DataFrame, cmp: pd.DataFrame) -> dict:
    macros = {}
    for m, r in cmp.iterrows():
        name = _macro_name(m)
        macros[f"baseMean{name}"] = f2(r["mean_sg"])
        macros[f"diff{name}"] = f"{r['diff']:+.2f}"
        macros[f"diffLow{name}"] = f"{r['ci_low']:+.2f}"
        macros[f"diffHigh{name}"] = f"{r['ci_high']:+.2f}"
        macros[f"p{name}"] = _p(r["p"])
        macros[f"pHolm{name}"] = _p(r["p_holm"])
        macros[f"wtl{name}"] = f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}"
    hits = base["reference_hit"].dropna().astype(bool)
    macros["baseHitCount"] = f"{hits.sum()}/{len(hits)}"
    macros["baseMeanCoverage"] = f2(base["reference_coverage"].mean())
    macros["baseRefusals"] = str(int(base["no_answer"].sum()))
    macros["baseMedianLatency"] = f"{base['latency_s'].median():.1f}"
    macros["baseMedianContextChars"] = f"{base['context_chars'].median():,.0f}".replace(",", "\\,")
    macros["nSignificant"] = str(int((cmp["p_holm"] < 0.05).sum()))
    return macros


def fig_comparison(df: pd.DataFrame, base: pd.DataFrame, cmp: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    y = np.arange(len(METRIC_NAMES))[::-1]
    for off, key, frame in ((0.18, "sb", df), (-0.18, "sg", base)):
        means, lows, highs = [], [], []
        for m in METRIC_NAMES:
            v = frame[m].to_numpy(dtype=float)
            lo, hi = bootstrap_ci(v)
            means.append(np.nanmean(v))
            lows.append(lo)
            highs.append(hi)
        means = np.array(means)
        err = np.vstack([means - np.array(lows), np.array(highs) - means])
        ax.barh(y + off, means, xerr=err, height=0.34, color=SYSTEM_COLORS[key], alpha=0.85,
                capsize=2, label=SYSTEMS[key])
    ax.set_yticks(y, [LABELS[m] for m in METRIC_NAMES])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Mean score (95 % bootstrap CI)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower left", frameon=False, bbox_to_anchor=(0, 1.0), ncol=2)

    ax = axes[1]
    d = cmp["diff"].to_numpy()
    err = np.vstack([d - cmp["ci_low"].to_numpy(), cmp["ci_high"].to_numpy() - d])
    ax.errorbar(d, y, xerr=err, fmt="o", color="black", capsize=3, ms=4)
    ax.axvline(0, color="grey", lw=1, ls="--")
    ax.set_yticks(y, [""] * len(y))
    ax.set_xlabel("Paired difference, scatterbrain − GraphRAG")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, "comparison")


def fig_paired(df: pd.DataFrame, base: pd.DataFrame) -> None:
    merged = df[["id", "type_name", "answer_correctness"]].merge(
        base[["id", "answer_correctness"]], on="id", suffixes=("_sb", "_sg"))
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
    ax.scatter(merged["answer_correctness_sg"], merged["answer_correctness_sb"], s=20, alpha=0.85,
               c=[TYPE_COLORS[t] for t in merged["type_name"]], linewidths=0)
    for _, r in merged.iterrows():
        if abs(r["answer_correctness_sb"] - r["answer_correctness_sg"]) >= 0.4:
            ax.annotate(r["id"], (r["answer_correctness_sg"], r["answer_correctness_sb"]),
                        fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("Answer correctness, Legal GraphRAG")
    ax.set_ylabel("Answer correctness, scatterbrain")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    _save(fig, "paired_correctness")


# --- figures -----------------------------------------------------------------------------------


def _save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


def fig_overall(stats: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    y = np.arange(len(stats))[::-1]
    means = stats["mean"].to_numpy()
    err = np.vstack([means - stats["ci_low"].to_numpy(), stats["ci_high"].to_numpy() - means])
    ax.barh(y, means, xerr=err, color="#4C72B0", alpha=0.85, capsize=3, height=0.6)
    for yi, m, hi in zip(y, means, stats["ci_high"].to_numpy()):
        ax.text(hi + 0.02, yi, f"{m:.2f}", va="center", ha="left", fontsize=8)
    ax.set_yticks(y, [LABELS[m] for m in stats.index])
    ax.set_xlim(0, 1.12)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("Mean score (bars: 95 % bootstrap CI)")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, "overall")


def fig_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    data = [df[m].dropna().to_numpy() for m in METRIC_NAMES]
    ax.boxplot(data, widths=0.5, showmeans=True, showfliers=False, meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 4}, medianprops={"color": "#C44E52"})
    rng = np.random.default_rng(SEED)
    for i, (m, values) in enumerate(zip(METRIC_NAMES, data), 1):
        types = df.loc[df[m].notna(), "type_name"]
        ax.scatter(
            i + rng.uniform(-0.15, 0.15, len(values)), values, s=9, alpha=0.75,
            c=[TYPE_COLORS[t] for t in types], linewidths=0, zorder=3,
        )
    ax.set_xticks(range(1, len(METRIC_NAMES) + 1), [LABELS[m].replace(" ", "\n") for m in METRIC_NAMES])
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)
    handles = [plt.Line2D([], [], ls="", marker="o", color=c, label=t) for t, c in TYPE_COLORS.items()]
    ax.legend(handles=handles, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False, handletextpad=0.2, columnspacing=0.8)
    _save(fig, "distribution")


def fig_by_type(df: pd.DataFrame) -> None:
    means = df.groupby("type")[METRIC_NAMES].mean()
    counts = df.groupby("type").size()
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    im = ax.imshow(means.to_numpy(), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(means.shape[0]):
        for j in range(means.shape[1]):
            v = means.iat[i, j]
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(METRIC_NAMES)), [LABELS[m].replace(" ", "\n") for m in METRIC_NAMES])
    ax.set_yticks(range(len(means)), [f"{QUESTION_TYPES[t]} (n={counts[t]})" for t in means.index])
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Mean score")
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, "by_type")


def fig_heatmap(df: pd.DataFrame) -> None:
    ordered = df.sort_values(["type", "id"])
    values = ordered[METRIC_NAMES].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(4.2, 0.17 * len(ordered) + 0.9))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#BBBBBB")
    im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    labels = [f"{i}{' †' if r else ''}" for i, r in zip(ordered["id"], ordered["no_answer"])]
    ax.set_yticks(range(len(ordered)), labels, fontsize=6.5)
    ax.set_xticks(range(len(METRIC_NAMES)), [LABELS[m].replace(" ", "\n") for m in METRIC_NAMES], fontsize=7)
    ax.xaxis.tick_top()
    boundaries = np.flatnonzero(np.diff(ordered["type"].to_numpy())) + 0.5
    for b in boundaries:
        ax.axhline(b, color="white", lw=1.5)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, label="Score")
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, "heatmap")


def fig_retrieval_vs_generation(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.7), sharey=True)
    pairs = [("context_recall", "answer_correctness"), ("context_precision", "faithfulness")]
    rng = np.random.default_rng(SEED)
    for ax, (x, y) in zip(axes, pairs):
        sub = df.dropna(subset=[x, y])
        jx = rng.uniform(-0.015, 0.015, len(sub))
        jy = rng.uniform(-0.015, 0.015, len(sub))
        ax.scatter(sub[x] + jx, sub[y] + jy, s=18, alpha=0.8, c=[TYPE_COLORS[t] for t in sub["type_name"]], linewidths=0)
        rho = sub[[x, y]].corr(method="spearman").iloc[0, 1]
        ax.set_title(f"Spearman ρ = {rho:.2f}")
        ax.set_xlabel(LABELS[x])
        ax.set_ylabel(LABELS[y])
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
    handles = [plt.Line2D([], [], ls="", marker="o", color=c, label=t) for t, c in TYPE_COLORS.items()]
    fig.legend(handles=handles, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    _save(fig, "retrieval_vs_generation")


def fig_correlation(corr: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    im = ax.imshow(np.ma.masked_array(corr.to_numpy(), mask), cmap="coolwarm", vmin=-1, vmax=1)
    for i in range(len(corr)):
        for j in range(i + 1):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    names = [SHORT[m].replace("\\ ", " ") for m in corr.index]
    ax.set_xticks(range(len(corr)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(corr)), names)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman ρ")
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, "correlation")


def fig_coverage(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5))
    cov = df["reference_coverage"].dropna()
    axes[0].hist(cov, bins=np.linspace(0, 1, 11), color="#55A868", edgecolor="white")
    axes[0].axvline(HIT_THRESHOLD, color="black", ls="--", lw=1)
    axes[0].set_xlabel("Gold-passage word coverage")
    axes[0].set_ylabel("Questions")
    sub = df.dropna(subset=["reference_coverage", "context_recall"])
    axes[1].scatter(sub["reference_coverage"], sub["context_recall"], s=18, alpha=0.8, c=[TYPE_COLORS[t] for t in sub["type_name"]], linewidths=0)
    rho = sub[["reference_coverage", "context_recall"]].corr(method="spearman").iloc[0, 1]
    axes[1].set_title(f"Spearman ρ = {rho:.2f}")
    axes[1].set_xlabel("Gold-passage word coverage")
    axes[1].set_ylabel("Context recall (judge)")
    for ax in axes:
        ax.grid(alpha=0.3)
    _save(fig, "coverage")


def fig_latency(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.4))
    axes[0].hist(df["latency_s"], bins=12, color="#8172B2", edgecolor="white")
    axes[0].axvline(df["latency_s"].median(), color="black", ls="--", lw=1)
    axes[0].set_xlabel("Answer latency (s)")
    axes[0].set_ylabel("Questions")
    axes[1].scatter(df["answer_words"], df["latency_s"], s=16, c=[TYPE_COLORS[t] for t in df["type_name"]], linewidths=0)
    axes[1].set_xlabel("Answer length (words)")
    axes[1].set_ylabel("Answer latency (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
    _save(fig, "latency")


# --- entry point ------------------------------------------------------------------------------


def build_all(questions: Sequence[Question]) -> None:
    df = load_frame(questions)
    if df.empty:
        raise SystemExit("No scored questions yet: run `python -m report score` first.")
    config = next((a.get("config") for a in read_jsonl(ANSWERS) if a.get("config")), {}) or {}
    stats = describe(df)
    corr = df[METRIC_NAMES].corr(method="spearman")

    df.to_csv(RESULTS / "scores.csv", index=False)
    (RESULTS / "summary.json").write_text(
        json.dumps(
            {
                "n_questions": len(df),
                "app_config": config,
                "metrics": stats.round(4).reset_index().to_dict(orient="records"),
                "by_type": df.groupby("type_name")[METRIC_NAMES].mean().round(4).to_dict(orient="index"),
            },
            indent=2,
        )
    )

    table_overall(stats)
    table_by_type(df)
    table_correlation(corr)
    table_system(df, config)
    table_per_question(df)
    table_worst(df)
    macros = write_macros(df, stats, corr, config)

    base = load_baseline()
    if base is not None:
        cmp = compare(df, base)
        table_comparison(cmp)
        macros.update(comparison_macros(df, base, cmp))
        fig_comparison(df, base, cmp)
        fig_paired(df, base)
        cmp.round(4).to_csv(RESULTS / "comparison.csv")
    _write_macros(macros)

    fig_overall(stats)
    fig_distribution(df)
    fig_by_type(df)
    fig_heatmap(df)
    fig_retrieval_vs_generation(df)
    fig_correlation(corr)
    fig_coverage(df)
    fig_latency(df)
    print(f"Wrote {len(list(FIGURES.glob('*.pdf')))} figures and {len(list(TABLES.glob('*.tex')))} tables to {PAPER}")
