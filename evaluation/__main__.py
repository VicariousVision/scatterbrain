"""Command line for the evaluation pipeline. Run from the repo root.

    python -m evaluation ask    --dataset small --limit 3
    python -m evaluation score  --dataset small --limit 3
    python -m evaluation report --dataset small

``ask`` needs the backend running (``cd backend; uvicorn main:app``).
Answers are cached in ``<dataset>_answered.jsonl``; delete it to ask again.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from evaluation import dataset as ds
from evaluation import runner

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _add_common(parser: argparse.ArgumentParser, with_backend: bool = True) -> None:
    parser.add_argument("--dataset", default="small",
                        help="'small', 'full' or a path to a .jsonl file (default: small)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    if with_backend:
        parser.add_argument("--backend-url", default=runner.DEFAULT_BACKEND_URL)


def _answers(args):
    path = ds.resolve_dataset(args.dataset)
    questions = ds.load_questions(path, args.limit)
    return runner.collect_answers(
        questions,
        ds.cache_path_for(path),
        backend_url=args.backend_url,
        on_answer=lambda a: print(f"{a.question.id}: {len(a.retrieved_contexts)} chunks"),
    )


def cmd_ask(args) -> None:
    answers = _answers(args)
    print(f"{len(answers)} answered; cache: {ds.cache_path_for(ds.resolve_dataset(args.dataset))}")


def cmd_score(args) -> None:
    from evaluation import ragas_scoring

    from evaluation import ragas_plots

    judge = ragas_scoring.build_judge(args.judge, args.judge_model)
    print(f"Judge: {judge.provider} / {judge.model}")
    df = ragas_scoring.score(_answers(args), judge)
    print(df[["id", "type_name", *ragas_scoring.METRIC_NAMES, "source_hit"]].round(3).to_string(index=False))
    print("\nMean by question type:")
    print(ragas_scoring.mean_by_type(df).round(3).to_string())
    print("\nOverall mean:")
    print(df[ragas_scoring.METRIC_NAMES].mean().round(3).to_string())
    run_dir = RESULTS_DIR / f"ragas-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True)
    df.to_csv(run_dir / "scores.csv", index=False)
    for name, plot in ragas_plots.ALL_PLOTS.items():
        plot(df).savefig(run_dir / f"{name}.png", dpi=150)
    print(f"\nSaved scores.csv and graphs in {run_dir}")


def cmd_report(args) -> None:
    from evaluation import retrieval_report as rr

    if args.responses:
        responses = rr.load_responses(p.read_text(encoding="utf-8") for p in map(Path, args.responses))
    else:
        cache = ds.cache_path_for(ds.resolve_dataset(args.dataset))
        if not cache.exists():
            raise SystemExit(f"No cached answers at {cache}. Run `python -m evaluation ask` first.")
        responses = rr.responses_from_answers(
            ds.AnsweredQuestion.from_json(r) for r in ds.read_jsonl(cache)
        )
    chunk_rows, resp_rows = rr.extract(responses)
    per_response, per_type = rr.summarize(chunk_rows, resp_rows)
    print(per_response.to_string(index=False))
    print()
    print(per_type.to_string())
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    rr.plot_similarity_by_type(chunk_rows).savefig(RESULTS_DIR / f"similarity-by-type-{stamp}.png", dpi=150)
    rr.plot_answer_vs_citations(chunk_rows, resp_rows).savefig(RESULTS_DIR / f"answer-vs-citations-{stamp}.png", dpi=150)
    print(f"\nSaved graphs in {RESULTS_DIR}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask the backend each question and cache the answers")
    _add_common(ask)
    ask.set_defaults(func=cmd_ask)

    score = sub.add_parser("score", help="ask (cached), then score with RAGAS")
    _add_common(score)
    score.add_argument("--judge", default="ollama", choices=["ollama", "gemini"],
                       help="who grades the answers (default: local ollama)")
    score.add_argument("--judge-model", default=None,
                       help="default: JUDGE_MODEL from .env, else qwen2.5:7b / gemini-3.5-flash-lite")
    score.set_defaults(func=cmd_score)

    report = sub.add_parser("report", help="similarity tables and graphs from cached answers")
    _add_common(report, with_backend=False)
    report.add_argument("--responses", nargs="*",
                        help="saved /chat/query JSON files to use instead of the cache")
    report.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
