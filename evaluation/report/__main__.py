"""CLI: python -m evaluation.report {answer,score,figures,all} [--limit N]."""

from __future__ import annotations

import argparse

from . import protocol


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation.report", description=__doc__)
    parser.add_argument("step", choices=["answer", "score", "figures", "all"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N remaining questions")
    parser.add_argument("--app-url", default=protocol.APP_URL)
    args = parser.parse_args()

    questions = protocol.load_dataset()
    if args.step in ("answer", "all"):
        protocol.answer_all(questions, app_url=args.app_url, limit=args.limit)
    if args.step in ("score", "all"):
        protocol.score_all(questions, limit=args.limit)
    if args.step in ("figures", "all"):
        from . import analysis

        analysis.build_all(questions)


if __name__ == "__main__":
    main()
