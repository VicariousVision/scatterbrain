#!/usr/bin/env bash
# Full RAGAS run for the report: answers, scores, then figures and tables.
# Needs the backend (./start.command, or cd backend && .venv/bin/uvicorn main:app)
# and Ollama. Resumable: re-run it to continue after an interruption.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p evaluation/report/results
backend/.venv/bin/python -m evaluation.report all 2>&1 | tee -a evaluation/report/results/run.log
echo "Done. Press Enter to close."; read -r _
