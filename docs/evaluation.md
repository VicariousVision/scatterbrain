# Evaluation (`evaluation/`)

Two questions are answered here. Is the answer right (RAGAS)? Is retrieval finding the right chunks (similarity report)? Both read the same data: the question, the answer, and the `evaluation` field the backend adds to `POST /chat/query` when `INCLUDE_EVAL_DATA=true`.

```text
evaluation/
├── dataset.py          questions, cached answers, JSONL helpers
├── runner.py           asks the running backend, caches answers
├── ragas_scoring.py    RAGAS metrics with a Gemini judge
├── retrieval_report.py tables and graphs from per-chunk similarity data
├── __main__.py         command line
├── data/               ragas_dataset_small.jsonl (10), ragas_dataset.jsonl (full)
├── notebooks/          thin wrappers around the modules above
└── tests/
```

## Run

Install `backend/requirements-eval.txt` into `backend/.venv`, start the backend (`cd backend; uvicorn main:app`), then from the repository root:

```powershell
python -m evaluation ask    --dataset small --limit 3   # ask and cache answers
python -m evaluation score  --dataset small --limit 3   # ask (cached), then RAGAS
python -m evaluation report --dataset small             # similarity tables and graphs
```

- Answers are cached in `evaluation/data/<dataset>_answered.jsonl`, rewritten after every question. Delete it to ask again. It is git-ignored.
- `score` prints the per-question and per-type scores and writes a CSV to `evaluation/results/`. The judge is Gemini (`GEMINI_API_KEY` in `.env`), so questions, answers and chunk text are sent to Google.
- `report` writes two PNG graphs to `evaluation/results/`. `--responses file.json ...` reads saved `/chat/query` responses instead of the cache.

## Dataset format

One JSON object per line: `id`, `type`, `user_input`, `reference` (the correct answer), and optionally `reference_contexts` and `source_sections`.

## Notebooks

`notebooks/ragas.ipynb` and `notebooks/retrieval_quality.ipynb` call the same modules for interactive use. `ragas_tutorial.ipynb` is a stand-alone FAISS and OpenAI RAGAS walk-through that does not use this project's code.
