# Evaluation (`evaluation/`)

Two questions are answered here. Is the answer right (RAGAS)? Is retrieval finding the right chunks (similarity report)? Both read the same data: the question, the answer, and the `evaluation` field the backend adds to `POST /chat/query` when `INCLUDE_EVAL_DATA=true`.

```text
evaluation/
├── dataset.py          questions, cached answers, JSONL helpers
├── runner.py           asks the running backend, caches answers
├── ragas_scoring.py    RAGAS metrics; Ollama (default) or Gemini judge
├── ragas_plots.py      graphs for a RAGAS score table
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
- `score` prints per-question and per-type scores, and writes `scores.csv` plus six graphs to `evaluation/results/ragas-<time>/`. The default judge is local Ollama `qwen2.5:7b` (`ollama pull qwen2.5:7b`). `--judge gemini` uses Gemini instead (`GEMINI_API_KEY` in `.env`); questions, answers and chunk text are then sent to Google. `JUDGE_MODEL` in `.env` or `--judge-model` picks another model.
- `source_hit` is a judge-free check: did any retrieved chunk come from a clause named in the question's `source_sections`?
- The judge should differ from the answering model (`gemma4:e4b-mlx`); a model grading itself tends to score too kindly.
- `report` writes two PNG graphs to `evaluation/results/`. `--responses file.json ...` reads saved `/chat/query` responses instead of the cache.

## Dataset format

One JSON object per line: `id`, `type`, `user_input`, `reference` (the correct answer), and optionally `reference_contexts` and `source_sections`.

## Notebooks

`notebooks/ragas.ipynb` is the full RAGAS run with tables and graphs: settings, backend check, answers, scores, six graphs, the three worst answers, and saved results. `notebooks/retrieval_quality.ipynb` plots the backend's own similarity data. Both call the modules above. `ragas_tutorial.ipynb` is a stand-alone FAISS and OpenAI RAGAS walk-through that does not use this project's code.
