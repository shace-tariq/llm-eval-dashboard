# llm-eval-dashboard

Runs several LLM configs over one test set, scores them, and compares them side by side. Portfolio project 3 of 5.
Scores project 1 (`../rag-chat-docs`) through its own code; project 5 uses it as its release check.

## Layout
- `evals/schema.py` – `Question` (same fields as project 1's `eval/questions.jsonl`) and `Output`; JSONL loaders
- `evals/config.py` – suite YAML (`configs/*.yaml`) → `Suite` / `RunConfig`; `run_key` hashes what can change answers
- `evals/llm.py` – model clients by name: `claude-*`, `gemini/*`, `groq/*`, else local Hugging Face; `PRICES`
- `evals/targets.py` – systems under test: `ragdocs` (project 1) or `package.module:function`
- `evals/runner.py` – resumable runs, retries only failures; `import_outputs`
- `evals/store.py` – SQLite: questions, runs, outputs, judgements. Metrics are computed on read, never stored
- `evals/metrics.py` – deterministic metrics, `outcome()` reasons, Wilson interval, exact McNemar test
- `evals/judge.py` – LLM judge (correct, faithful), live or Message Batches; `evals/labels.py` – labels and agreement
- `evals/quiz.py` – quiz checks for project 5; `evals/report.py` – rows for the CLI, the gate and the dashboard
- `app.py` – Streamlit dashboard; `results/demo.sqlite` – published results; `Dockerfile` + `DEPLOY.md`

## Commands
- `pip install -r requirements.txt` (dashboard, hosted models); `requirements-local.txt` (project 1 retrieval, local models)
- `pytest`
- `python -m evals run configs/local.yaml` / `judge` / `agreement` / `report` / `gate NAME` / `quiz FILE --pdfs DIR`
- `streamlit run app.py`

## Rules
- Do not change `Question` fields: project 1 and project 5 write them.
- A pass needs right facts AND right page (or a right refusal). Do not loosen it to raise scores.
- Adding a field to `RunConfig` changes every run key, so old runs no longer resume.
- Never present a judge's scores without its agreement with hand labels. Labels by anyone but a person must say so in `labeler`.
- With 25 questions, small gaps are noise: quote the paired test, not only the percentages.
- Never commit `.env` or keys.
