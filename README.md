# LLM eval dashboard

Run several models, prompts and retrieval settings over one test set, and see which wins, by how much, and why.
Its first job is scoring my [chat-with-your-documents app](https://github.com/shace-tariq/PageCite).

Live: [llm-eval-dashboard-o5kj.vercel.app](https://llm-eval-dashboard-o5kj.vercel.app/)  
Repo: [github.com/shace-tariq/llm-eval-dashboard](https://github.com/shace-tariq/llm-eval-dashboard)

![Leaderboard](docs/leaderboard.png)

## What I found

Nine setups of the document app on 25 questions (20 with an answer in the handbook, 5 without). All of them ran
free on a 4-core CPU with small open models. A pass needs the right facts **and** the right page cited, or a
refusal when the handbook has no answer.

| Setup | Passed | 95% range | Median seconds |
|---|---|---|---|
| Qwen 3B, top-3 | **84%** | 65–94% | 5.8 |
| Qwen 3B, top-3, copy-the-tag prompt | **84%** | 65–94% | 6.6 |
| Qwen 1.5B, top-3, copy-the-tag prompt | 60% | 41–77% | 2.9 |
| Qwen 1.5B, top-1 | 52% | 33–70% | 2.9 |
| Qwen 1.5B, top-1, no reranker | 52% | 33–70% | 2.2 |
| Qwen 1.5B, top-3 | 28% | 14–48% | 3.3 |
| Qwen 1.5B, top-5 | 28% | 14–48% | 3.5 |
| Qwen 1.5B, top-3, brief prompt | 20% | 9–39% | 2.8 |
| Qwen 0.5B, top-5 | 20% | 9–39% | 1.0 |

1. **The small model mostly knew the answers. It failed at citing them.** Qwen 1.5B with top-3 passed only 7 of 25,
   but in 16 of the 18 failures its raw answer contained the expected facts (by keyword). It had then named the file
   wrongly (`Northwind_Handbook.pdf` for `northwind_handbook.pdf`), written `[Source 1, p. 2]`, or left the citation
   out, so the app's citation check replaced the answer with a refusal. Scoring only the final answer would hide this.
2. **A prompt written for that failure doubled the pass rate, from 28% to 60%.** It asks the model to copy the
   source's tag character for character. It won 9 questions and lost 1 (p = 0.02). The 3B model did not need it: 84% either way.
3. **Model size mattered most.** With the same prompt and top-3, 3B beat 1.5B on 14 questions and lost none (p = 0.0001).
4. **More context did not help the 1.5B model.** Top-1 passed 52% against 28% for top-3 and top-5. That is 7 wins to
   1 loss, p = 0.07: suggestive, not proven, on 25 questions.
5. **The best setup still cites the wrong page sometimes.** Three of the 3B model's four failures had the right facts
   and a real page that was not where the fact is. The app only checks that a cited page was *shown* to the model.
   Checking that the page supports the claim is the next thing to fix there.

**Limits.** The test set is small and about one fictional handbook, and each page is one chunk, so search is easy
(the right page was found 95 to 100% of the time). I wrote the copy-the-tag prompt after seeing failures on these same
questions, so its gain needs confirming on new ones. No hosted model has been run yet; the Claude, Gemini and
Groq suites are ready but need a key.

### Can the judge be trusted?

The metrics above are plain code. For what code cannot see, such as a right number with a made-up sentence next to
it, there is an LLM judge, and a judge is a model that can be wrong too. So `check-judge` first runs it on 16
answers I wrote with known errors: a wrong unit, a missing deadline, a true answer plus an invented rule, and so on.

| Judge | "Correct" verdict right | "Faithful" verdict right |
|---|---|---|
| Qwen 3B, first version of the instructions | 81% (kappa 0.61) | 88% (kappa 0.75) |
| Qwen 3B, must first name the fact it compared | **88%** (kappa 0.73) | **100%** (kappa 1.00) |

The first version copied the example text "one short sentence" as its reason, so it was not reasoning at all.
Asking for a specific sentence first fixed that. The bar is 80%, and 16 answers is a small check.

On the 76 real answers the judge and the keyword check disagreed about correctness once, and the judge was right: the
model had written "37. 5 hours", which the strict keyword match rejects.

**Still open:** the same comparison against 20 hand labels on real answers. Until that is done, treat the judge's
columns in the dashboard as provisional. The pass rates above do not use the judge.

## How it works

```mermaid
flowchart LR
  T[questions.jsonl] --> R[runner]
  C[suite.yaml<br/>model, prompt, top-k] --> R
  R --> A[system under test<br/>project 1, or your function]
  A --> R
  R --> DB[(SQLite<br/>raw answers)]
  I[answers from<br/>another system] --> DB
  DB --> M[metrics in code<br/>facts, page, search, refusals]
  DB --> J[LLM judge<br/>correct? faithful?]
  L[planted errors<br/>+ hand labels] -->|agrees 80%+?| J
  M --> D[dashboard, report,<br/>release gate]
  J --> D
```

- **Raw answers are stored, scores are not.** Improving a metric re-scores every old run without calling a model.
- **Runs resume.** Answers are saved one by one, and the same command retries only what failed. Changing a config or
  the test set starts a new run, so results never mix.
- **Fair comparisons.** Each score has a 95% range, and two setups are compared on the questions where they differ
  (exact McNemar test), because all of them saw the same questions.
- **Every failure has a reason:** wrong facts, right facts with the wrong page, right facts blocked by the citation
  check, or answering when it should refuse.

## Setup

```powershell
git clone https://github.com/shace-tariq/llm-eval-dashboard
cd llm-eval-dashboard
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt          # the dashboard
streamlit run app.py                     # opens with the results above
```

To run evaluations, also install `requirements-local.txt` and clone
[PageCite](https://github.com/shace-tariq/PageCite) next to this folder as `rag-chat-docs` (or set `RAG_PROJECT_DIR`). For hosted models, `copy .env.example .env` and add a key.

| Model name starts with | Provider | Key |
|---|---|---|
| `gemini/` | Google Gemini, free tier | `GEMINI_API_KEY` |
| `groq/` | Groq, free tier | `GROQ_API_KEY` |
| `claude-` | Anthropic | `ANTHROPIC_API_KEY` |
| anything else | Hugging Face model on your CPU | none |

## Use

```powershell
python -m evals run configs\free_tier.yaml          # or local.yaml, claude.yaml; --limit 3 for a quick try
python -m evals report                              # leaderboard in the terminal
python -m evals check-judge --model claude-sonnet-5-5   # test the judge first
python -m evals judge --model claude-sonnet-5-5     # add --batch for half price
python -m evals gate haiku-k5 --min-pass 0.8        # exit code 1 if below, for releases and CI
```

**Score your own system.** Either point a config at a Python function (`target: my_app.eval:answer`, see
[examples/echo_target.py](examples/echo_target.py)), or save answers as JSONL and import them:

```powershell
python -m evals import answers.jsonl --questions questions\handbook.jsonl --name my-app
```

Only `question_id` and `answer` are required; add `citations`, `contexts` and `refused` to get those metrics. The
fields are in [evals/schema.py](evals/schema.py).

**Check generated quizzes** against their PDFs (is the quote really on that page, are the options distinct):
`python -m evals quiz quizzes.jsonl --pdfs folder`.

**Label answers by hand:** set `EVALS_LABELLER=yourname` in `.env`, open the dashboard's *Judge check* tab, then run
`python -m evals agreement`.

## Tests

`pytest` runs 59 offline tests in a few seconds, with no key and no model. The Claude, Gemini and Groq clients are tested with
stand-ins only.

## Deploy

There are two dashboards over the same results, and neither needs a key:

- **The public page**, `docs/index.html`: one static file with the results inside, so it opens in about a second even on
  a slow phone connection. `python -m evals site` rebuilds it from `results/demo.sqlite` and the template in `web/`.
- **The working dashboard**, `app.py` ([Streamlit](https://4mr2anelziipmu3whqkycx.streamlit.app/)): reads your own runs, and is where answers are labelled by hand.

See [DEPLOY.md](DEPLOY.md).

## What I learned

- Look at raw model output before blaming the model. The biggest problem was between the model and the app.
- A pass rate without a range invites over-reading. Several gaps that looked large here could be chance.
- A judge has to earn trust. One that always says "correct" agrees with most labels, so test it on planted errors.
