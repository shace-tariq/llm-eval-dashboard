# Deploying the dashboard

## The public page (recommended)

`docs/` is a finished static site. Any static host serves it, with no build step, server or secrets.

- **Vercel:** at vercel.com choose Add New, then Project, import this repository and press Deploy. `vercel.json` already points at `docs/`.
- **GitHub Pages:** in the repository's Settings, under Pages, pick "Deploy from a branch", `main` and `/docs`.

After new runs, run `python -m evals site`, commit `docs/index.html` and push; the host updates by itself.

## The Streamlit dashboard

The public site only shows saved results. It needs no API key, no GPU and no model, and visitors cannot spend
your money. New evaluations run on your own machine.

## 1. Choose what to publish

```powershell
copy data\evals.sqlite results\demo.sqlite     # publish your latest runs
git commit -am "Update published results"
```

The app shows `results/demo.sqlite` whenever `data/evals.sqlite` is missing, which is the case on a fresh deploy.
The file contains the test questions, the answers and the source text the models saw, so publish only documents
you are happy to make public. The sample handbook is fictional.

## Option A: Streamlit Community Cloud (free)

1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **Create app**.
3. Pick the repo, branch `main`, main file `app.py`, and deploy. No secrets are needed.

Free apps sleep when nobody visits for a while; the next visitor wakes it with one click.

## Option B: Hugging Face Space (Docker, needs a PRO account)

As of December 2026, Hugging Face lets free accounts create Static Spaces, but
[creating a Docker Space needs a paid plan](https://huggingface.co/docs/hub/en/spaces-overview).

1. Create a Space with SDK **Docker** and hardware *CPU basic*.
2. Put this block at the very top of the Space's `README.md`:
   ```yaml
   ---
   title: LLM eval dashboard
   emoji: 📊
   colorFrom: blue
   colorTo: gray
   sdk: docker
   app_port: 7860
   ---
   ```
3. `git remote add space https://huggingface.co/spaces/<you>/<name>` and `git push space main`.

## Option C: any Docker host

```powershell
docker build -t llm-eval-dashboard .
docker run -p 7860:7860 llm-eval-dashboard      # http://localhost:7860
```

## Keys

Only `python -m evals run` and `python -m evals judge` use keys, from `.env` on your machine. `.env` is ignored by
git and by the Docker build. Leave `EVALS_LABELLER` unset on a public site, or visitors could submit labels.
