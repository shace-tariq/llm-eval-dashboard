"""Build the public dashboard: one HTML file with the results, fonts and script inside it.

Nothing runs on a server, so it opens as fast as the visitor's connection allows. `python -m evals site` writes
docs/index.html from web/index.html and the saved results.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

from .labels import TARGET, load_checks, load_labels
from .metrics import OUTCOMES, outcome
from .report import leaderboard, run_detail, setup_names, test_sets
from .store import Store

ROOT = Path(__file__).parents[1]
TEMPLATE, OUT = ROOT / "web" / "index.html", ROOT / "docs" / "index.html"


def site_data(store: Store) -> dict:
    """Everything the page shows, for the newest test set. Passages repeat a lot, so each is stored once."""
    sets = test_sets(store)
    if not sets:
        raise ValueError("no runs to publish yet; run a suite first")
    judge = next(iter(store.judges()), None)
    board = leaderboard(store, sets[0], judge)
    runs = {r["run_id"]: r for r in store.runs(sets[0])}
    names = setup_names([runs[b["run_id"]] for b in board])
    detail = {b["run_id"]: {q.id: (o, s) for q, o, s in run_detail(store, runs[b["run_id"]])} for b in board}
    # Easiest first, so the grid of answers reads from left to right.
    questions = sorted(store.questions(sets[0]), key=lambda q: -sum(q.id in d and d[q.id][1].passed for d in detail.values()))
    chunks: dict[tuple, int] = {}
    setups = []
    for b in board:
        verdicts = store.judgements(b["run_id"], judge) if judge else {}
        answers = []
        for q in questions:
            if q.id not in detail[b["run_id"]]:
                answers.append(None)
                continue
            o, s = detail[b["run_id"]][q.id]
            v = verdicts.get(q.id)
            answers.append({
                "o": OUTCOMES.index(outcome(s)), "a": o.answer,
                "raw": o.raw if o.raw and o.raw != o.answer else None,
                "judge": {"correct": bool(v["correct"]), "faithful": bool(v["faithful"]), "why": v["reason"]} if v else None,
                "from": [chunks.setdefault((c.source, c.page, c.text), len(chunks)) for c in o.contexts]})
        model, extra = names[b["run_id"]]
        keep = ("name", "passed", "answered", "pass_rate", "ci", "facts", "citation", "retrieval", "refused_right",
                "lost_answer", "judge_correct", "judge_faithful", "judged", "cost_per_1k", "latency_s")
        setups.append({"model": model, "extra": extra, "answers": answers, **{k: b.get(k) for k in keep}})
    return {
        "outcomes": OUTCOMES,
        "questions": [{"id": q.id, "q": q.question, "a": q.expected_answer, "source": q.source, "page": q.page} for q in questions],
        "passages": [{"source": s, "page": p, "text": t} for s, p, t in chunks],
        "setups": setups,
        "judge": {"bar": TARGET, "person": bool(load_labels()), "checks": [{"name": k, **v} for k, v in load_checks().items()]},
    }


def build(store: Store, out: Path = OUT) -> Path:
    data = site_data(store)
    best, worst = data["setups"][0], data["setups"][-1]
    n_q, n_s = len(data["questions"]), len(data["setups"])
    graded = sum(a is not None for s in data["setups"] for a in s["answers"])
    blocked = sum(a is not None and a["o"] == 2 for s in data["setups"] for a in s["answers"])
    fill = {
        "BEST": f"{best['pass_rate']:.0%}", "WORST": f"{worst['pass_rate']:.0%}", "SETUPS": str(n_s), "QUESTIONS": str(n_q),
        "GRADED": str(graded), "BLOCKED": str(blocked),
        "BEST_NAME": ", ".join(filter(None, (best["model"], best["extra"]))),
    }
    page = TEMPLATE.read_text(encoding="utf-8")
    for key, value in fill.items():
        page = page.replace("{{" + key + "}}", html.escape(value))
    for font in ("display", "text"):
        raw = (TEMPLATE.parent / f"red-hat-{font}-latin-wght-normal.woff2").read_bytes()
        page = page.replace("{{FONT_" + font.upper() + "}}", base64.b64encode(raw).decode())
    # Escaping "<" keeps a model's answer from ever closing the script tag.
    page = page.replace("{{DATA}}", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c"))
    out.parent.mkdir(exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
