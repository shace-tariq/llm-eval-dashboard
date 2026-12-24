"""Turn stored outputs into comparable rows. The CLI, the release gate and the dashboard all read these."""
from __future__ import annotations

from statistics import median

from .metrics import Scores, mean, score, wilson
from .schema import Output, Question
from .store import Store


def setup_names(runs: list[dict]) -> dict[str, tuple[str, str]]:
    """Each run in plain words: its model, then what it was given. Runs that would read the same get part of their id."""
    names = {}
    for run in runs:
        c = run["config"]
        k, prompt = c.get("top_k"), c.get("prompt") or "default"
        extra = [k and f"{k} passage" + "s" * (k != 1), prompt != "default" and f"{prompt} prompt",
                 c.get("rerank") is False and "no reranker", c.get("effort") and f"{c['effort']} effort"]
        model = c.get("model", "").split("/")[-1].removesuffix("-Instruct") or run["name"]
        names[run["run_id"]] = (model, ", ".join(x for x in extra if x))
    taken = list(names.values())
    return {rid: (m, f"{x} ({rid.split('-')[-2][:4]})".strip() if taken.count((m, x)) > 1 else x)
            for rid, (m, x) in names.items()}


def run_detail(store: Store, run: dict) -> list[tuple[Question, Output, Scores]]:
    """Every answered question in a run, in test-set order. Failed calls are left out."""
    outs = store.outputs(run["run_id"])
    return [(q, outs[q.id], score(q, outs[q.id])) for q in store.questions(run["test_set"])
            if q.id in outs and not outs[q.id].error]


def summarize(store: Store, run: dict, judge: str | None = None) -> dict:
    outs, n_questions = store.outputs(run["run_id"]), len(store.questions(run["test_set"]))
    rows = run_detail(store, run)
    n, passed = len(rows), sum(s.passed for *_, s in rows)
    lat = [o.latency_s for _, o, _ in rows if o.latency_s is not None]

    def avg(field):
        return mean(getattr(s, field) for *_, s in rows)

    out = {
        "run_id": run["run_id"], "name": run["name"], "model": run["config"].get("model", ""),
        "top_k": run["config"].get("top_k"), "answered": n, "questions": n_questions,
        "errors": sum(bool(o.error) for o in outs.values()),
        "passed": passed, "pass_rate": passed / n if n else None, "ci": wilson(passed, n),
        "facts": avg("facts"), "citation": avg("citation"), "citation_precision": avg("citation_precision"),
        "retrieval": avg("retrieval"), "mrr": avg("reciprocal_rank"), "exact": avg("exact"),
        "refused_right": avg("refused_right"), "wrongly_refused": avg("wrongly_refused"),
        "lost_answer": avg("lost_answer"),
        "cost_per_1k": 1000 * sum(o.cost_usd for _, o, _ in rows) / n if n else None,
        "latency_s": median(lat) if lat else None,
    }
    if judge:
        v = store.judgements(run["run_id"], judge)
        judged = [v[q.id] for q, *_ in rows if q.id in v]
        out["judged"] = len(judged)
        out["judge_correct"] = mean(x["correct"] for x in judged)
        out["judge_faithful"] = mean(x["faithful"] for x in judged)
    return out


def leaderboard(store: Store, test_set: str, judge: str | None = None) -> list[dict]:
    """Best first; ties go to the cheaper, then the faster config. Unfinished runs come last: a pass rate over
    only some of the questions cannot be compared with the others."""
    rows = [summarize(store, r, judge) for r in store.runs(test_set)]
    return sorted(rows, key=lambda r: (r["answered"] < r["questions"], -(r["pass_rate"] or 0), r["cost_per_1k"] or 0, r["latency_s"] or 0))


def passes(store: Store, run: dict) -> dict[str, bool]:
    return {q.id: s.passed for q, _, s in run_detail(store, run)}


def test_sets(store: Store) -> list[str]:
    """Newest first."""
    return list(dict.fromkeys(r["test_set"] for r in reversed(store.runs())))
