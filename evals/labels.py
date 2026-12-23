"""Can the judge be trusted? Two checks, and both files are in git:

- labels/planted.jsonl: answers written to be right or wrong in a known way. Quick, and rich in subtle errors.
- labels/labels.jsonl: a person's verdicts on real answers from the runs. Slower, but the real test.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .env import ROOT
from .judge import judge_name, judge_runs, needs_judge
from .metrics import OUTCOMES, mean, outcome, score
from .schema import Chunk, Output, Question, _load_jsonl
from .store import Store

LABELS = ROOT / "labels/labels.jsonl"
PLANTED = ROOT / "labels/planted.jsonl"
CHECKS = ROOT / "results/judge_checks.json"  # latest planted check per judge, shown in the dashboard
SAMPLE = 20
TARGET = 0.80  # the judge must agree with a person at least this often


class Label(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    question_id: str
    answer_sha: str  # a label counts only for the exact answer that was read
    labeler: str
    correct: bool
    faithful: bool
    note: str = ""


class Planted(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question_id: str
    answer: str
    correct: bool
    faithful: bool
    why: str
    contexts: list[Chunk]


def answer_sha(o: Output) -> str:
    return hashlib.sha256(o.answer.encode()).hexdigest()[:10]


def load_labels(path: Path = LABELS) -> list[Label]:
    if not path.exists():
        return []
    return [Label.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_label(label: Label, path: Path = LABELS) -> None:
    """Add a label, replacing this labeler's earlier one for the same answer."""
    key = (label.run_id, label.question_id, label.labeler)
    rows = [x for x in load_labels(path) if (x.run_id, x.question_id, x.labeler) != key] + [label]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x.model_dump(), ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")


def sample_items(store: Store, n: int = SAMPLE) -> list[tuple[str, str]]:
    """The answers to label: half that the metrics pass and half that they fail, spread over questions.

    A plain random sample would be mostly easy passes, and a judge that always says "correct" would look good.
    Among the failures, wrong facts come before wrong pages, because pages are not the judge's job.
    """
    pools, seen, right_facts = {True: [], False: []}, set(), {}
    for r in store.runs():
        outs = store.outputs(r["run_id"])
        for q in store.questions(r["test_set"]):
            o = outs.get(q.id)
            if o and needs_judge(o) and (q.id, answer_sha(o)) not in seen:
                seen.add((q.id, answer_sha(o)))
                s = score(q, o)
                pools[s.passed].append((r["run_id"], q.id))
                right_facts[(r["run_id"], q.id)] = outcome(s) in OUTCOMES[:2]
    rng = random.Random(0)
    for pool in pools.values():
        rng.shuffle(pool)
        count: dict[str, int] = {}
        order = {}
        for item in pool:  # first answer to every question before a second answer to any
            order[item] = count[item[1]] = count.get(item[1], 0) + 1
        pool.sort(key=lambda i: (right_facts[i], order[i]))
    fails = pools[False][:max(n // 2, n - len(pools[True]))]
    return sorted(fails + pools[True][:n - len(fails)])


def _compare(pairs: dict[str, list[tuple[bool, bool]]]) -> dict:
    """Agreement and Cohen's kappa per verdict. Kappa removes the agreement expected by luck."""
    out: dict = {"n": len(pairs["correct"])}
    for k, ps in pairs.items():
        agree, kappa = mean(a == b for a, b in ps), None
        if ps:
            pa, pb = mean(a for a, _ in ps), mean(b for _, b in ps)
            chance = pa * pb + (1 - pa) * (1 - pb)
            kappa = (agree - chance) / (1 - chance) if chance < 1 else None
        out[k] = {"agreement": agree, "kappa": kappa}
    return out


def check_planted(model: str, questions: list[Question], *, client=None, path: Path = PLANTED, log=print) -> dict:
    """Run the judge on the planted answers and compare with the known truth."""
    items = _load_jsonl(path, Planted, "id")
    by_id, store = {q.id: q for q in questions}, Store(":memory:")
    # Several planted answers may share a question, so each becomes its own question here.
    test_set = store.add_questions([by_id[p.question_id].model_copy(update={"id": p.id}) for p in items])
    store.add_run("planted", "planted", test_set, {})
    for p in items:
        store.save_output("planted", Output(question_id=p.id, answer=p.answer, contexts=p.contexts))
    judge_runs(store, model, client=client, log=log)
    got = store.judgements("planted", judge_name(model))
    judged = [p for p in items if p.id in got]
    out = _compare({k: [(getattr(p, k), bool(got[p.id][k])) for p in judged] for k in ("correct", "faithful")})
    out["misses"] = [{"id": p.id, "answer": p.answer, "why": p.why, "verdict": k, "truth": getattr(p, k),
                      "judge": bool(got[p.id][k]), "judge_reason": got[p.id]["reason"]}
                     for p in judged for k in ("correct", "faithful") if getattr(p, k) != bool(got[p.id][k])]
    out["total"] = len(items)
    out["trusted"] = len(judged) == len(items) and all(out[k]["agreement"] >= TARGET for k in ("correct", "faithful"))
    return out


def load_checks(path: Path = CHECKS) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_check(judge: str, result: dict, path: Path = CHECKS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**load_checks(path), judge: result}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def agreement(store: Store, judge: str, labeler: str, path: Path = LABELS) -> dict:
    """How often a judge gives the same verdict as a person on the same answer."""
    pairs: dict[str, list] = {"correct": [], "faithful": []}
    misses = []
    for x in load_labels(path):
        if x.labeler != labeler:
            continue
        o, v = store.outputs(x.run_id).get(x.question_id), store.judgements(x.run_id, judge).get(x.question_id)
        if o is None or v is None or answer_sha(o) != x.answer_sha:
            continue
        for k in pairs:
            pairs[k].append((getattr(x, k), bool(v[k])))
            if getattr(x, k) != bool(v[k]):
                misses.append({"run_id": x.run_id, "question_id": x.question_id, "verdict": k,
                               "label": getattr(x, k), "judge": bool(v[k]), "judge_reason": v["reason"]})
    out = {"judge": judge, "labeler": labeler, "misses": misses, **_compare(pairs)}
    out["trusted"] = out["n"] >= SAMPLE and all(out[k]["agreement"] >= TARGET for k in pairs)
    return out
