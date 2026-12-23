"""Hand labels, and how well a judge agrees with them. Labels live in labels/labels.jsonl, in git."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .env import ROOT
from .judge import needs_judge
from .metrics import mean, score
from .schema import Output
from .store import Store

LABELS = ROOT / "labels/labels.jsonl"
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
    """
    pools, seen = {True: [], False: []}, set()
    for r in store.runs():
        outs = store.outputs(r["run_id"])
        for q in store.questions(r["test_set"]):
            o = outs.get(q.id)
            if o and needs_judge(o) and (q.id, answer_sha(o)) not in seen:
                seen.add((q.id, answer_sha(o)))
                pools[score(q, o).passed].append((r["run_id"], q.id))
    rng = random.Random(0)
    for pool in pools.values():
        rng.shuffle(pool)
        count: dict[str, int] = {}
        order = {}
        for item in pool:  # first answer to every question before a second answer to any
            order[item] = count[item[1]] = count.get(item[1], 0) + 1
        pool.sort(key=order.get)
    fails = pools[False][:max(n // 2, n - len(pools[True]))]
    return sorted(fails + pools[True][:n - len(fails)])


def agreement(store: Store, judge: str, labeler: str, path: Path = LABELS) -> dict:
    """Agreement and Cohen's kappa per verdict. Kappa removes the agreement expected by luck."""
    pairs = {"correct": [], "faithful": []}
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
    out = {"judge": judge, "labeler": labeler, "n": len(pairs["correct"]), "misses": misses}
    for k, ps in pairs.items():
        agree = mean(a == b for a, b in ps)
        kappa = None
        if ps:
            pa, pb = mean(a for a, _ in ps), mean(b for _, b in ps)
            chance = pa * pb + (1 - pa) * (1 - pb)
            kappa = (agree - chance) / (1 - chance) if chance < 1 else None
        out[k] = {"agreement": agree, "kappa": kappa, "label_true": mean(a for a, _ in ps)}
    out["trusted"] = out["n"] >= SAMPLE and all(out[k]["agreement"] >= TARGET for k in pairs)
    return out
