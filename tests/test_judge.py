import json
from types import SimpleNamespace

import pytest

from evals import judge, labels
from evals.schema import Output, Question
from evals.store import Store

Q1 = Question(id="q1", question="Leave?", expected_answer="27 days", source="h.pdf", page=3, keywords=["27"])
Q2 = Question(id="q2", question="CEO?", expected_answer="I can't find that in the documents.", answerable=False)
Q3 = Question(id="q3", question="Hours?", expected_answer="37.5", source="h.pdf", page=2, keywords=["37.5"])


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.sqlite")
    ts = s.add_questions([Q1, Q2, Q3])
    s.add_run("r", "r", ts, {})
    s.save_output("r", Output(question_id="q1", answer="27 days", contexts=[{"source": "h.pdf", "page": 3, "text": "27 days"}]))
    s.save_output("r", Output(question_id="q2", answer="Jane"))
    s.save_output("r", Output(question_id="q3", answer=judge.is_refusal.__globals__["REFUSAL"], refused=True))
    return s


def reply(text, stop="end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=1000, output_tokens=100))


def client(text, seen=None, stop="end_turn"):
    def create(**kw):
        if seen is not None:
            seen.append(kw)
        return reply(text, stop)
    return SimpleNamespace(messages=SimpleNamespace(create=create))


YES = json.dumps({"reason": "ok", "correct": True, "faithful": True})


def test_judges_only_real_answers_and_resumes(store):
    seen = []
    assert judge.judge_runs(store, "claude-sonnet-5-5", client=client(YES, seen), log=lambda *_: 0) == 0
    assert len(seen) == 2  # the refusal is scored in code
    v = store.judgements("r", judge.judge_name("claude-sonnet-5-5"))
    assert v["q1"]["correct"] == 1 and v["q1"]["cost_usd"] == pytest.approx(0.003)
    assert v["q2"]["correct"] == 0  # answering an unanswerable question is never correct
    judge.judge_runs(store, "claude-sonnet-5-5", client=client(YES, seen), log=lambda *_: 0)
    assert len(seen) == 2


def test_claude_request_uses_structured_output(store):
    r = judge.request("claude-sonnet-5-5", Q1, store.outputs("r")["q1"])
    assert r["output_config"]["effort"] == "low"
    assert r["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert "output_config" not in judge.request("groq/openai/gpt-oss-20b", Q1, store.outputs("r")["q1"])


@pytest.mark.parametrize("text,stop", [("no json", "end_turn"), (YES, "max_tokens"), ('{"correct": true}', "end_turn")])
def test_bad_verdicts_are_reported_not_guessed(store, text, stop):
    assert judge.judge_runs(store, "claude-sonnet-5-5", client=client(text, stop=stop), log=lambda *_: 0) == 2
    assert store.judgements("r", judge.judge_name("claude-sonnet-5-5")) == {}


def test_batch_matches_results_by_id_and_costs_half(store):
    sent = {}

    def results(_):
        ids = [r["custom_id"] for r in sent["requests"]]
        no = json.dumps({"reason": "bad", "correct": False, "faithful": False})
        yield SimpleNamespace(custom_id=ids[1], result=SimpleNamespace(type="errored"))
        yield SimpleNamespace(custom_id=ids[0], result=SimpleNamespace(type="succeeded", message=reply(no)))
    b = SimpleNamespace(create=lambda requests: sent.update(requests=requests) or SimpleNamespace(id="b1"),
                        retrieve=lambda _: SimpleNamespace(processing_status="ended"), results=results)
    c = SimpleNamespace(messages=SimpleNamespace(batches=b))
    assert judge.judge_runs(store, "claude-sonnet-5-5", batch=True, client=c, log=lambda *_: 0) == 1
    [(qid, v)] = store.judgements("r", judge.judge_name("claude-sonnet-5-5")).items()
    assert qid == "q1" and v["correct"] == 0 and v["cost_usd"] == pytest.approx(0.0015)


def test_new_answer_drops_the_old_verdict(store):
    judge.judge_runs(store, "claude-sonnet-5-5", client=client(YES), log=lambda *_: 0)
    store.save_output("r", Output(question_id="q1", answer="30 days"))
    assert "q1" not in store.judgements("r", judge.judge_name("claude-sonnet-5-5"))


def test_agreement_ignores_stale_labels(store, tmp_path):
    path, name = tmp_path / "l.jsonl", judge.judge_name("claude-sonnet-5-5")
    judge.judge_runs(store, "claude-sonnet-5-5", client=client(YES), log=lambda *_: 0)
    outs = store.outputs("r")
    base = {"run_id": "r", "labeler": "me", "faithful": True}
    labels.save_label(labels.Label(question_id="q1", answer_sha=labels.answer_sha(outs["q1"]), correct=False, **base), path)
    labels.save_label(labels.Label(question_id="q1", answer_sha=labels.answer_sha(outs["q1"]), correct=True, **base), path)
    labels.save_label(labels.Label(question_id="q2", answer_sha="old", correct=True, **base), path)
    r = labels.agreement(store, name, "me", path)
    assert r["n"] == 1 and r["correct"]["agreement"] == 1.0 and not r["trusted"]  # too few labels to trust


def test_sample_mixes_passes_and_fails(store):
    assert labels.sample_items(store) == [("r", "q1"), ("r", "q2")]


def test_planted_check_catches_a_judge_that_always_says_yes():
    qs = labels._load_jsonl(labels.ROOT / "questions/handbook.jsonl", Question, "id")
    r = labels.check_planted("claude-sonnet-5-5", qs, client=client(YES), log=lambda *_: 0)
    assert r["n"] == r["total"] == 16 and not r["trusted"]
    assert r["correct"]["kappa"] == 0 and {m["judge"] for m in r["misses"]} == {True}


def test_planted_check_passes_a_perfect_judge():
    qs = labels._load_jsonl(labels.ROOT / "questions/handbook.jsonl", Question, "id")
    truth = {p.answer: p for p in labels._load_jsonl(labels.PLANTED, labels.Planted, "id")}

    def create(**kw):
        p = truth[kw["messages"][0]["content"].split("<answer>")[1].split("</answer>")[0]]
        return reply(json.dumps({"reason": "", "correct": p.correct, "faithful": p.faithful}))
    r = labels.check_planted("claude-sonnet-5-5", qs, client=SimpleNamespace(messages=SimpleNamespace(create=create)),
                             log=lambda *_: 0)
    assert r["trusted"] and r["misses"] == []
