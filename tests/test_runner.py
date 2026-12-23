from types import SimpleNamespace

import pytest

from evals import llm, targets
from evals.config import RunConfig, Suite, load_suite
from evals.env import ROOT
from evals.runner import import_outputs, run_suite
from evals.store import Store

QS = "questions/handbook.jsonl"
CALLS = []


def flaky(q, params):
    CALLS.append(q.id)
    if q.id in params.get("fail", []):
        raise TimeoutError("boom")
    return {"answer": f"answer to {q.id}", "cost_usd": 0.01}


@pytest.fixture
def store(tmp_path):
    CALLS.clear()
    return Store(tmp_path / "t.sqlite")


def suite(*configs, **kw):
    return Suite(questions=ROOT / QS, configs=[{"target": "tests.test_runner:flaky", **c} for c in configs], **kw)


def quiet(*_):
    pass


def test_one_call_runs_all_configs_and_second_call_resumes(store):
    s = suite({"name": "a"}, {"name": "b"})
    ids = run_suite(s, store, log=quiet)
    assert [len(store.outputs(i)) for i in ids] == [25, 25]
    n = len(CALLS)
    assert n == 50
    assert run_suite(s, store, log=quiet) == ids and len(CALLS) == n


def test_failures_are_kept_apart_and_only_they_are_retried(store):
    s = suite({"name": "a", "params": {"fail": ["q02", "q07"]}})
    [rid] = run_suite(s, store, log=quiet)
    assert {k for k, o in store.outputs(rid).items() if o.error} == {"q02", "q07"}
    CALLS.clear()
    run_suite(s, store, log=quiet)
    assert sorted(CALLS) == ["q02", "q07"]


def test_editing_a_config_starts_a_new_run(store):
    a = run_suite(suite({"name": "a"}), store, limit=1, log=quiet)
    b = run_suite(suite({"name": "a", "top_k": 3}), store, limit=1, log=quiet)
    c = run_suite(suite({"name": "a", "concurrency": 9}), store, limit=1, log=quiet)
    assert a != b and a == c


def test_prompt_text_is_part_of_the_run_key():
    c = {"name": "a", "prompt": "p"}
    one, two = suite(c, prompts={"p": "x"}), suite(c, prompts={"p": "y"})
    assert one.run_key(one.configs[0]) != two.run_key(two.configs[0])


def test_shipped_suites_are_valid():
    for p in (ROOT / "configs").glob("*.yaml"):
        assert load_suite(p).configs


def test_import_rejects_unknown_ids_and_replaces_same_name(store, tmp_path):
    p = tmp_path / "o.jsonl"
    p.write_text('{"question_id": "zzz", "answer": "x"}')
    with pytest.raises(ValueError, match="zzz"):
        import_outputs(p, ROOT / QS, "mine", store)
    for text in ("one", "two"):
        p.write_text(f'{{"question_id": "q01", "answer": "{text}"}}')
        rid = import_outputs(p, ROOT / QS, "mine", store)
    assert store.outputs(rid)["q01"].answer == "two" and len(store.runs()) == 1


def fake_anthropic(seen, text="27 days [h.pdf, p. 3]", stop="end_turn"):
    def create(**kw):
        seen.append(kw)
        return SimpleNamespace(content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=100), stop_reason=stop)
    return SimpleNamespace(messages=SimpleNamespace(create=create))


def test_recorder_applies_effort_and_prompt():
    seen = []
    r = llm.Recorder(fake_anthropic(seen), model="claude-haiku-5-5", effort="low", system="mine")
    r.messages.create(model="claude-haiku-5-5", system="project 1's", messages=[], max_tokens=5)
    assert seen[0]["system"] == "mine" and seen[0]["output_config"] == {"effort": "low"}
    assert (r.raw, r.input_tokens, r.output_tokens) == ("27 days [h.pdf, p. 3]", 1000, 100)


def test_empty_reply_is_an_error_not_an_answer():
    r = llm.Recorder(fake_anthropic([], text="", stop="refusal"), model="claude-haiku-5-5")
    with pytest.raises(RuntimeError, match="refusal"):
        r.messages.create(messages=[], max_tokens=5)


def test_free_tier_client_translates_the_call():
    seen = []

    def create(**kw):
        seen.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hi"), finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=7, completion_tokens=2))
    c = llm.FreeTierClient("groq", SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    r = llm.Recorder(c, model="groq/openai/gpt-oss-20b", effort="low", system="S")
    r.messages.create(model="groq/openai/gpt-oss-20b", messages=[{"role": "user", "content": "q"}], max_tokens=9)
    assert seen[0]["model"] == "openai/gpt-oss-20b" and seen[0]["reasoning_effort"] == "low"
    assert seen[0]["messages"][0] == {"role": "system", "content": "S"}
    assert r.raw == "hi" and r.input_tokens == 7


def test_cost_and_provider():
    assert llm.cost_usd("claude-sonnet-5-5", 1_000_000, 100_000) == pytest.approx(3.0)
    assert llm.cost_usd("claude-sonnet-5-5", 1_000_000, 100_000, batch=True) == pytest.approx(1.5)
    assert llm.cost_usd("Qwen/Qwen2.5-0.5B-Instruct", 10**6, 10**6) == 0
    assert [llm.provider(m) for m in ("claude-x", "gemini/x", "groq/openai/x", "Qwen/x")] == ["claude", "gemini", "groq", "local"]
    with pytest.raises(ValueError, match="no price"):
        llm.cost_usd("claude-unknown", 1, 1)


def test_custom_target_name_must_have_a_function():
    with pytest.raises(ValueError, match="package.module:function"):
        targets.custom_target(RunConfig(name="x", target="nofunc"))
