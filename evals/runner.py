"""Run every config in a suite over the test set and store the outputs.

Runs resume: each answer is saved as soon as it arrives, and running the same command again only does
what is missing or failed. Changing a config or the test set starts a new run instead of mixing results.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import Suite
from .schema import Output, Question, load_outputs, load_questions
from .store import Store
from .targets import make_target


def _safe(target, q: Question) -> Output:
    try:
        o = target(q)
    except Exception as e:  # one bad question must not lose the rest of the run
        return Output(question_id=q.id, answer="", error=f"{type(e).__name__}: {e}")
    if o.question_id != q.id:
        return Output(question_id=q.id, answer="", error=f"target answered {o.question_id!r} instead of {q.id!r}")
    return o


def run_suite(suite: Suite, store: Store, *, only: list[str] | None = None, limit: int | None = None,
              fresh: bool = False, log=print) -> list[str]:
    questions = load_questions(suite.questions)
    test_set = store.add_questions(questions)
    todo_qs = questions[:limit] if limit else questions
    if only and (unknown := set(only) - {c.name for c in suite.configs}):
        raise ValueError(f"no such config: {', '.join(sorted(unknown))}")

    run_ids = []
    for c in suite.configs:
        if only and c.name not in only:
            continue
        run_id = f"{c.name}-{suite.run_key(c)}-{test_set}"
        if fresh:
            store.delete_run(run_id)
        done = {k for k, o in store.outputs(run_id).items() if not o.error}
        todo = [q for q in todo_qs if q.id not in done]
        run_ids.append(run_id)
        if not todo:
            log(f"{c.name}: already complete ({len(done)} answers), skipped")
            continue
        target = make_target(c, suite)  # set-up errors (no key, missing project) stop here, before any run row
        store.add_run(run_id, c.name, test_set,
                      {**c.model_dump(mode="json"), "prompt_text": suite.prompts.get(c.prompt)})
        errors = 0
        with ThreadPoolExecutor(max_workers=c.concurrency) as pool:
            futures = [pool.submit(_safe, target, q) for q in todo]
            for n, f in enumerate(as_completed(futures), 1):
                o = f.result()
                store.save_output(run_id, o)  # main thread only, so SQLite never sees two writers
                if o.error:
                    errors += 1
                    log(f"{c.name}: {o.question_id} failed: {o.error}")
                elif n % 10 == 0 or n == len(todo):
                    log(f"{c.name}: {n}/{len(todo)}")
        if errors:
            log(f"{c.name}: {errors} failed. Run the same command again to retry only those.")
    return run_ids


def import_outputs(path, questions_path, name: str, store: Store) -> str:
    """Store answers another system already produced. Importing under the same name replaces them."""
    questions = load_questions(questions_path)
    outputs = load_outputs(path)
    known = {q.id for q in questions}
    if extra := [o.question_id for o in outputs if o.question_id not in known]:
        raise ValueError(f"outputs for unknown question ids: {', '.join(extra[:5])}")
    test_set = store.add_questions(questions)
    run_id = f"{name}-import-{test_set}"
    store.delete_run(run_id)
    store.add_run(run_id, name, test_set, {"name": name, "target": "import", "model": outputs[0].model})
    for o in outputs:
        store.save_output(run_id, o)
    return run_id
