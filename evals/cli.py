"""Command line: `python -m evals <command>`. Run with --help for the list."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_suite
from .env import ROOT, load_env
from .judge import judge_name, judge_runs
from .labels import SAMPLE, TARGET, agreement, check_planted, load_labels, sample_items, save_check
from .quiz import check_quizzes, load_quiz, pdf_pages
from .report import leaderboard, test_sets
from .runner import import_outputs, run_suite
from .schema import load_questions
from .site import OUT, build
from .store import DEFAULT_DB, DEMO_DB, Store


def cmd_run(a):
    run_suite(load_suite(a.suite), Store(a.db), only=a.only, limit=a.limit, fresh=a.fresh)


def cmd_import(a):
    print("imported as", import_outputs(a.outputs, a.questions, a.name, Store(a.db)))


def _pct(x):
    return "  -" if x is None else f"{x:.0%}"


def cmd_report(a):
    store = Store(a.db)
    for ts in test_sets(store):
        print(f"\ntest set {ts} ({len(store.questions(ts))} questions)")
        print(f"{'config':24}{'pass':>6} {'95% range':>11}{'facts':>7}{'cited':>7}{'found':>7}{'refuse ok':>11}"
              f"{'$/1k':>8}{'sec':>6}  errors")
        for r in leaderboard(store, ts):
            lo, hi = r["ci"]
            lat = "-" if r["latency_s"] is None else f"{r['latency_s']:.1f}"
            print(f"{r['name'][:23]:24}{_pct(r['pass_rate']):>6} {f'{lo:.0%}-{hi:.0%}':>11}{_pct(r['facts']):>7}"
                  f"{_pct(r['citation']):>7}{_pct(r['retrieval']):>7}{_pct(r['refused_right']):>11}"
                  f"{r['cost_per_1k'] or 0:>8.2f}{lat:>6}  {r['errors'] or ''}")


def cmd_judge(a):
    store = Store(a.db)
    only = {(x.run_id, x.question_id) for x in load_labels()} if a.labelled_only else None
    sys.exit(1 if judge_runs(store, a.model, batch=a.batch, only=only) else 0)


def cmd_agreement(a):
    store, labelers = Store(a.db), sorted({x.labeler for x in load_labels()})
    if not labelers:
        raise ValueError("no hand labels yet. Label some answers in the dashboard's Judge tab first.")
    for labeler in labelers:
        for judge in store.judges():
            r = agreement(store, judge, labeler)
            if not r["n"]:
                continue
            print(f"\n{judge} vs {labeler}: {r['n']} answers")
            for k in ("correct", "faithful"):
                kappa = "n/a" if r[k]["kappa"] is None else f"{r[k]['kappa']:.2f}"
                print(f"  {k:9} agree {r[k]['agreement']:.0%}   kappa {kappa}")
            for m in r["misses"]:
                print(f"  differs: {m['question_id']} {m['verdict']}: label {m['label']}, judge {m['judge']} ({m['judge_reason']})")
            print(f"  usable: {'yes' if r['trusted'] else 'NO'} (needs {TARGET:.0%} on both, over {SAMPLE}+ answers)")


def cmd_check_judge(a):
    r = check_planted(a.model, load_questions(ROOT / "questions/handbook.jsonl"))
    save_check(judge_name(a.model), r)
    print(f"{a.model} on {r['n']} of {r['total']} planted answers")
    for k in ("correct", "faithful"):
        kappa = "n/a" if r[k]["kappa"] is None else f"{r[k]['kappa']:.2f}"
        print(f"  {k:9} right {_pct(r[k]['agreement'])}   kappa {kappa}")
    for m in r["misses"]:
        print(f"  missed {m['id']} {m['verdict']}: should be {m['truth']} ({m['why']}): {m['answer']}")
    print(f"  usable: {'yes' if r['trusted'] else 'NO'} (needs {TARGET:.0%} on both)")
    sys.exit(0 if r["trusted"] else 1)


def cmd_gate(a):
    """Exit code 1 when a run is not good enough, so a release script or CI job stops."""
    store = Store(a.db)
    judge = judge_name(a.judge) if a.judge else None
    # A config that was edited has several runs under one name; the newest one is the release candidate.
    runs = [r for r in store.runs() if r["name"] == a.name]
    if not runs:
        raise ValueError(f"no run named {a.name!r}")
    r = next(x for x in leaderboard(store, runs[-1]["test_set"], judge) if x["run_id"] == runs[-1]["run_id"])
    checks = [("all questions answered", r["answered"] / r["questions"], 1.0), ("pass rate", r["pass_rate"], a.min_pass)]
    if a.min_faithful is not None:
        if not judge:
            raise ValueError("--min-faithful needs --judge MODEL")
        checks.append(("faithful (judge)", r["judge_faithful"], a.min_faithful))
    ok = True
    for label, got, need in checks:
        good = got is not None and got >= need
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {label}: {'no data' if got is None else f'{got:.0%}'} (needs {need:.0%})")
    sys.exit(0 if ok else 1)


def cmd_quiz(a):
    results = check_quizzes(load_quiz(a.quizzes), pdf_pages(a.pdfs))
    for quiz, bad in results.items():
        print(f"{'FAIL' if bad else 'PASS'}  {quiz}")
        for item, problems in bad.items():
            print(f"      {item}: {'; '.join(problems)}")
    n_ok = sum(not bad for bad in results.values())
    print(f"{n_ok}/{len(results)} quizzes pass")
    sys.exit(0 if n_ok == len(results) else 1)


def cmd_sample(a):
    for run_id, qid in sample_items(Store(a.db)):
        print(run_id, qid)


def cmd_site(a):
    out = build(Store(a.results), Path(a.out))
    print(f"{out}: {out.stat().st_size / 1024:.0f} KB")


def main(argv: list[str] | None = None):
    load_env()
    ap = argparse.ArgumentParser(prog="python -m evals")
    ap.add_argument("--db", default=DEFAULT_DB, help="results file (default: data/evals.sqlite)")
    sub = ap.add_subparsers(required=True)

    p = sub.add_parser("run", help="run every config in a suite file")
    p.add_argument("suite")
    p.add_argument("--only", nargs="+", help="run just these config names")
    p.add_argument("--limit", type=int, help="first N questions only, for a cheap smoke test")
    p.add_argument("--fresh", action="store_true", help="throw away earlier answers and start again")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("import", help="score answers saved by another system (JSONL, one Output per line)")
    p.add_argument("outputs")
    p.add_argument("--questions", required=True)
    p.add_argument("--name", required=True)
    p.set_defaults(fn=cmd_import)

    sub.add_parser("report", help="print the leaderboard").set_defaults(fn=cmd_report)

    p = sub.add_parser("judge", help="LLM-as-judge over stored answers")
    p.add_argument("--model", default="claude-sonnet-5-5", help="any model name evals/llm.py accepts")
    p.add_argument("--batch", action="store_true", help="Claude Message Batches API: half price, not instant")
    p.add_argument("--labelled-only", action="store_true", help="only the hand-labelled answers, to check a judge cheaply")
    p.set_defaults(fn=cmd_judge)

    p = sub.add_parser("check-judge", help="test a judge on planted right and wrong answers before trusting it")
    p.add_argument("--model", default="claude-sonnet-5-5")
    p.set_defaults(fn=cmd_check_judge)

    sub.add_parser("agreement", help="compare judges with the hand labels").set_defaults(fn=cmd_agreement)
    sub.add_parser("sample", help="list the answers picked for hand labelling").set_defaults(fn=cmd_sample)

    p = sub.add_parser("gate", help="fail (exit code 1) if a run is below a threshold; for releases and CI")
    p.add_argument("name")
    p.add_argument("--min-pass", type=float, default=0.8)
    p.add_argument("--min-faithful", type=float)
    p.add_argument("--judge")
    p.set_defaults(fn=cmd_gate)

    p = sub.add_parser("quiz", help="check generated quizzes against their PDFs")
    p.add_argument("quizzes")
    p.add_argument("--pdfs", required=True, help="folder with the source PDFs")
    p.set_defaults(fn=cmd_quiz)

    p = sub.add_parser("site", help="build the public dashboard, one static page")
    p.add_argument("--results", default=DEMO_DB, help="results file to publish (default: results/demo.sqlite)")
    p.add_argument("--out", default=OUT)
    p.set_defaults(fn=cmd_site)

    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        sys.exit(f"error: {e}")
