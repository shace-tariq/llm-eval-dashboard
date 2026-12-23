"""Command line: `python -m evals <command>`. Run with --help for the list."""
from __future__ import annotations

import argparse
import sys

from .config import load_suite
from .env import load_env
from .runner import import_outputs, run_suite
from .store import DEFAULT_DB, Store


def cmd_run(a):
    run_suite(load_suite(a.suite), Store(a.db), only=a.only, limit=a.limit, fresh=a.fresh)


def cmd_import(a):
    print("imported as", import_outputs(a.outputs, a.questions, a.name, Store(a.db)))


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

    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        sys.exit(f"error: {e}")
