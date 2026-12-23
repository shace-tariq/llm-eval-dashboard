"""SQLite results store. Holds raw outputs and judgements; metrics are computed on read, never stored,
so improving a metric re-scores every old run for free."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .env import ROOT
from .schema import Output, Question, fingerprint

DEFAULT_DB = ROOT / "data/evals.sqlite"
DEMO_DB = ROOT / "results/demo.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions(test_set TEXT, pos INTEGER, id TEXT, json TEXT, PRIMARY KEY(test_set, id));
CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, name TEXT, test_set TEXT, config TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS outputs(run_id TEXT, question_id TEXT, json TEXT, PRIMARY KEY(run_id, question_id));
CREATE TABLE IF NOT EXISTS judgements(run_id TEXT, question_id TEXT, judge TEXT, correct INTEGER, faithful INTEGER,
    reason TEXT, cost_usd REAL, PRIMARY KEY(run_id, question_id, judge));
"""


class Store:
    def __init__(self, path: str | Path = DEFAULT_DB):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def add_questions(self, questions: list[Question]) -> str:
        ts = fingerprint(questions)
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO questions VALUES (?,?,?,?)",
                                [(ts, i, q.id, q.model_dump_json()) for i, q in enumerate(questions)])
        return ts

    def questions(self, test_set: str) -> list[Question]:
        rows = self.db.execute("SELECT json FROM questions WHERE test_set=? ORDER BY pos", (test_set,))
        return [Question.model_validate_json(r["json"]) for r in rows]

    def add_run(self, run_id: str, name: str, test_set: str, config: dict) -> None:
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO runs VALUES (?,?,?,?,?)",
                            (run_id, name, test_set, json.dumps(config),
                             datetime.now(timezone.utc).isoformat(timespec="seconds")))

    def runs(self, test_set: str | None = None) -> list[dict]:
        rows = self.db.execute("SELECT * FROM runs WHERE ? IS NULL OR test_set=? ORDER BY created_at, rowid",
                               (test_set, test_set))
        return [{**dict(r), "config": json.loads(r["config"])} for r in rows]

    def delete_run(self, run_id: str) -> None:
        with self.db:
            for t in ("runs", "outputs", "judgements"):
                self.db.execute(f"DELETE FROM {t} WHERE run_id=?", (run_id,))

    def save_output(self, run_id: str, o: Output) -> None:
        with self.db:
            # A new answer makes any judgement of the old one stale.
            self.db.execute("DELETE FROM judgements WHERE run_id=? AND question_id=?", (run_id, o.question_id))
            self.db.execute("INSERT OR REPLACE INTO outputs VALUES (?,?,?)", (run_id, o.question_id, o.model_dump_json()))

    def outputs(self, run_id: str) -> dict[str, Output]:
        rows = self.db.execute("SELECT * FROM outputs WHERE run_id=?", (run_id,))
        return {r["question_id"]: Output.model_validate_json(r["json"]) for r in rows}

    def save_judgement(self, run_id: str, question_id: str, judge: str, correct: bool, faithful: bool | None,
                       reason: str, cost: float) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO judgements VALUES (?,?,?,?,?,?,?)",
                            (run_id, question_id, judge, correct, faithful, reason, cost))

    def judgements(self, run_id: str, judge: str) -> dict[str, dict]:
        rows = self.db.execute("SELECT * FROM judgements WHERE run_id=? AND judge=?", (run_id, judge))
        return {r["question_id"]: dict(r) for r in rows}

    def judges(self) -> list[str]:
        return [r["judge"] for r in self.db.execute("SELECT judge, COUNT(*) n FROM judgements GROUP BY judge ORDER BY n DESC")]
