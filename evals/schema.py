"""The two record types everything else uses: a test `Question` and a system's `Output` for it.

Both are plain JSONL on disk, so any system can be scored: write one `Output` per line and import it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class Question(BaseModel):
    """One test question. Same fields as project 1's `eval/questions.jsonl`."""
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    source: str | None = None          # file that holds the answer
    page: int | None = Field(default=None, ge=1)  # 1-based page that holds it
    keywords: list[str] = []           # facts a right answer must contain
    answerable: bool = True            # False: the right behaviour is to refuse

    @model_validator(mode="after")
    def _consistent(self):
        if self.answerable and (self.source is None or self.page is None):
            raise ValueError("an answerable question needs a source and a page")
        if not self.answerable and (self.source or self.page or self.keywords):
            raise ValueError("an unanswerable question must not have a source, page or keywords")
        return self


class Chunk(BaseModel):
    source: str
    page: int
    text: str = ""


class Output(BaseModel):
    """What a system answered for one question. Only `question_id` and `answer` are required."""
    model_config = ConfigDict(extra="forbid")

    question_id: str
    answer: str
    refused: bool = False
    citations: list[tuple[str, int]] = []          # (file, page) pairs shown to the user
    invalid_citations: list[tuple[str, int]] = []  # cited pages the model was never given
    contexts: list[Chunk] = []                     # chunks the model saw, best first
    raw: str | None = None                         # model text before post-processing, if different
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float | None = None                 # model time only, without retrieval
    error: str | None = None                       # set when the system failed instead of answering


def _load_jsonl(path: str | Path, model: type[BaseModel], key: str) -> list:
    rows, problems, seen = [], [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = model.model_validate(json.loads(line))
        except json.JSONDecodeError as e:
            problems.append(f"line {n}: not valid JSON ({e.msg})")
            continue
        except ValidationError as e:
            problems += [f"line {n}: {'.'.join(map(str, x['loc'])) or 'row'}: {x['msg']}" for x in e.errors()]
            continue
        if getattr(row, key) in seen:
            problems.append(f"line {n}: duplicate {key} {getattr(row, key)!r}")
        seen.add(getattr(row, key))
        rows.append(row)
    if problems:
        raise ValueError(f"{path} has {len(problems)} problem(s):\n  " + "\n  ".join(problems))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def load_questions(path: str | Path) -> list[Question]:
    """Load a test set, reporting every bad line at once instead of stopping at the first."""
    return _load_jsonl(path, Question, "id")


def load_outputs(path: str | Path) -> list[Output]:
    return _load_jsonl(path, Output, "question_id")


def fingerprint(questions: list[Question]) -> str:
    """Short hash of the test set. Scores are comparable only between runs that share it."""
    blob = json.dumps([q.model_dump() for q in questions], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:10]
