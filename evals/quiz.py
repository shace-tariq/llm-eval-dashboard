"""Checks for generated quizzes (used by project 5, the study assistant). No model needed.

One JSONL line per question: {quiz_id, id, question, options, answer, source, page, quote}. `answer` must be one
of `options`; leave `options` empty for a free-text question. `quote` is the sentence that proves the answer.
"""
from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .schema import _load_jsonl

Pages = dict[tuple[str, int], str]


class QuizItem(BaseModel):
    model_config = ConfigDict(extra="ignore")  # apps may carry extra fields such as difficulty
    quiz_id: str
    id: str
    question: str = Field(min_length=1)
    options: list[str] = []
    answer: str = Field(min_length=1)
    source: str
    page: int = Field(ge=1)
    quote: str


def load_quiz(path: str | Path) -> list[QuizItem]:
    """Ids must be unique across the file, not only inside one quiz."""
    return _load_jsonl(path, QuizItem, "id")


def pdf_pages(folder: str | Path) -> Pages:
    """Text of every page, keyed by (file name, 1-based page). Needs pymupdf (requirements-local.txt)."""
    import pymupdf
    pages: Pages = {}
    for pdf in sorted(Path(folder).glob("*.pdf")):
        with pymupdf.open(pdf) as doc:
            for i, page in enumerate(doc, 1):
                pages[(pdf.name, i)] = page.get_text()
    if not pages:
        raise FileNotFoundError(f"no PDFs in {folder}")
    return pages


def _squash(s: str) -> str:
    """Ignore what PDF extraction changes: line breaks, hyphenated line ends, curly quotes, case."""
    s = re.sub(r"-\s*\n\s*", "", s).translate(str.maketrans("“”‘’–—", "\"\"''--"))
    return " ".join(s.lower().split())


def check_item(item: QuizItem, pages: Pages, min_quote_words: int = 4) -> list[str]:
    """Problems with one question; an empty list means it passes."""
    problems = []
    text, quote = pages.get((item.source, item.page)), _squash(item.quote)
    if text is None:
        problems.append(f"{item.source} has no page {item.page}")
    elif quote not in _squash(text):
        problems.append("quote is not on the cited page")
    if len(quote.split()) < min_quote_words:
        problems.append(f"quote is shorter than {min_quote_words} words")
    if item.options:
        opts = [_squash(o) for o in item.options]
        if len(set(opts)) != len(opts):
            problems.append("duplicate options")
        if len(opts) < 3:
            problems.append("fewer than 3 options")
        if opts.count(_squash(item.answer)) != 1:
            problems.append("answer is not exactly one of the options")
    if len(item.answer.split()) > 1 and _squash(item.answer) in _squash(item.question):
        problems.append("question gives away the answer")
    return problems


def check_quizzes(items: list[QuizItem], pages: Pages) -> dict[str, dict[str, list[str]]]:
    """{quiz_id: {item id: problems}}, listing only items with problems. A quiz passes when its dict is empty."""
    out: dict[str, dict[str, list[str]]] = {i.quiz_id: {} for i in items}
    asked: dict[tuple[str, str], str] = {}
    for i in items:
        problems = check_item(i, pages)
        first = asked.setdefault((i.quiz_id, _squash(i.question)), i.id)
        if first != i.id:
            problems.append(f"same question as {first}")
        if problems:
            out[i.quiz_id][i.id] = problems
    return out
