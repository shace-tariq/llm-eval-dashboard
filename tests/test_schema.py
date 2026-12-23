import json
from pathlib import Path

import pytest

from evals.schema import fingerprint, load_outputs, load_questions

ROOT = Path(__file__).resolve().parents[1]
GOOD = {"id": "a", "question": "Q?", "expected_answer": "5", "source": "f.pdf", "page": 1, "keywords": ["5"]}


def write(tmp_path, *rows):
    p = tmp_path / "q.jsonl"
    p.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows), encoding="utf-8")
    return p


def test_project1_questions_load_cleanly():
    qs = load_questions(ROOT / "questions/handbook.jsonl")
    assert len(qs) == 25
    assert sum(q.answerable for q in qs) == 20


def test_every_bad_line_is_reported(tmp_path):
    p = write(tmp_path, GOOD, "{oops", {**GOOD, "id": "b", "page": 0}, {**GOOD, "id": "c", "page": None}, GOOD)
    with pytest.raises(ValueError) as e:
        load_questions(p)
    msg = str(e.value)
    assert "4 problem(s)" in msg
    for part in ("line 2: not valid JSON", "line 3: page", "line 4", "line 5: duplicate id 'a'"):
        assert part in msg


def test_unanswerable_must_not_name_a_page(tmp_path):
    with pytest.raises(ValueError, match="unanswerable"):
        load_questions(write(tmp_path, {**GOOD, "answerable": False}))


def test_windows_bom_is_accepted(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text(json.dumps(GOOD), encoding="utf-8-sig")
    assert load_questions(p)[0].id == "a"


def test_outputs_need_only_id_and_answer(tmp_path):
    [o] = load_outputs(write(tmp_path, {"question_id": "a", "answer": "5 days"}))
    assert o.citations == [] and o.error is None


def test_fingerprint_changes_with_content(tmp_path):
    a = load_questions(write(tmp_path, GOOD))
    b = load_questions(write(tmp_path, {**GOOD, "expected_answer": "6"}))
    assert fingerprint(a) != fingerprint(b)
