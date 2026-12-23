import json

import pytest

from evals.cli import main
from evals.env import ROOT

QS = str(ROOT / "questions/handbook.jsonl")


def run(tmp_path, *args):
    try:
        main(["--db", str(tmp_path / "t.sqlite"), *args])
    except SystemExit as e:
        return e.code
    return 0


def test_import_report_gate(tmp_path, capsys):
    qs = [json.loads(line) for line in open(QS, encoding="utf-8")]
    good = [{"question_id": q["id"], "answer": q["expected_answer"], "refused": not q["answerable"],
             "citations": [[q["source"], q["page"]]] if q["answerable"] else []} for q in qs]
    p = tmp_path / "o.jsonl"
    p.write_text("\n".join(map(json.dumps, good)), encoding="utf-8")
    assert run(tmp_path, "import", str(p), "--questions", QS, "--name", "perfect") == 0
    p.write_text("\n".join(map(json.dumps, good[:5])), encoding="utf-8")
    assert run(tmp_path, "import", str(p), "--questions", QS, "--name", "partial") == 0
    assert run(tmp_path, "report") == 0
    assert "perfect" in capsys.readouterr().out
    assert run(tmp_path, "gate", "perfect", "--min-pass", "1.0") == 0  # so the test set's own answers all pass
    assert run(tmp_path, "gate", "partial") == 1  # unanswered questions must not slip through
    assert "no run named" in run(tmp_path, "gate", "nope")


def test_custom_target_suite(tmp_path):
    s = tmp_path / "s.yaml"
    s.write_text(f"questions: {json.dumps(QS)}\nconfigs:\n  - {{name: refuser, target: 'examples.echo_target:answer'}}\n")
    assert run(tmp_path, "run", str(s)) == 0
    assert run(tmp_path, "gate", "refuser") == 1
