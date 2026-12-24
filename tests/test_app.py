"""The dashboard itself, run headless on the results that ship with the project."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import evals.store

ROOT = Path(__file__).parents[1]


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(evals.store, "DEFAULT_DB", tmp_path / "none.sqlite")
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def test_test_set_is_named_after_its_document(app):
    assert not app.exception
    assert app.selectbox[0].options[0].startswith("northwind_handbook.pdf, 25 questions")


def test_no_cost_chart_when_every_model_was_free(app):
    charts = len(app.get("plotly_chart"))
    app.radio[0].set_value("Cost").run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == charts - 1
    assert any("no cost to plot" in i.value for i in app.info)


def test_setups_are_shown_in_plain_words(app):
    assert app.metric[0].value == "84%"
    assert any("Qwen2.5-3B, 3 passages" in c.value for c in app.caption)
