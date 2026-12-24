"""The static dashboard: the published page is current, complete and safe to embed answers in."""

import json
import re

from evals import site
from evals.store import DEMO_DB, Store


def page_data(html: str) -> dict:
    return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)[1])


def test_published_page_matches_the_saved_results(tmp_path):
    fresh = site.build(Store(str(DEMO_DB)), tmp_path / "index.html").read_text(encoding="utf-8")
    assert fresh == site.OUT.read_text(encoding="utf-8"), "run `python -m evals site` and commit docs/index.html"
    assert "{{" not in fresh.split('<script id="data"')[0]


def test_page_holds_every_answer():
    data = page_data(site.OUT.read_text(encoding="utf-8"))
    assert [len(s["answers"]) for s in data["setups"]] == [len(data["questions"])] * len(data["setups"])
    for s in data["setups"]:
        assert sum(a["o"] == 0 for a in s["answers"] if a) == s["passed"]


def test_an_answer_cannot_close_the_script_tag(tmp_path, monkeypatch):
    real = site.site_data(Store(str(DEMO_DB)))
    real["setups"][0]["answers"][0]["a"] = "</script><script>alert(1)</script>"
    monkeypatch.setattr(site, "site_data", lambda store: real)
    html = site.build(None, tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<script>alert" not in html
    assert page_data(html)["setups"][0]["answers"][0]["a"].startswith("</script>")
