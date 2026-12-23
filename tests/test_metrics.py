import pytest

from evals.metrics import has_fact, mean, normalize, outcome, paired_p, score, wilson
from evals.schema import Output, Question

Q = Question(id="a", question="?", expected_answer="Up to five days, by 31 March.", source="h.pdf", page=3,
             keywords=["five", "march"])
NO = Question(id="n", question="?", expected_answer="none", answerable=False)
CTX = [{"source": "h.pdf", "page": 2}, {"source": "h.pdf", "page": 3}]


@pytest.mark.parametrize("text,kw,want", [
    ("You get 5 days", "five", True), ("Five days", "5", True),
    ("costs 400 pounds", "40", False), ("40.5 hours", "40", False), ("It is 40.", "40", True),
    ("a 26-week leave", "26 week", True), ("6% match", "6 percent", True), ("6 per cent", "6 percent", True),
    ("1,000 pounds", "1000", True), ("10:00 to 15:00", "15:00", True), ("weekend", "week", False),
    ("Staff get some [h.pdf, p. 27]", "27", False),  # a page number in a citation is not a fact
])
def test_has_fact(text, kw, want):
    assert has_fact(text, kw) is want


def test_right_answer():
    s = score(Q, Output(question_id="a", answer="5 days, by 31 March [h.pdf, p. 3]", contexts=CTX,
                        citations=[("h.pdf", 3), ("h.pdf", 2)]))
    assert s.passed and s.retrieval and s.reciprocal_rank == 0.5 and s.citation_precision == 0.5


def test_right_facts_on_the_wrong_page_do_not_pass():
    s = score(Q, Output(question_id="a", answer="5 days, by 31 March", citations=[("h.pdf", 2)], contexts=CTX))
    assert s.facts and not s.citation and not s.passed


def test_refusals():
    refusal = Output(question_id="a", answer="I can't find that in the documents.", refused=True, raw="5 days until March")
    s = score(Q, refusal)
    assert not s.passed and s.wrongly_refused and s.lost_answer
    assert score(NO, refusal).passed
    s = score(NO, Output(question_id="n", answer="It is Paris."))
    assert not s.passed and s.refused_right is False


def test_not_applicable_is_left_out_of_averages():
    assert score(Q, Output(question_id="a", answer="x")).retrieval is None
    assert mean([True, None, False]) == 0.5 and mean([None]) is None


def test_wilson_matches_known_values():
    lo, hi = wilson(20, 25)
    assert (round(lo, 3), round(hi, 3)) == (0.609, 0.911)
    assert wilson(25, 25)[1] == 1.0 and wilson(0, 0) == (0.0, 1.0)


def test_paired_test():
    a = {str(i): True for i in range(10)}
    b = {str(i): i >= 6 for i in range(10)}
    assert paired_p(a, b) == (6, 0, 0.03125)
    assert paired_p(a, a) == (0, 0, 1.0)


def test_normalize_drops_citations():
    assert normalize("27 days [h.pdf, p. 3].") == "27 days ."


def test_outcome_names_the_reason():
    def out(q, **kw):
        return outcome(score(q, Output(question_id=q.id, **kw)))
    no = "I can't find that in the documents."
    assert out(Q, answer="5 days, 31 March", citations=[("h.pdf", 3)]) == "Passed"
    assert out(Q, answer="5 days, 31 March", citations=[("h.pdf", 9)]) == "Right facts, wrong page"
    assert out(Q, answer=no, raw="5 days, 31 March") == "Right facts, blocked by citation check"
    assert out(Q, answer=no, raw=no) == out(Q, answer="6 days", citations=[("h.pdf", 3)]) == "Wrong or missing facts"
    assert out(NO, answer="Paris") == "Should have refused"
