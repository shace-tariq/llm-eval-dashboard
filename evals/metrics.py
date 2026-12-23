"""Deterministic metrics. No model involved, so they are free and give the same number every time."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .schema import Output, Question

REFUSAL = "I can't find that in the documents."

_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
          "sixteen seventeen eighteen nineteen twenty").split()
_NUM = {w: str(i) for i, w in enumerate(_WORDS)} | {"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60"}
_CITATION = re.compile(r"\[[^\[\]]*?p\.\s*\d+[^\[\]]*\]")


def normalize(text: str) -> str:
    """Make equal facts look equal: "Five days", "5 days" and "5-days"; "6%" and "6 percent"; "1,000" and "1000"."""
    t = _CITATION.sub(" ", text).lower().replace("’", "'")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"\s*%|\bper cent\b", " percent", t)
    t = re.sub(r"[-–—]", " ", t)
    t = re.sub(r"[a-z]+", lambda m: _NUM.get(m.group(), m.group()), t)
    return " ".join(t.split())


def has_fact(text: str, keyword: str) -> bool:
    """Whole-token match, so "40" is not found inside "400" or "40.5"."""
    return re.search(rf"(?<![\w.]){re.escape(normalize(keyword))}(?!\w|\.\d)", normalize(text)) is not None


@dataclass
class Scores:
    """None means "does not apply to this question", and is left out of averages."""
    passed: bool                    # headline: right facts AND right page, or a refusal when that is right
    facts: bool | None = None       # every expected fact is in the answer
    citation: bool | None = None    # the expected page is cited
    citation_precision: float | None = None  # share of cited pages that are the expected page
    retrieval: bool | None = None   # the expected page was among the chunks given to the model
    reciprocal_rank: float | None = None
    exact: bool | None = None       # answer equals the expected answer after normalising (strict; rarely true)
    refused_right: bool | None = None    # unanswerable question, refused
    wrongly_refused: bool | None = None  # answerable question, refused
    lost_answer: bool | None = None      # model text had the facts, but the app replaced it with a refusal


def is_refusal(o: Output) -> bool:
    return o.refused or o.answer.strip().startswith(REFUSAL)


def score(q: Question, o: Output) -> Scores:
    refused = is_refusal(o)
    if not q.answerable:
        return Scores(passed=refused, refused_right=refused)
    page = (q.source, q.page)
    facts = all(has_fact(o.answer, k) for k in q.keywords) if q.keywords else None
    citation = page in o.citations
    ranks = [i for i, c in enumerate(o.contexts, 1) if (c.source, c.page) == page]
    return Scores(
        passed=not refused and citation and facts is not False,
        facts=facts, citation=citation,
        citation_precision=sum(c == page for c in o.citations) / len(o.citations) if o.citations else None,
        retrieval=bool(ranks) if o.contexts else None,
        reciprocal_rank=(1 / ranks[0] if ranks else 0.0) if o.contexts else None,
        exact=normalize(o.answer).rstrip(".") == normalize(q.expected_answer).rstrip("."),
        wrongly_refused=refused,
        lost_answer=refused and bool(o.raw) and bool(q.keywords) and all(has_fact(o.raw, k) for k in q.keywords),
    )


# Every answer falls in exactly one of these. Order is fixed: the dashboard assigns colours by it.
OUTCOMES = ["Passed", "Right facts, wrong page", "Right facts, blocked by citation check",
            "Wrong or missing facts", "Should have refused"]


def outcome(s: Scores) -> str:
    """Why an answer passed or failed, in one label."""
    if s.passed:
        return OUTCOMES[0]
    if s.refused_right is False:
        return OUTCOMES[4]
    if s.lost_answer:
        return OUTCOMES[2]
    return OUTCOMES[1] if s.facts is not False and not s.wrongly_refused else OUTCOMES[3]


def mean(values) -> float | None:
    v = [float(x) for x in values if x is not None]
    return sum(v) / len(v) if v else None


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a pass rate. With 25 questions it is wide, and that is the point."""
    if n == 0:
        return 0.0, 1.0
    p, d = successes / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def paired_p(a: dict[str, bool], b: dict[str, bool]) -> tuple[int, int, float]:
    """Exact McNemar test on questions both runs answered: (only a passed, only b passed, p-value).

    Two runs see the same questions, so only the questions where they differ carry information.
    """
    both = a.keys() & b.keys()
    wins, losses = sum(a[k] and not b[k] for k in both), sum(b[k] and not a[k] for k in both)
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n) if n else 1.0
    return wins, losses, p
