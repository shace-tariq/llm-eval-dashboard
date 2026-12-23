from evals.quiz import QuizItem, check_item, check_quizzes

PAGES = {("n.pdf", 1): "Mitochondria are the power-\nhouse of the cell and make ATP."}
OK = dict(quiz_id="z", id="1", question="What makes ATP?", options=["Mitochondria", "Ribosomes", "Golgi"],
          answer="Mitochondria", source="n.pdf", page=1, quote="mitochondria are the powerhouse of the cell")


def problems(**kw):
    return check_item(QuizItem(**{**OK, **kw}), PAGES)


def test_good_item_survives_pdf_line_breaks():
    assert problems() == []


def test_each_problem_is_caught():
    assert problems(quote="Chloroplasts are the powerhouse of it") == ["quote is not on the cited page"]
    assert problems(page=9) == ["n.pdf has no page 9"]
    assert problems(answer="Lysosome") == ["answer is not exactly one of the options"]
    assert problems(options=["Mitochondria", "Mitochondria ", "Golgi"])[0] == "duplicate options"
    assert problems(quote="the cell") == ["quote is shorter than 4 words"]


def test_repeated_question_fails_the_quiz():
    r = check_quizzes([QuizItem(**OK), QuizItem(**{**OK, "id": "2"}), QuizItem(**{**OK, "id": "3", "quiz_id": "y"})], PAGES)
    assert r == {"z": {"2": ["same question as 1"]}, "y": {}}
