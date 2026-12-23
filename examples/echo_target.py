"""Smallest possible custom target. Point a config at it with `target: examples.echo_target:answer`."""


def answer(question, params):
    """`question` is an evals.schema.Question; return an Output or a dict of its fields."""
    return {"answer": params.get("text", "I can't find that in the documents."), "refused": "text" not in params}
