"""Targets: the systems under test. A target turns a `Question` into an `Output`.

Built in: "ragdocs", project 1's RAG app, called through its own code (same retrieval, prompt and
citation check as the real app). To test anything else, write `target: my_package.my_module:my_function`;
the function gets `(question: Question, params: dict)` and returns an `Output` or a dict of its fields.
"""
from __future__ import annotations

import importlib
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Callable

from . import llm
from .config import RunConfig, Suite
from .env import ROOT
from .schema import Output, Question

Target = Callable[[Question], Output]


def rag_project_dir() -> Path:
    p = Path(os.getenv("RAG_PROJECT_DIR") or ROOT.parent / "rag-chat-docs")
    if not (p / "ragdocs").is_dir():
        raise FileNotFoundError(f"project 1 not found at {p}. Set RAG_PROJECT_DIR to the rag-chat-docs folder.")
    return p


# Search results by (PDF folder, rerank, depth, question). Reranking is the slow part and does not depend on the
# model or on top_k, so configs that differ only in those share it.
_HITS: dict[tuple, list[dict]] = {}


def ragdocs_target(cfg: RunConfig, suite: Suite) -> Target:
    sys.path.insert(0, str(rag_project_dir()))
    from ragdocs.answer import answer_question
    from ragdocs.config import settings
    from ragdocs.pipeline import ingest_pdfs
    from ragdocs.retrieve import retrieve

    if suite.pdfs:
        pdfs = sorted(suite.pdfs.glob("*.pdf"))
        if not pdfs:
            raise FileNotFoundError(f"no PDFs in {suite.pdfs}")
    else:
        from ragdocs.sample import build_sample_pdf
        pdfs = [build_sample_pdf(ROOT / "data/sample/northwind_handbook.pdf")]
    rag = replace(settings, chroma_dir=ROOT / "data/chroma", collection="eval", top_k=cfg.top_k,
                  answer_model=cfg.model, answer_max_tokens=cfg.max_tokens)
    ingest_pdfs(pdfs, rag)
    names = {p.name for p in pdfs}
    from ragdocs.store import VectorStore
    store = VectorStore(rag.chroma_dir, rag.collection)
    for stale in set(store.sources()) - names:  # left over from a suite with other PDFs
        store.delete_source(stale)

    client = llm.get_client(cfg.model)
    system = suite.prompts.get(cfg.prompt)
    lock = threading.Lock()  # retrieval models are shared; only the model call runs in parallel

    def run(q: Question) -> Output:
        depth = max(rag.candidates, cfg.top_k)
        key = (suite.pdfs, cfg.rerank, depth, q.question)
        with lock:
            if key not in _HITS:
                _HITS[key] = retrieve(q.question, k=depth, cfg=rag, rerank=cfg.rerank, store=store)
        hits = _HITS[key][:cfg.top_k]
        rec = llm.Recorder(client, model=cfg.model, effort=cfg.effort, system=system)
        a = answer_question(q.question, cfg=rag, hits=hits, client=rec)
        return Output(
            question_id=q.id, answer=a.text, refused=a.refused, citations=a.citations,
            invalid_citations=a.invalid_citations, raw=rec.raw, model=cfg.model,
            contexts=[{"source": h["source"], "page": h["page"], "text": h["text"]} for h in hits],
            input_tokens=rec.input_tokens, output_tokens=rec.output_tokens, latency_s=rec.latency_s,
            cost_usd=llm.cost_usd(cfg.model, rec.input_tokens, rec.output_tokens))

    return run


def custom_target(cfg: RunConfig) -> Target:
    module, _, func = cfg.target.partition(":")
    if not func:
        raise ValueError(f"target {cfg.target!r} should look like package.module:function")
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    fn = getattr(importlib.import_module(module), func)

    def run(q: Question) -> Output:
        out = fn(q, cfg.params)
        return out if isinstance(out, Output) else Output(**{"question_id": q.id, "model": cfg.model, **out})

    return run


def make_target(cfg: RunConfig, suite: Suite) -> Target:
    return ragdocs_target(cfg, suite) if cfg.target == "ragdocs" else custom_target(cfg)
