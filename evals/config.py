"""Suite files: one YAML with a test set and the configs to compare on it. See configs/."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .env import ROOT


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    target: str = "ragdocs"        # "ragdocs", or "package.module:function" for your own system
    model: str = ""
    effort: str | None = None      # low / medium / high, for hosted reasoning models
    top_k: int = Field(default=5, ge=1)
    rerank: bool = True
    prompt: str = "default"        # key in the suite's `prompts`; "default" is project 1's own prompt
    max_tokens: int = 2000
    concurrency: int = Field(default=4, ge=1)
    params: dict = {}              # passed as is to a custom target


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: Path
    pdfs: Path | None = None       # folder of PDFs; default is project 1's sample handbook
    prompts: dict[str, str] = {}
    configs: list[RunConfig]

    @model_validator(mode="after")
    def _check(self):
        names = [c.name for c in self.configs]
        if len(set(names)) != len(names):
            raise ValueError("config names must be unique")
        for c in self.configs:
            if c.prompt != "default" and c.prompt not in self.prompts:
                raise ValueError(f"config {c.name}: prompt {c.prompt!r} is not in `prompts`")
            if c.target == "ragdocs" and not c.model:
                raise ValueError(f"config {c.name}: needs a model")
        return self

    def run_key(self, c: RunConfig) -> str:
        """Hash of everything that can change the answers, so an edited config never mixes with old results."""
        d = c.model_dump(exclude={"name", "concurrency"})
        d["prompt_text"] = self.prompts.get(c.prompt)
        if self.pdfs and c.target == "ragdocs":
            d["pdfs"] = [(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(self.pdfs.glob("*.pdf"))]
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]


def load_suite(path: str | Path) -> Suite:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    defaults = data.pop("defaults", {})
    data["configs"] = [{**defaults, **c} for c in data["configs"]]
    suite = Suite.model_validate(data)
    # Relative paths in a suite file are relative to the project root.
    suite.questions = ROOT / suite.questions
    suite.pdfs = ROOT / suite.pdfs if suite.pdfs else None
    return suite
