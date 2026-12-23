"""Model clients. All expose `.messages.create(...)` like the Anthropic SDK, which is all project 1 needs.

The model name picks the provider:
- `claude-*`            Anthropic SDK, needs ANTHROPIC_API_KEY
- `gemini/<model>`      Google Gemini, has a free tier, needs GEMINI_API_KEY
- `groq/<model>`        Groq, has a free tier, needs GROQ_API_KEY
- anything else         Hugging Face model id, runs locally on the CPU, free, no key

Both SDKs retry rate limits and network errors themselves, so there is no retry loop here.
"""
from __future__ import annotations

import os
import threading
import time
from functools import lru_cache
from types import SimpleNamespace

# USD per million tokens (input, output). Checked December 2026; update when prices change.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5-6": (4.00, 20.00),
}

# Providers with an OpenAI-compatible endpoint and a free tier: base URL, key variable.
FREE_TIER = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
}


def is_claude(model: str) -> bool:
    return model.startswith("claude-")


def provider(model: str) -> str:
    if is_claude(model):
        return "claude"
    prefix = model.partition("/")[0]
    return prefix if prefix in FREE_TIER else "local"


def cost_usd(model: str, input_tokens: int, output_tokens: int, *, batch: bool = False) -> float:
    """Dollars for one call. Local and free-tier models count as zero."""
    if not is_claude(model):
        return 0.0
    if model not in PRICES:
        raise ValueError(f"no price for {model}: add it to PRICES in evals/llm.py")
    inp, out = PRICES[model]
    return (input_tokens * inp + output_tokens * out) / 1e6 * (0.5 if batch else 1)


class FreeTierClient:
    """Gemini or Groq behind the same `.messages.create` call."""

    def __init__(self, name: str, client=None):
        base_url, key = FREE_TIER[name]
        if client is None:
            import openai
            if not os.getenv(key):
                raise RuntimeError(f"{key} is not set. Copy .env.example to .env and add your key.")
            client = openai.OpenAI(base_url=base_url, api_key=os.environ[key], max_retries=8)
        self._client = client
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, *, model, messages, max_tokens, system=None, output_config=None, **_):
        chat = ([{"role": "system", "content": system}] if system else []) + list(messages)
        extra = {"reasoning_effort": output_config["effort"]} if (output_config or {}).get("effort") else {}
        r = self._client.chat.completions.create(model=model.partition("/")[2], messages=chat,
                                                 max_tokens=max_tokens, **extra)
        choice = r.choices[0]
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=choice.message.content or "")],
            usage=SimpleNamespace(input_tokens=r.usage.prompt_tokens, output_tokens=r.usage.completion_tokens),
            stop_reason="max_tokens" if choice.finish_reason == "length" else "end_turn")


class LocalClient:
    """A Hugging Face chat model behind the same `.messages.create` call. Greedy, so runs repeat."""

    def __init__(self, model_name: str):
        import torch  # heavy imports, keep lazy
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).eval()
        self._lock = threading.Lock()  # one generation at a time; the CPU is already fully used
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, *, messages, max_tokens, system=None, model=None, **_):
        chat = ([{"role": "system", "content": system}] if system else []) + list(messages)
        enc = self.tok.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        n = enc["input_ids"].shape[1]
        with self._lock, self._torch.inference_mode():
            t0 = time.perf_counter()
            out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)[0][n:]
            took = time.perf_counter() - t0
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.tok.decode(out, skip_special_tokens=True))],
            usage=SimpleNamespace(input_tokens=n, output_tokens=len(out)),
            stop_reason="max_tokens" if len(out) >= max_tokens else "end_turn",
            generation_s=took,  # excludes time spent waiting for the lock
        )


_load_lock = threading.Lock()


@lru_cache(maxsize=1)  # one local model in memory at a time
def _local(model: str) -> LocalClient:
    return LocalClient(model)


@lru_cache(maxsize=1)
def _anthropic():
    import anthropic
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key, "
                           "or use a free one (configs/free_tier.yaml, configs/local.yaml).")
    return anthropic.Anthropic(max_retries=5)


_free_tier = lru_cache(maxsize=None)(FreeTierClient)


def get_client(model: str):
    p = provider(model)
    with _load_lock:
        return _anthropic() if p == "claude" else _local(model) if p == "local" else _free_tier(p)


class Recorder:
    """Wraps a client for ONE call: applies the config's effort and prompt, keeps raw text and usage."""

    def __init__(self, client, *, model: str, effort: str | None = None, system: str | None = None):
        self._client, self._model, self._effort, self._system = client, model, effort, system
        self.raw, self.input_tokens, self.output_tokens, self.latency_s = None, 0, 0, None
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        if self._system:
            kw["system"] = self._system
        if self._effort and provider(self._model) != "local":
            kw["output_config"] = {"effort": self._effort}
        t0 = time.perf_counter()
        resp = self._client.messages.create(**kw)
        self.latency_s = getattr(resp, "generation_s", None) or time.perf_counter() - t0
        self.input_tokens, self.output_tokens = resp.usage.input_tokens, resp.usage.output_tokens
        self.raw = "".join(b.text for b in resp.content if b.type == "text").strip()
        if not self.raw:  # e.g. a safety refusal, or thinking used up max_tokens
            raise RuntimeError(f"model returned no text (stop_reason={resp.stop_reason})")
        return resp
