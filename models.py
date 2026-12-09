"""One interface for every model: call_model(spec, system, user) -> Reply.

Model spec = "<provider>:<model name>", for example:
  openai:gpt-4o-mini
  anthropic:claude-sonnet-4-5
  gemini:gemini-2.5-flash
  ollama:qwen2.5-coder:7b        (local, http://localhost:11434)
  mock:any                       (fake model for testing the pipeline, no API needed)

API keys come from environment variables:
  OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY)
Use the exact model names that are current when you run the experiment,
and write them (and the run date) into the paper.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass

import requests

# USD per 1M tokens (input, output). Fill in from each provider's pricing page
# on the day you run the experiment. Models not listed get cost = None.
PRICES: dict[str, tuple[float, float]] = {
    # "openai:gpt-4o-mini": (0.15, 0.60),   # example only - check the real price
}

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
TIMEOUT = 300


@dataclass
class Reply:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_s: float


def cost_usd(spec: str, r: dict) -> float | None:
    p = PRICES.get(spec)
    if not p or r.get("input_tokens") is None or r.get("output_tokens") is None:
        return None
    return (r["input_tokens"] * p[0] + r["output_tokens"] * p[1]) / 1e6


def call_model(spec: str, system: str, user: str) -> Reply:
    provider, _, name = spec.partition(":")
    t0 = time.time()
    if provider == "openai":
        text, i, o = _openai(name, system, user)
    elif provider == "anthropic":
        text, i, o = _anthropic(name, system, user)
    elif provider == "gemini":
        text, i, o = _gemini(name, system, user)
    elif provider == "ollama":
        text, i, o = _ollama(name, system, user)
    elif provider == "mock":
        text, i, o = _mock(user)
    else:
        raise ValueError(f"unknown provider in model spec: {spec}")
    return Reply(text, i, o, round(time.time() - t0, 3))


def _openai(name, system, user):
    from openai import OpenAI
    client = OpenAI()
    kwargs = dict(
        model=name,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
    )
    # reasoning models (o-series, gpt-5) reject temperature; others get 0
    if not name.startswith(("o1", "o3", "o4", "gpt-5")):
        kwargs["temperature"] = 0
    r = client.chat.completions.create(**kwargs)
    u = r.usage
    return r.choices[0].message.content or "", getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None)


def _anthropic(name, system, user):
    import anthropic
    client = anthropic.Anthropic()
    r = client.messages.create(
        model=name, max_tokens=1024, temperature=0, system=system,
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    return text, r.usage.input_tokens, r.usage.output_tokens


def _gemini(name, system, user):
    from google import genai
    from google.genai import types
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    # timeout in milliseconds: a hung request fails after 2 min and bench.py retries it
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=120_000))
    r = client.models.generate_content(
        model=name, contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system, temperature=0, response_mime_type="application/json"),
    )
    u = r.usage_metadata
    return r.text or "", getattr(u, "prompt_token_count", None), getattr(u, "candidates_token_count", None)


def _ollama(name, system, user):
    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": name, "stream": False, "format": "json",
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    d = r.json()
    return d["message"]["content"], d.get("prompt_eval_count"), d.get("eval_count")


def _mock(user):
    """Deterministic fake reviewer: flags a bug on ~half of inputs, at line 2."""
    h = int(hashlib.md5(user.encode()).hexdigest(), 16)
    if h % 2:
        out = {"has_bug": True, "lines": [2], "reason": "mock finding"}
    else:
        out = {"has_bug": False, "lines": [], "reason": "mock: looks correct"}
    return json.dumps(out), len(user) // 4, 20