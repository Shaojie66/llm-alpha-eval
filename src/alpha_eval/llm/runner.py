"""OpenAI-compatible and Ollama native LLM generation adapters + Python code extraction."""

from __future__ import annotations

import re
import time
from typing import Any

import requests

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_FENCE_ANY_RE = re.compile(r"```\s*\n(.*?)```", flags=re.DOTALL)


def extract_python_code(raw_text: str) -> str:
    """Extract Python strategy module source from raw LLM response text."""
    cleaned = _THINK_RE.sub("", raw_text).strip()
    m = _FENCE_PY_RE.search(cleaned)
    if m:
        return m.group(1).strip() + "\n"
    m_any = _FENCE_ANY_RE.search(cleaned)
    if m_any:
        return m_any.group(1).strip() + "\n"
    return cleaned + ("\n" if cleaned and not cleaned.endswith("\n") else "")


def query_openai_compat(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str = "ollama",
    temperature: float = 0.3,
    max_tokens: int = 2048,
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    """Send a single chat completion request to any OpenAI-compatible HTTP endpoint."""
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = url + "/v1"
    endpoint = url + "/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    t0 = time.monotonic()
    resp = requests.post(endpoint, json=payload, headers=headers, timeout=timeout_s)
    resp.raise_for_status()
    data = resp.json()
    elapsed = time.monotonic() - t0

    msg = data["choices"][0]["message"]
    content = str(msg.get("content") or "")
    usage = data.get("usage", {})
    return {
        "raw_text": content,
        "code": extract_python_code(content),
        "elapsed_s": round(elapsed, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def query_ollama_chat(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    think: bool = False,
    temperature: float = 0.3,
    max_tokens: int = 2048,
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    """Send a single request to Ollama's native `/api/chat` endpoint with explicit `think` control."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    endpoint = root + "/api/chat"

    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "think": think,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    t0 = time.monotonic()
    resp = requests.post(endpoint, json=payload, timeout=timeout_s)
    resp.raise_for_status()
    data = resp.json()
    elapsed = time.monotonic() - t0

    content = str(data.get("message", {}).get("content") or "")
    return {
        "raw_text": content,
        "code": extract_python_code(content),
        "elapsed_s": round(elapsed, 2),
        "prompt_tokens": data.get("prompt_eval_count"),
        "completion_tokens": data.get("eval_count"),
    }
