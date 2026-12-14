"""Client for vLLM's OpenAI-compatible chat-completions API."""
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Any, Iterable
import requests

SYSTEM_PROMPT = ("You are QORIVA, an e-commerce customer-support assistant. Provide clear, polite, "
                 "and helpful responses. Do not invent order, payment, or account information; ask for needed details.")
class VLLMError(RuntimeError): pass

@dataclass(frozen=True)
class VLLMSettings:
    base_url: str = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    model: str = os.getenv("VLLM_MODEL", "qoriva-lora")
    timeout_seconds: float = float(os.getenv("VLLM_TIMEOUT_SECONDS", "120"))

def build_messages(history: Iterable[dict[str, str]], prompt: str) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend({"role": item["role"], "content": item["content"]} for item in history
                    if item.get("role") in {"user", "assistant"} and item.get("content"))
    return messages + [{"role": "user", "content": prompt}]

def healthcheck(settings: VLLMSettings | None = None) -> tuple[bool, str]:
    settings = settings or VLLMSettings()
    try:
        response = requests.get(f"{settings.base_url.removesuffix('/v1')}/health", timeout=5)
        return response.ok, "Online" if response.ok else f"HTTP {response.status_code}"
    except requests.RequestException as exc: return False, str(exc)

def chat_completion(history: Iterable[dict[str, str]], prompt: str, *, settings: VLLMSettings | None = None,
                    temperature: float = 0.2, max_tokens: int = 300) -> str:
    settings = settings or VLLMSettings()
    payload: dict[str, Any] = {"model": settings.model, "messages": build_messages(history, prompt),
                               "temperature": temperature, "max_tokens": max_tokens}
    try:
        response = requests.post(f"{settings.base_url.rstrip('/')}/chat/completions", json=payload, timeout=settings.timeout_seconds)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
    except (requests.RequestException, KeyError, IndexError, TypeError) as exc:
        raise VLLMError(f"vLLM request failed: {exc}") from exc
    if not content or not content.strip(): raise VLLMError("vLLM returned an empty response.")
    return content.strip()
