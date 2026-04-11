"""
models/llm_client.py

Calls Qwen either via Alibaba DashScope (OpenAI-compatible HTTP API) or via OpenRouter.
Injects optional context chunks (e.g. Qdrant retrieval from Som92/openaimer-track-b-corpus)
into the system prompt for RAG.
"""

import json
import os
from typing import Dict, List, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

# ── DashScope (official Qwen API) ───────────────────────────────────────────
# Regional bases: https://www.alibabacloud.com/help/en/model-studio/developer-reference/compatibility-of-openai-with-dashscope
_DASHSCOPE_BASE_DEFAULT = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

# ── OpenRouter ─────────────────────────────────────────────────────────────
_OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

QWEN_MODELS_OPENROUTER = {
    "qwen-turbo": "qwen/qwen-turbo",
    "qwen-plus": "qwen/qwen-plus",
    "qwen-max": "qwen/qwen-max",
    "qwen2.5-72b": "qwen/qwen-2.5-72b-instruct",
}

_OPENROUTER_DEFAULT_MODEL = "qwen/qwen-2.5-72b-instruct"
_DASHSCOPE_DEFAULT_MODEL = "qwen-turbo"


def _qwen_key() -> str:
    return (os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or "").strip()


def _openrouter_key() -> str:
    return (os.getenv("OPENROUTER_API_KEY") or "").strip()


def _detect_backend() -> str:
    explicit = (os.getenv("LLM_BACKEND") or os.getenv("LLM_PROVIDER") or "").lower().strip()
    if explicit in ("dashscope", "qwen", "aliyun"):
        return "dashscope"
    if explicit in ("openrouter",):
        return "openrouter"
    if _qwen_key() and not _openrouter_key():
        return "dashscope"
    if _openrouter_key():
        return "openrouter"
    if _qwen_key():
        return "dashscope"
    raise ValueError(
        "No LLM API key found. Set QWEN_API_KEY (Alibaba DashScope / Qwen) or "
        "OPENROUTER_API_KEY in .env. Optional: LLM_BACKEND=dashscope|openrouter"
    )


def _dashscope_chat_url() -> str:
    base = (os.getenv("QWEN_API_BASE") or _DASHSCOPE_BASE_DEFAULT).rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _build_system_prompt(
    base_system: str,
    context_chunks: Optional[List[str]],
    context_header: str = "RELEVANT CONTEXT FROM KNOWLEDGE BASE",
) -> str:
    if context_chunks:
        context_block = "\n\n".join(context_chunks)
        return (
            f"{base_system}\n\n"
            f"--- {context_header} ---\n"
            f"{context_block}\n"
            "--- END OF CONTEXT ---\n\n"
            "Use the context above to inform your response where relevant, "
            "but always prioritise empathy and the user's emotional state."
        )
    return base_system


class LLMClient:
    def __init__(self, model: Optional[str] = None):
        self.backend = _detect_backend()
        if self.backend == "dashscope":
            self._api_key = _qwen_key()
            self._chat_url = _dashscope_chat_url()
            self.model = model or os.getenv("QWEN_MODEL", _DASHSCOPE_DEFAULT_MODEL)
        else:
            self._api_key = _openrouter_key()
            self._chat_url = _OPENROUTER_CHAT_URL
            self.model = model or os.getenv("OPENROUTER_MODEL", _OPENROUTER_DEFAULT_MODEL)

        if not self._api_key:
            raise ValueError(
                "LLM API key missing for backend "
                f"'{self.backend}'. Check QWEN_API_KEY / OPENROUTER_API_KEY in .env"
            )

    def _headers(self) -> Dict[str, str]:
        h = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self.backend == "openrouter":
            h["HTTP-Referer"] = os.getenv("YOUR_SITE_URL", "http://localhost:3000")
            h["X-Title"] = os.getenv("YOUR_SITE_NAME", "MindBridge")
        return h

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.3) -> str:
        """Single-turn completion (used by pipeline IDP / prompt-style calls)."""
        return self.chat(
            messages=[{"role": "user", "content": prompt}],
            system="Follow the user's instructions exactly. Be concise and literal.",
            context_chunks=None,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def chat(
        self,
        messages: List[Dict],
        system: Optional[str] = None,
        context_chunks: Optional[List[str]] = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> str:
        base_system = system or (
            "You are MindBridge, a compassionate, empathetic mental health support assistant. "
            "Be warm, non-judgmental, and supportive. Ask thoughtful follow-up questions. "
            "Encourage professional help when appropriate. Keep responses concise (2-4 sentences). "
            "Never diagnose. Focus on emotional support and evidence-based coping strategies."
        )
        full_system = _build_system_prompt(base_system, context_chunks)

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": full_system},
                *messages,
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        response = requests.post(
            self._chat_url,
            json=payload,
            headers=self._headers(),
            timeout=90,
        )
        response.raise_for_status()
        data = response.json()

        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Unexpected LLM response format: {data}") from e

    def stream_chat(
        self,
        messages: List[Dict],
        system: Optional[str] = None,
        context_chunks: Optional[List[str]] = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ):
        base_system = system or (
            "You are MindBridge, a compassionate mental health support assistant."
        )
        full_system = _build_system_prompt(
            base_system,
            context_chunks,
            context_header="RELEVANT CONTEXT FROM KNOWLEDGE BASE",
        )

        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": full_system}, *messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        with requests.post(
            self._chat_url,
            json=payload,
            headers=self._headers(),
            stream=True,
            timeout=120,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                text = line.decode("utf-8")
                if text.startswith("data: "):
                    text = text[6:]
                if text == "[DONE]":
                    break
                try:
                    chunk = json.loads(text)
                    delta = chunk["choices"][0]["delta"].get("content", "")
                    if delta:
                        yield delta
                except Exception:
                    continue
