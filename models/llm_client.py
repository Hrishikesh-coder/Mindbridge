"""
models/llm_client.py

Calls Qwen via OpenRouter with an optional context block
(vector search results from Neo4j) injected into the system prompt.
"""

import os
import requests
from typing import List, Dict, Optional
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_URL     = "https://openrouter.ai/api/v1/chat/completions"

# Qwen model IDs available on OpenRouter — swap freely
QWEN_MODELS = {
    "qwen-turbo":  "qwen/qwen-turbo",           # fast, cheap
    "qwen-plus":   "qwen/qwen-plus",             # balanced
    "qwen-max":    "qwen/qwen-max",              # most capable
    "qwen2.5-72b": "qwen/qwen-2.5-72b-instruct",# open-weights
}

DEFAULT_MODEL = "qwen/qwen-2.5-72b-instruct"


class LLMClient:
    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        if not OPENROUTER_API_KEY:
            raise ValueError("OPENROUTER_API_KEY not set in .env")

    def chat(
        self,
        messages: List[Dict],          # [{"role": "user"|"assistant", "content": "..."}]
        system: Optional[str] = None,  # system prompt
        context_chunks: Optional[List[str]] = None,  # Neo4j vector results
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> str:
        """
        Send a chat request to Qwen via OpenRouter.
        If context_chunks are provided they are injected into the system prompt
        so the model can ground its answer in your Neo4j knowledge base.
        """

        # Build system prompt
        base_system = system or (
            "You are MindBridge, a compassionate, empathetic mental health support assistant. "
            "Be warm, non-judgmental, and supportive. Ask thoughtful follow-up questions. "
            "Encourage professional help when appropriate. Keep responses concise (2-4 sentences). "
            "Never diagnose. Focus on emotional support and evidence-based coping strategies."
        )

        if context_chunks:
            context_block = "\n\n".join(context_chunks)
            full_system = (
                f"{base_system}\n\n"
                "--- RELEVANT CONTEXT FROM KNOWLEDGE BASE ---\n"
                f"{context_block}\n"
                "--- END OF CONTEXT ---\n\n"
                "Use the context above to inform your response where relevant, "
                "but always prioritise empathy and the user's emotional state."
            )
        else:
            full_system = base_system

        # Build payload
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": full_system},
                *messages,
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.getenv("YOUR_SITE_URL", "http://localhost:3000"),
            "X-Title":      os.getenv("YOUR_SITE_NAME", "MindBridge"),
        }

        response = requests.post(
            OPENROUTER_URL,
            json=payload,
            headers=headers,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()

        # Extract reply text
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Unexpected OpenRouter response format: {data}") from e


    def stream_chat(
        self,
        messages: List[Dict],
        system: Optional[str] = None,
        context_chunks: Optional[List[str]] = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ):
        """
        Generator that yields text tokens as they stream from the API.
        Use this if you want to stream responses to the frontend.
        """
        base_system = system or (
            "You are MindBridge, a compassionate mental health support assistant."
        )
        if context_chunks:
            context_block = "\n\n".join(context_chunks)
            full_system = (
                f"{base_system}\n\n"
                "--- RELEVANT CONTEXT FROM KNOWLEDGE BASE ---\n"
                f"{context_block}\n"
                "--- END OF CONTEXT ---\n\n"
                "Use the context above to inform your response where relevant."
            )
        else:
            full_system = base_system

        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": full_system}, *messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.getenv("YOUR_SITE_URL", "http://localhost:3000"),
            "X-Title":      os.getenv("YOUR_SITE_NAME", "MindBridge"),
        }

        with requests.post(OPENROUTER_URL, json=payload, headers=headers, stream=True, timeout=60) as r:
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
                    import json
                    chunk = json.loads(text)
                    delta = chunk["choices"][0]["delta"].get("content", "")
                    if delta:
                        yield delta
                except Exception:
                    continue