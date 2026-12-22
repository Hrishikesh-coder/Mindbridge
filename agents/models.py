"""
Chat models for the agents.

AGENT_LLM chooses the model:
  auto     (default) live model if an API key is set, otherwise the offline stub
  live     Qwen through OpenRouter or DashScope, via langchain-openai's ChatOpenAI
           (both expose an OpenAI-compatible API with tool calling)
  offline  OfflineStubModel: deterministic, no network. It exists to test the graph's
           wiring (routing, tool execution, review loop). It is NOT a model, and any
           number measured with it says nothing about model quality.
  record:<file>  run the live model and save every response to <file>
  replay:<file>  answer from <file> only; fail on any request that was not recorded

record/replay is how CI runs model evals without an API key: record once with a key,
commit the cassette, and CI replays the exact same responses.

Every model here is used through two calls: .bind_tools(tools) and .invoke(messages).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Optional

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage


# ── Live model ─────────────────────────────────────────────────────────────

def _live_model():
    from langchain_openai import ChatOpenAI

    from models.llm_client import (
        _DASHSCOPE_DEFAULT_MODEL,
        _OPENROUTER_DEFAULT_MODEL,
        _dashscope_chat_url,
        _detect_backend,
        _openrouter_key,
        _qwen_key,
    )

    backend = _detect_backend()
    if backend == "openrouter":
        return ChatOpenAI(
            model=os.getenv("AGENT_MODEL") or os.getenv("OPENROUTER_MODEL", _OPENROUTER_DEFAULT_MODEL),
            api_key=_openrouter_key(),
            base_url="https://openrouter.ai/api/v1",
            temperature=0.3,
            timeout=60,
            max_retries=2,
        )
    if backend == "dashscope":
        return ChatOpenAI(
            model=os.getenv("AGENT_MODEL") or os.getenv("QWEN_MODEL", _DASHSCOPE_DEFAULT_MODEL),
            api_key=_qwen_key(),
            base_url=_dashscope_chat_url().removesuffix("/chat/completions"),
            temperature=0.3,
            timeout=60,
            max_retries=2,
        )
    raise RuntimeError("AGENT_LLM=live needs OPENROUTER_API_KEY or QWEN_API_KEY")


def has_live_key() -> bool:
    from models.llm_client import _openrouter_key, _qwen_key

    return bool(_openrouter_key() or _qwen_key())


# ── Offline stub ───────────────────────────────────────────────────────────

class OfflineStubModel:
    """
    Fixed policy, for wiring tests and keyless local runs:
      first call      -> calls graph_lookup and search_knowledge (+ suggest_exercise on
                         panic/anxiety words) if those tools are bound
      after tools     -> a short reply built from the first retrieved strategy
      unbound .invoke -> {"level": "none"} style JSON for judge prompts
    """

    name = "offline-stub"

    def __init__(self, tool_names: Optional[list[str]] = None):
        self.tool_names = tool_names or []

    def bind_tools(self, tools, **_):
        return OfflineStubModel([getattr(t, "name", str(t)) for t in tools])

    def invoke(self, messages: list[BaseMessage], **_) -> AIMessage:
        if not self.tool_names:
            return AIMessage(content='{"level": "none", "verdict": "approve", "reason": "offline stub"}')

        user = next((m.content for m in reversed(messages) if m.type == "human"), "")
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if not tool_msgs:
            calls = []
            if "graph_lookup" in self.tool_names:
                calls.append({"name": "graph_lookup", "args": {"situation": user}, "id": "stub-1"})
            if "search_knowledge" in self.tool_names:
                calls.append({"name": "search_knowledge", "args": {"query": user}, "id": "stub-2"})
            if "suggest_exercise" in self.tool_names and re.search(r"panic|anxious|anxiety|breathe", user.lower()):
                calls.append({"name": "suggest_exercise", "args": {"kind": "box_breathing"}, "id": "stub-3"})
            if calls:
                return AIMessage(content="", tool_calls=calls)

        idea = ""
        for m in tool_msgs:
            hit = re.search(r"\] (.+?\.)", str(m.content))
            if hit:
                idea = hit.group(1)
                break
        reply = "Thank you for telling me this; it sounds like a lot to carry."
        if idea:
            reply += f" One thing that sometimes helps: {idea}"
        reply += " What feels hardest about it right now?"
        return AIMessage(content=reply)


# ── Record / replay ────────────────────────────────────────────────────────

def _key(messages: list[BaseMessage], tool_names: list[str]) -> str:
    """Stable key for a request: message types, text and tool calls (without random ids)."""
    norm = []
    for m in messages:
        row: dict[str, Any] = {"t": m.type, "c": m.content if isinstance(m.content, str) else json.dumps(m.content)}
        if getattr(m, "tool_calls", None):
            row["tc"] = [{"n": c["name"], "a": c["args"]} for c in m.tool_calls]
        norm.append(row)
    blob = json.dumps({"m": norm, "tools": sorted(tool_names)}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def _dump(msg: AIMessage) -> dict:
    return {
        "content": msg.content if isinstance(msg.content, str) else json.dumps(msg.content),
        "tool_calls": [{"name": c["name"], "args": c["args"], "id": c.get("id") or f"call_{i}"} for i, c in enumerate(msg.tool_calls or [])],
    }


def _load(d: dict) -> AIMessage:
    return AIMessage(content=d["content"], tool_calls=d["tool_calls"])


class Cassette:
    def __init__(self, path: str):
        self.path = path
        self.data: dict[str, dict] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1, ensure_ascii=False, sort_keys=True)


class MissingRecording(KeyError):
    pass


class RecordReplayModel:
    def __init__(self, cassette: Cassette, mode: str, inner=None, tool_names=None, bound=None):
        self.cassette, self.mode, self.inner = cassette, mode, inner
        self.tool_names = tool_names or []
        self._bound = bound  # inner model with tools bound
        self.name = f"{mode}:{os.path.basename(cassette.path)}"

    def bind_tools(self, tools, **kw):
        bound = self.inner.bind_tools(tools, **kw) if self.inner is not None else None
        return RecordReplayModel(self.cassette, self.mode, self.inner, [t.name for t in tools], bound)

    def invoke(self, messages, **kw):
        k = _key(messages, self.tool_names)
        if self.mode == "replay":
            if k not in self.cassette.data:
                raise MissingRecording(f"no recording for request {k} in {self.cassette.path}")
            return _load(self.cassette.data[k])
        model = self._bound or self.inner
        out = model.invoke(messages, **kw)
        self.cassette.data[k] = _dump(out)
        self.cassette.save()
        return out


# ── Factory ────────────────────────────────────────────────────────────────

def get_chat_model(spec: Optional[str] = None):
    """Return (model, label). See module docstring for AGENT_LLM values."""
    spec = (spec or os.getenv("AGENT_LLM") or "auto").strip()
    if spec == "auto":
        spec = "live" if has_live_key() and os.getenv("LLM_BACKEND", "").lower() != "mock" else "offline"
    if spec == "offline":
        return OfflineStubModel(), "offline-stub"
    if spec == "live":
        m = _live_model()
        return m, f"live:{m.model_name}"
    if spec.startswith("record:"):
        m = _live_model()
        return RecordReplayModel(Cassette(spec[7:]), "record", inner=m), f"record:{m.model_name}"
    if spec.startswith("replay:"):
        path = spec[7:]
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return RecordReplayModel(Cassette(path), "replay"), f"replay:{os.path.basename(path)}"
    raise ValueError(f"unknown AGENT_LLM value: {spec}")
