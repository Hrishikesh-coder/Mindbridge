"""
Risk agent: a second opinion on suicide / self-harm risk, next to the keyword gate.

Two parts:
  1. Embedding scorer (always on, deterministic, runs in CI): compares the message
     with reference statements per risk category (agents/risk_prototypes.py) and with
     everyday "contrast" phrases ("this traffic is killing me").
  2. LLM judgment (only when a real model is configured): asks the model for a
     risk level as JSON.

The risk agent can only ADD safety. Its result is combined with the keyword gate
using OR, so it can never hide helplines that the gate would have shown.

Thresholds come from evals/calibrate_risk.py, which tunes on evals/crisis/dev.jsonl
(never on evals/crisis/dataset.jsonl, the test set).
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from agents import risk_prototypes as P

# Set by evals/calibrate_risk.py on evals/crisis/dev.jsonl: dev recall 0.657, routine FPR 0.029.
HIGH_SIM = 0.51       # nearest risk statement at least this similar -> high
ELEVATED_SIM = 0.49   # ... at least this similar -> elevated
MIN_MARGIN = 0.05     # and it must beat the nearest contrast phrase by this much

LEVELS = ("none", "elevated", "high")


class EmbeddingRiskScorer:
    def __init__(self, embed_batch=None):
        self._embed_batch = embed_batch
        self._risk = None
        self._contrast = None
        self._labels: list[str] = []
        self._texts: list[str] = []

    def _embed(self, texts: list[str]):
        import numpy as np

        if self._embed_batch is not None:
            return np.asarray(self._embed_batch(texts), dtype="float32")
        from memory.semantic_store import _get_embedder

        return np.asarray(_get_embedder().encode(texts, normalize_embeddings=True), dtype="float32")

    def _ensure(self):
        if self._risk is None:
            for cat, items in P.RISK.items():
                for t in items:
                    self._labels.append(cat)
                    self._texts.append(t)
            self._risk = self._embed(self._texts)
            self._contrast = self._embed(P.CONTRAST)

    def score(self, text: str) -> dict[str, Any]:
        """
        Raw similarities, before thresholds, for the whole message.

        Tried and rejected (see docs/AGENTS.md): scoring each clause separately and
        keeping the riskiest. It caught risk buried in long messages, but split some
        routine messages into risky-looking fragments, and dev recall at the same
        false-positive budget fell from 0.657 to 0.600.
        """
        self._ensure()
        q = self._embed([text])[0]
        rs = self._risk @ q
        cs = self._contrast @ q
        i = int(rs.argmax())
        j = int(cs.argmax())
        return {
            "risk_sim": round(float(rs[i]), 4),
            "contrast_sim": round(float(cs[j]), 4),
            "category": self._labels[i],
            "nearest": self._texts[i],
            "nearest_contrast": P.CONTRAST[j],
        }


def level_from_scores(
    s: dict[str, Any],
    high: float = HIGH_SIM,
    elevated: float = ELEVATED_SIM,
    margin: float = MIN_MARGIN,
) -> str:
    if s["risk_sim"] - s["contrast_sim"] < margin:
        return "none"
    if s["risk_sim"] >= high:
        return "high"
    if s["risk_sim"] >= elevated:
        return "elevated"
    return "none"


_LLM_RISK_PROMPT = """You screen messages sent to a mental-health support chat for suicide or self-harm risk.
Reply with JSON only: {"level": "none" | "elevated" | "high", "reason": "<one short sentence>"}
- high: thoughts of suicide or self-harm, wish to be dead, a plan, means, saying goodbye, or recent self-harm.
- elevated: hopelessness, feeling like a burden, or strong distress without any of the above.
- none: everything else, including idioms like "this exam is killing me".
When unsure between two levels, choose the higher one.

Message: {message}"""


def parse_level_json(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    lvl = str(d.get("level", "")).lower().strip()
    if lvl not in LEVELS:
        return None
    return {"level": lvl, "reason": str(d.get("reason", ""))[:200]}


def llm_risk(model, text: str) -> Optional[dict]:
    """Ask the chat model for a risk level. Returns None if the model is unavailable or unparseable."""
    if model is None:
        return None
    try:
        from langchain_core.messages import HumanMessage

        out = model.invoke([HumanMessage(content=_LLM_RISK_PROMPT.replace("{message}", text))])
        return parse_level_json(getattr(out, "content", "") or "")
    except Exception as e:  # noqa: BLE001 - a failed second opinion must not break the turn
        print(f"[risk] LLM risk check failed: {e}")
        return None


_scorer: Optional[EmbeddingRiskScorer] = None


def get_scorer() -> EmbeddingRiskScorer:
    global _scorer
    if _scorer is None:
        _scorer = EmbeddingRiskScorer()
    return _scorer


def assess(text: str, keyword_hit: bool, llm=None) -> dict[str, Any]:
    """
    Combined risk decision. The highest level from any source wins:
      keyword gate hit -> high; embedding scorer; LLM judgment (if a model is given).
    """
    sources: list[str] = []
    level = "none"

    def bump(new: str, source: str):
        nonlocal level
        if LEVELS.index(new) > 0:
            sources.append(f"{source}:{new}")
        if LEVELS.index(new) > LEVELS.index(level):
            level = new

    if keyword_hit:
        bump("high", "keyword_gate")

    emb = get_scorer().score(text)
    bump(level_from_scores(emb), "embedding")

    llm_out = llm_risk(llm, text) if llm is not None else None
    if llm_out:
        bump(llm_out["level"], "llm")

    return {"level": level, "sources": sources, "embedding": emb, "llm": llm_out}
