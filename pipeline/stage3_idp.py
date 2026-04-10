# pipeline/stage3_idp.py
"""
Stage 3 — Implicit Divergence Probing (IDP).
Adapted from HALUTYPE-IG: runs two contrastive meta-prompts
and measures lexical divergence to surface implicit distress,
sarcasm, and masked emotional signals.
"""

import math
import re
import config
from models.llm_client import LLMClient


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


def _jaccard_divergence(a: str, b: str) -> float:
    """1 - Jaccard similarity. Higher = more divergent."""
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta and not tb:
        return 0.0
    intersection = len(ta & tb)
    union        = len(ta | tb)
    return round(1.0 - (intersection / union), 4)


_EXPLICIT_PROMPT = (
    "Extract only explicitly stated emotions and facts from this message. "
    "Do not infer or assume anything. Message: {text}"
)

_ASSUMPTION_PROMPT = (
    "What is this person most likely actually feeling or implying, "
    "even if they haven't said it directly? Message: {text}"
)


def probe(user_text: str, llm: LLMClient) -> dict:
    """
    Returns:
        {
            "divergence_score": float,   # 0 (identical) → 1 (completely different)
            "implicit_flag":    bool,    # True if divergence exceeds threshold
            "explicit_extract": str,
            "assumption_extract": str,
        }
    """
    explicit   = llm.generate(_EXPLICIT_PROMPT.format(text=user_text),   max_tokens=80)
    assumption = llm.generate(_ASSUMPTION_PROMPT.format(text=user_text), max_tokens=80)

    divergence = _jaccard_divergence(explicit, assumption)

    # Also flag based on V-A heuristic (called from orchestrator, passed in)
    implicit_flag = divergence >= config.IDP_DIVERGENCE_THRESHOLD

    return {
        "divergence_score":   divergence,
        "implicit_flag":      implicit_flag,
        "explicit_extract":   explicit,
        "assumption_extract": assumption,
    }