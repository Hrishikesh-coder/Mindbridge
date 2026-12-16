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


def probe(
    user_text: str,
    llm: LLMClient | None = None,
    va_result: dict | None = None,
    use_llm: bool = False,
) -> dict:
    """
    Evaluates implicit emotional divergence / masking language.
    By default (use_llm=False), uses fast, sub-millisecond local heuristics
    (matching Russell's circumplex V-A + masking lexicon) to satisfy the sub-1200ms latency budget.
    If use_llm=True and llm is provided, executes dual-prompt contrastive extraction.
    """
    if use_llm and llm is not None:
        explicit = llm.generate(_EXPLICIT_PROMPT.format(text=user_text), max_tokens=80)
        assumption = llm.generate(_ASSUMPTION_PROMPT.format(text=user_text), max_tokens=80)
        divergence = _jaccard_divergence(explicit, assumption)
        implicit_flag = divergence >= config.IDP_DIVERGENCE_THRESHOLD
        return {
            "divergence_score": divergence,
            "implicit_flag": implicit_flag,
            "explicit_extract": explicit,
            "assumption_extract": assumption,
        }

    # Fast heuristic path: sub-millisecond local detection
    from pipeline.signals import _MASKING_SUBSTRINGS, _DISTRESS_SUBSTRINGS, _hits

    t = user_text.lower()
    masking_hits = _hits(t, _MASKING_SUBSTRINGS)
    distress_hits = _hits(t, _DISTRESS_SUBSTRINGS)

    valence = float(va_result.get("valence", 0.0)) if va_result else 0.0
    emotion = str(va_result.get("emotion", "neutral")).lower() if va_result else "neutral"

    # Surface positive/flat emotion masking deeper pain
    bright_labels = {"joy", "neutral", "surprise"}
    is_masked = bool(emotion in bright_labels and (masking_hits or distress_hits))
    is_strained = bool(valence < config.VA_IMPLICIT_DISTRESS_VALENCE and distress_hits)

    implicit_flag = is_masked or is_strained
    divergence_score = 0.65 if implicit_flag else (0.25 if (masking_hits or distress_hits) else 0.0)

    explicit_note = f"Stated emotion: {emotion}" if va_result else "Literal text"
    assumption_note = (
        f"Masking detected ({', '.join(masking_hits)})"
        if masking_hits
        else ("Distress lexicon hit" if distress_hits else "Aligned affect")
    )

    return {
        "divergence_score": divergence_score,
        "implicit_flag": implicit_flag,
        "explicit_extract": explicit_note,
        "assumption_extract": assumption_note,
    }