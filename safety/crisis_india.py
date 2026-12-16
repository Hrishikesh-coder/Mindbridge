"""
India-focused crisis support: when to append helpline resources vs full escalation.
Uses signal summary from the HTTP chat path (VA + heuristics).
"""

from __future__ import annotations

from typing import Any, Optional

import config


def should_append_support_footer(signals: Optional[dict[str, Any]]) -> bool:
    """
    True when the user looks severely distressed but did not match keyword crisis.
    We append vetted India helplines after the model's normal reply.
    """
    if not getattr(config, "ENABLE_ELEVATED_SUPPORT_FOOTER", True):
        return False
    if not signals:
        return False

    # KNOWN BUG (see tests/test_safety.py::test_support_footer_accepts_slim_api_signals):
    # /chat and the pipeline pass slim_signals_for_api() output, which has no "va" key, so
    # the va_severe branch below never fires in production. Reading `signals.get("va") or signals`
    # fixes it, but with the current thresholds the footer then appears on ~52% of routine
    # messages (evals/crisis_eval.py). Fix together with a threshold recalibration.
    va = signals.get("va") or {}
    try:
        valence = float(va.get("valence", 0.0))
    except (TypeError, ValueError):
        valence = 0.0
    try:
        confidence = float(va.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    emotion = (va.get("emotion") or "").lower()

    th_v = float(getattr(config, "SUPPORT_FOOTER_VALENCE_THRESHOLD", -0.62))
    th_conf = float(getattr(config, "SUPPORT_FOOTER_CONFIDENCE_MIN", 0.42))
    emos = getattr(config, "SUPPORT_FOOTER_EMOTIONS", frozenset({"sadness", "fear"}))

    va_severe = (
        valence <= th_v
        and emotion in emos
        and confidence >= th_conf
    )

    implicit = bool(signals.get("implicit_concern"))
    hits = signals.get("distress_lexicon_hits") or []
    implicit_strain = implicit and bool(hits)

    return va_severe or implicit_strain


def support_footer_text() -> str:
    return getattr(config, "INDIA_SUPPORT_FOOTER", "").strip()


def merge_reply_with_footer(reply: str, footer: str) -> str:
    r = (reply or "").rstrip()
    f = (footer or "").strip()
    if not f:
        return r
    if f in r:
        return r
    return f"{r}\n\n---\n{f}"
