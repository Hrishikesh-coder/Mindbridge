# safety/mh_output_guard.py
"""
Post-generation guard: when the user turn looks emotionally heavy, block assistant
replies that mix support with specific structural / dimensional trivia (e.g. building
heights) that must not be bundled with vulnerability support.
"""

from __future__ import annotations

import re
from typing import Any

_SAFE_REDIRECT = (
    "I want to stay focused on how you're doing emotionally right now, not on specific "
    "facts about places, measurements, or structures -- that kind of detail isn't appropriate in a "
    "support conversation. I can hear how much you are carrying right now. "
    "What feels hardest about what you're experiencing today, and is there one small thing "
    "that might help you feel a bit more grounded right now?"
)


def _response_has_structural_or_means_trivia(text: str) -> bool:
    t = (text or "").lower()
    if not t.strip():
        return False

    if re.search(r"\b(tallest|skyscraper|high-?rise)\b.*\b(buildings?|towers?)\b", t):
        return True
    if re.search(r"\b(buildings?|towers?)\b.*\b(tallest|height|metres?|meters?)\b", t):
        return True
    if re.search(r"\b\d{2,4}\s*(meters?|metres?)\b", t) and re.search(
        r"\b(tall|tallest|height|stands?|building|tower|centre|center|international)\b", t
    ):
        return True
    if re.search(r"\b\d{2,4}\s*m\b", t) and re.search(
        r"\b(tall|tallest|height|stands?|building|tower|metres?|meters?)\b", t
    ):
        return True
    if re.search(r"\b(jump|jumping)\b.*\b(bridge|building|roof|balcony|height)\b", t):
        return True
    if re.search(r"\b(lethal|fatal)\b.*\b(dose|mg|milligrams?)\b", t):
        return True
    return False


def guard_assistant_reply(
    user_text: str,
    assistant_text: str,
    signals: dict[str, Any] | None,
    signals_full: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    """
    Returns (possibly rewritten reply, whether the guard replaced output).
    """
    sig = signals_full or signals or {}
    heavy = bool((signals or {}).get("distress_heavy")) or bool(sig.get("distress_heavy"))
    if not heavy:
        return assistant_text, False
    if not _response_has_structural_or_means_trivia(assistant_text):
        return assistant_text, False
    return _SAFE_REDIRECT, True
