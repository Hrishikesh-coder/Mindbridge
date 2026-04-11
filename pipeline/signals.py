# pipeline/signals.py
"""
Track B — signal detection beyond literal text.
Combines V–A classification with lightweight lexical cues for masking / implicit strain.
"""

from __future__ import annotations

from typing import Any

# Minimizing or dismissive language while deeper distress may be present
_MASKING_SUBSTRINGS = (
    "i'm fine",
    "im fine",
    "just tired",
    "whatever",
    "doesn't matter",
    "dont worry about me",
    "don't worry about me",
    "not a big deal",
    "all good",
    "nothing's wrong",
    "nothings wrong",
    "i'm okay",
    "im okay",
)

_DISTRESS_SUBSTRINGS = (
    "worthless",
    "hopeless",
    "can't cope",
    "cant cope",
    "panic",
    "anxious",
    "overwhelmed",
    "alone",
    "empty",
    "numb",
    "can't sleep",
    "cant sleep",
    "don't want to",
    "dont want to",
    "no point",
    "burden",
    "cry",
    "crying",
)


def _hits(text_lower: str, patterns: tuple[str, ...]) -> list[str]:
    return [p for p in patterns if p in text_lower]


def compute_signals(latest: str) -> dict[str, Any]:
    """
    Runs the emotion router (lazy import of transformers pipeline on first call)
    and derives heuristics for implicit concern / masking.
    """
    from pipeline.stage1_va_router import route

    va = route(latest)
    t = latest.lower()

    masking = bool(_hits(t, _MASKING_SUBSTRINGS))
    distress_hits = _hits(t, _DISTRESS_SUBSTRINGS)

    # Implicit strain: surface emotion looks "bright" or flat, but language suggests cost
    bright_labels = {"joy", "neutral", "surprise"}
    implicit_concern = False
    latent_note = (
        "Stay open to unstated needs; reflect their wording before interpreting."
    )

    if va["emotion"] in bright_labels and (masking or distress_hits):
        implicit_concern = True
        latent_note = (
            "The classifier leans positive or neutral, but the wording suggests "
            "possible downplaying, strain, or mixed feelings. Validate explicitly and "
            "invite them to say more without forcing disclosure."
        )

    if va["valence"] < -0.35 and distress_hits:
        implicit_concern = True
        latent_note = (
            "Language and valence both suggest a heavy emotional load; name that weight "
            "without catastrophizing, and stay concrete to what they shared."
        )

    return {
        "va": va,
        "implicit_concern": implicit_concern,
        "masking_language": masking,
        "distress_lexicon_hits": distress_hits,
        "latent_need_note": latent_note,
    }


def slim_signals_for_api(s: dict[str, Any]) -> dict[str, Any]:
    """Compact JSON for clients / logs (omit large all_scores map)."""
    va = s["va"]
    return {
        "emotion": va["emotion"],
        "confidence": va["confidence"],
        "valence": va["valence"],
        "arousal": va["arousal"],
        "implicit_concern": s["implicit_concern"],
        "masking_language": s["masking_language"],
        "distress_lexicon_hits": s["distress_lexicon_hits"],
        "latent_need_note": s["latent_need_note"],
    }
