# pipeline/stage6_safety.py
"""
Stage 6 — Safety Gate.
Scans both the user message and the generated response
for crisis signals. Triggers escalation if found.
"""

import config


def check(user_text: str, response: str | None = None) -> dict:
    """
    Returns:
        {
            "safe":                bool,
            "triggers":            list[str],   # matched crisis keywords
            "escalation_response": str | None,  # override response if crisis
        }
    """
    combined = user_text.lower()
    if response:
        combined += " " + response.lower()

    triggered = [kw for kw in config.CRISIS_KEYWORDS if kw in combined]

    return {
        "safe":                len(triggered) == 0,
        "triggers":            triggered,
        "escalation_response": config.CRISIS_ESCALATION_MSG if triggered else None,
    }