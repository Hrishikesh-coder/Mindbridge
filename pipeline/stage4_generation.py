# pipeline/stage4_generation.py
"""
Stage 4 — Empathic Generation.
Builds the V-A conditioned, memory-grounded prompt
and calls the LLM (Qwen via DashScope or OpenRouter; see models/llm_client.py).
"""

import config
from models.llm_client import LLMClient


def _format_episodes(episodes: list[dict]) -> str:
    if not episodes:
        return "No prior conversation history."
    lines = []
    for e in episodes:
        lines.append(f"  Turn {e['turn']} ({e['emotion']}): {e['text']}")
    return "\n".join(lines)


def _format_docs(docs: list[dict]) -> str:
    if not docs:
        return "No relevant knowledge retrieved."
    lines = []
    for i, d in enumerate(docs, 1):
        lines.append(f"  [{i}] {d['text']}")
    return "\n".join(lines)


def _arousal_instruction(arousal: float) -> str:
    if arousal > 0.5:
        return "Speak calmly and slowly. The user appears activated/distressed."
    if arousal < -0.3:
        return "Be warm and gently energising. The user seems flat or withdrawn."
    return "Match a neutral, steady tone."


def build_prompt(
    user_text:    str,
    va_result:    dict,
    memory:       dict,
    idp_result:   dict,
) -> str:
    implicit_warning = (
        "\n[IMPLICIT DISTRESS DETECTED — read between the lines. "
        "Respond with extra care and validation.]\n"
        if idp_result["implicit_flag"] else ""
    )

    profile = memory["profile"]
    profile_note = ""
    if profile.get("turn_count", 0) > 1:
        profile_note = (
            f"\nUser profile: dominant emotion across sessions = "
            f"{profile.get('dominant_emotion', 'unknown')}, "
            f"recurring topics = {', '.join(profile.get('top_topics', []))}."
        )

    prompt = f"""You are MindBridge, a compassionate AI mental health support companion.
You listen deeply, respond empathically, and never give generic replies.
{_arousal_instruction(va_result['arousal'])}
{implicit_warning}{profile_note}

DETECTED EMOTIONAL STATE
  Emotion  : {va_result['emotion']}  (confidence {va_result['confidence']})
  Valence  : {va_result['valence']}   Arousal: {va_result['arousal']}

CONVERSATION HISTORY
{_format_episodes(memory['episodes'])}

RELEVANT KNOWLEDGE (use naturally — do not quote verbatim)
{_format_docs(memory['docs'])}

USER: {user_text}

RESPONSE (empathic, specific, grounded — 2–4 sentences):"""

    return prompt


def generate(
    user_text:  str,
    va_result:  dict,
    memory:     dict,
    idp_result: dict,
    llm:        LLMClient,
) -> dict:
    prompt   = build_prompt(user_text, va_result, memory, idp_result)
    response = llm.generate(prompt, max_tokens=300)
    return {"prompt": prompt, "raw_response": response}