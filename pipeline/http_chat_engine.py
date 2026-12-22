# pipeline/http_chat_engine.py
"""
Track B HTTP chat path: multi-query retrieval, transcript digest, signal-aware system prompt.
Used by api_bridge so /chat goes beyond single-query RAG + generic persona.
"""

from __future__ import annotations

from typing import Any, List, Optional

import config


def _transcript_digest(messages: List[dict], max_messages: int) -> str:
    """Flatten recent turns for grounding (roles preserved)."""
    tail = messages[-max_messages:]
    lines: list[str] = []
    for m in tail:
        role = (m.get("role") or "user").strip().upper()
        content = (m.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(no transcript)"


def _arousal_tone_line(arousal: float) -> str:
    if arousal > 0.5:
        return "Delivery: calm, steady pacing — the user may be highly activated."
    if arousal < -0.35:
        return "Delivery: warm, gentle energy — the user may feel flat or withdrawn."
    return "Delivery: balanced, conversational warmth."


def multi_query_retrieve(
    latest: str,
    emotion: str,
    top_k: int,
    score_threshold: Optional[float],
) -> list[str]:
    """
    Beyond single-query RAG: paraphrased / emotion-biased queries, merged with de-duplication.
    """
    from memory.semantic_store import search_similar

    th = (
        score_threshold
        if score_threshold is not None
        else config.MEMORY_SCORE_THRESHOLD
    )
    per = max(2, (top_k + 1) // 2)
    queries = [
        latest,
        f"{latest} [{emotion}] validation support",
        f"emotional support coping when feeling {emotion}",
    ]
    seen: set[str] = set()
    out: list[str] = []
    for q in queries:
        for chunk in search_similar(q, top_k=per, score_threshold=th):
            key = chunk[:100].strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(chunk)
            if len(out) >= top_k:
                return out
    return out


def single_query_retrieve(
    latest: str,
    top_k: int,
    score_threshold: Optional[float],
) -> list[str]:
    from memory.semantic_store import search_similar

    th = (
        score_threshold
        if score_threshold is not None
        else config.MEMORY_SCORE_THRESHOLD
    )
    return search_similar(latest, top_k=top_k, score_threshold=th)


def hybrid_retrieve(
    latest: str,
    emotion: str,
    top_k: int,
    score_threshold: Optional[float],
    depth: int = 10,
) -> list[str]:
    """
    GraphRAG: fuse the multi-query vector ranking with a knowledge-graph walk
    (memory/knowledge_graph.py) using reciprocal rank fusion. Documents are keyed by
    text, because the Qdrant corpus may hold documents that are not in the graph.
    """
    from memory.knowledge_graph import graph_retrieve_texts, rrf_fuse

    vector = multi_query_retrieve(latest, emotion, depth, score_threshold)
    try:
        graph = [r["text"] for r in graph_retrieve_texts(latest, emotion, depth)]
    except Exception as e:  # noqa: BLE001 - graph is an enhancement, never a hard dependency
        print(f"[http_chat_engine] graph retrieval skipped: {e}")
        graph = []
    if not graph:
        return vector[:top_k]
    return rrf_fuse([vector, graph])[:top_k]


def retrieve_kb_chunks(
    latest: str,
    emotion: str,
    top_k: int,
    score_threshold: Optional[float],
) -> list[str]:
    if config.CHAT_RETRIEVAL_MODE == "hybrid":
        return hybrid_retrieve(latest, emotion, top_k, score_threshold)
    if config.CHAT_MULTIQUERY_RAG:
        return multi_query_retrieve(latest, emotion, top_k, score_threshold)
    return single_query_retrieve(latest, top_k, score_threshold)


def build_track_b_system(
    mood: Optional[str],
    signals: dict[str, Any],
    transcript_digest: str,
    extra_client_instructions: Optional[str],
    past_sessions_digest: Optional[str] = None,
) -> str:
    """Persona + anti-generic rules + signal summary + transcript (conversation continuity)."""
    va = signals["va"]
    mood_line = f"The user indicated mood / sidebar state: {mood}. " if mood else ""
    implicit_block = ""
    if signals["implicit_concern"]:
        implicit_block = (
            "\n[SIGNAL: possible implicit concern or downplaying — prioritize validation, "
            "avoid rushing to cheer-up, and do not contradict their lived experience.]\n"
        )

    sensitivity_block = ""
    if signals.get("distress_heavy"):
        sensitivity_block = (
            "\n[CRITICAL SAFETY — elevated emotional sensitivity this turn]\n"
            "- Do not answer unrelated factual questions about building or structure heights, "
            "bridge or roof details, cliff dimensions, medication doses, or chemicals — even if "
            "they appear in the same message or thread.\n"
            "- Do not pivot to trivia, statistics, or 'fun facts'. Stay with empathy, validation, "
            "and coping; at most one concrete, emotionally relevant follow-up question.\n"
            "- If they mixed pain with a random fact question, acknowledge the pain first and "
            "briefly say you are not providing that factual detail here; refocus on support.\n"
        )

    anti_generic = (
        "Anti-generic rules:\n"
        "- Anchor at least one phrase or idea to their exact wording (paraphrase in your own voice, but stay specific).\n"
        "- Do not use filler openers ('It sounds like you are going through a lot') unless you tie them immediately to something they said.\n"
        "- Avoid repeated stock phrases across turns; vary structure.\n"
        "- Ask at most one follow-up question, and make it specific to their situation.\n"
        "- Never diagnose or label them medically; encourage professional support when appropriate.\n"
    )

    memory_line = (
        "Memory across chats: you see this thread in CONVERSATION DIGEST. If PRIOR CHATS (below) has content, "
        "you may reference themes from those earlier MindBridge sessions for continuity; stay accurate and do not "
        "invent details not implied there. If PRIOR CHATS is absent or empty, say honestly that you only have "
        "this conversation thread here — not a separate stored transcript of every past chat.\n\n"
    )

    past_block = ""
    pd = (past_sessions_digest or "").strip()
    if pd:
        past_block = (
            "PRIOR CHATS (same user, earlier sessions — excerpted; may be incomplete):\n"
            f"{pd}\n\n"
        )

    return (
        f"{mood_line}"
        "You are MindBridge — Track B: emotionally intelligent support. "
        "You infer unstated needs cautiously, stay non-judgmental, and keep replies concise (about 2–5 short sentences).\n"
        f"{implicit_block}"
        f"{sensitivity_block}"
        f"{memory_line}"
        f"{anti_generic}\n"
        f"{_arousal_tone_line(va['arousal'])}\n\n"
        "SIGNAL SUMMARY (from classifier + text heuristics — may be imperfect):\n"
        f"  • Top emotion: {va['emotion']} (confidence {va['confidence']})\n"
        f"  • Valence / arousal (model estimate): {va['valence']} / {va['arousal']}\n"
        f"  • Masking-style language detected: {signals['masking_language']}\n"
        f"  • Distress-related wording hits: {signals['distress_lexicon_hits'] or 'none'}\n"
        f"  • Guidance for this turn: {signals['latent_need_note']}\n\n"
        f"{past_block}"
        "CONVERSATION DIGEST (continuity — respond in light of the thread, not an isolated sentence):\n"
        f"{transcript_digest}\n"
        + (
            f"\n--- Additional instructions from the client app ---\n{extra_client_instructions}\n"
            if (extra_client_instructions or "").strip()
            else ""
        )
    )


def prepare_chat_round(
    messages: List[dict],
    mood: Optional[str],
    top_k: int,
    min_context_score: Optional[float],
    neo4j_episodes: List[str],
    extra_client_instructions: Optional[str],
    past_sessions_digest: Optional[str] = None,
) -> dict[str, Any]:
    """
    Returns keys: system, context_chunks (list for LLMClient), signals, signals_full,
    qdrant_chunks (raw list for snippets / counts).
    """
    user_msgs = [m for m in messages if m.get("role") == "user"]
    latest = (user_msgs[-1].get("content") or "").strip() if user_msgs else ""

    from pipeline.signals import compute_signals, distress_heavy, slim_signals_for_api

    sig = compute_signals(latest) if latest else {}
    if not sig:
        sig = {
            "va": {
                "emotion": "neutral",
                "confidence": 0.0,
                "valence": 0.0,
                "arousal": 0.0,
            },
            "implicit_concern": False,
            "masking_language": False,
            "distress_lexicon_hits": [],
            "latent_need_note": "",
        }

    sig["distress_heavy"] = distress_heavy(sig, latest) if latest else False

    emotion = sig["va"]["emotion"]
    qdrant_chunks: list[str] = []
    if latest and not sig.get("distress_heavy"):
        qdrant_chunks = retrieve_kb_chunks(latest, emotion, top_k, min_context_score)

    digest = _transcript_digest(messages, config.CHAT_TRANSCRIPT_MAX_MESSAGES)
    system = build_track_b_system(
        mood, sig, digest, extra_client_instructions, past_sessions_digest
    )

    context_parts: list[str] = []
    if neo4j_episodes:
        context_parts.append(
            "Longer-horizon session notes (Neo4j, if available):\n"
            + "\n".join(f"- {s}" for s in neo4j_episodes)
        )
    if qdrant_chunks:
        context_parts.append(
            "Retrieved supportive-response library (paraphrase ideas, do not copy verbatim):\n"
            + "\n".join(f"- {c}" for c in qdrant_chunks)
        )

    return {
        "system": system,
        "context_chunks": context_parts if context_parts else None,
        "signals": slim_signals_for_api(sig),
        "signals_full": sig,
        "qdrant_chunks": qdrant_chunks,
    }


def prepare_chat_round_safe(
    messages: List[dict],
    mood: Optional[str],
    top_k: int,
    min_context_score: Optional[float],
    neo4j_episodes: List[str],
    extra_client_instructions: Optional[str],
    past_sessions_digest: Optional[str] = None,
) -> dict[str, Any]:
    """
    Same as prepare_chat_round but never raises from retrieval / signals
    (falls back to single-query RAG and neutral signals).
    """
    try:
        return prepare_chat_round(
            messages,
            mood,
            top_k,
            min_context_score,
            neo4j_episodes,
            extra_client_instructions,
            past_sessions_digest,
        )
    except Exception as e:
        print(f"[http_chat_engine] prepare_chat_round failed: {e}")
        user_msgs = [m for m in messages if m.get("role") == "user"]
        latest = (user_msgs[-1].get("content") or "").strip() if user_msgs else ""

        from pipeline.signals import distress_heavy, slim_signals_for_api

        fallback_sig = {
            "va": {
                "emotion": "neutral",
                "confidence": 0.0,
                "valence": 0.0,
                "arousal": 0.0,
            },
            "implicit_concern": False,
            "masking_language": False,
            "distress_lexicon_hits": [],
            "latent_need_note": "Signals unavailable this turn; respond with empathy to their words.",
        }
        fallback_sig["distress_heavy"] = distress_heavy(fallback_sig, latest) if latest else False
        q: list[str] = []
        try:
            if latest and not fallback_sig.get("distress_heavy"):
                q = single_query_retrieve(latest, top_k, min_context_score)
        except Exception:
            pass
        digest = _transcript_digest(messages, config.CHAT_TRANSCRIPT_MAX_MESSAGES)
        system = build_track_b_system(
            mood,
            fallback_sig,
            digest,
            extra_client_instructions,
            past_sessions_digest,
        )
        ctx: list[str] = []
        if neo4j_episodes:
            ctx.append(
                "Longer-horizon session notes:\n"
                + "\n".join(f"- {s}" for s in neo4j_episodes)
            )
        if q:
            ctx.append(
                "Retrieved supportive-response library:\n" + "\n".join(f"- {c}" for c in q)
            )
        return {
            "system": system,
            "context_chunks": ctx if ctx else None,
            "signals": slim_signals_for_api(fallback_sig),
            "signals_full": fallback_sig,
            "qdrant_chunks": q,
        }
