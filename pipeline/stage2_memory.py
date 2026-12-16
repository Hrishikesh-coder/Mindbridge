# pipeline/stage2_memory.py
"""
Stage 2 — Memory Resolve.
Pulls episodic history and retrieves relevant semantic documents
given the current turn's text and V-A signal.
"""

import config
from memory.episodic_graph  import EpisodicGraph
from memory.semantic_store  import SemanticStore
from memory.procedural_graph import ProceduralGraph


def resolve(
    session_id:  str,
    user_text:   str,
    va_result:   dict,
    episodic:    EpisodicGraph | None = None,
    semantic:    SemanticStore | None = None,
    procedural:  ProceduralGraph | None = None,
) -> dict:
    """
    Returns:
        {
            "episodes":   list[dict],   # recent turns
            "docs":       list[dict],   # top-k retrieved KB docs
            "profile":    dict,         # user's procedural profile
        }
    """
    # 1. pull recent episodic turns
    episodes = episodic.get_recent(session_id, n=config.EPISODE_LOOKBACK) if episodic else []

    # 2. semantic retrieval — bias query with detected emotion
    enriched_query = f"{user_text} [emotion: {va_result.get('emotion', 'neutral')}]"
    docs = semantic.retrieve(enriched_query, top_k=config.MEMORY_TOP_K) if semantic else []

    # 3. procedural profile
    profile = (
        procedural.get_profile(session_id)
        if procedural
        else {"session_id": session_id, "turn_count": 0, "dominant_emotion": "unknown", "top_topics": []}
    )

    return {
        "episodes": episodes,
        "docs":     docs,
        "profile":  profile,
    }