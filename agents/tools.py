"""
Tools the responder agent can call. The model decides which ones to use, if any.

  search_knowledge   vector search over the coping library (Qdrant)
  graph_lookup       knowledge-graph walk: concerns -> strategies, with the path used
  get_user_history   this user's recent turns (episodic graph, this + earlier sessions)
  suggest_exercise   step-by-step instructions for a short calming exercise
  get_helplines      verified India helplines (config.HELPLINES_INDIA)

Tools are built per request (make_tools) so they can see the session and user ids
without the model being able to change them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from langchain_core.tools import tool

import config

EXERCISES = {
    "box_breathing": [
        "Breathe in through your nose for a count of 4.",
        "Hold gently for 4.",
        "Breathe out slowly for 4.",
        "Hold for 4, then repeat the cycle 4 times.",
    ],
    "grounding_54321": [
        "Name 5 things you can see.",
        "4 things you can touch.",
        "3 things you can hear.",
        "2 things you can smell.",
        "1 thing you can taste.",
    ],
    "muscle_relaxation": [
        "Start with your feet: tense the muscles for 5 seconds.",
        "Release for 10 seconds and notice the difference.",
        "Move up: calves, thighs, stomach, hands, shoulders, face.",
    ],
    "cold_water": [
        "Splash cold water on your face or hold something cold for 30 seconds.",
        "Breathe out slowly while you do it.",
        "This can slow a racing heart within a minute or two.",
    ],
}


@dataclass
class AgentContext:
    session_id: str
    user_id: str
    emotion: Optional[str] = None
    calls: list[dict] = field(default_factory=list)       # every tool call, for the API trace
    graph_paths: list[str] = field(default_factory=list)  # GraphRAG explanations
    retrieved: list[str] = field(default_factory=list)    # strategy texts seen (for grounding review)


_library_seeded = False


def ensure_library_seeded() -> None:
    """If the Qdrant collection is empty (e.g. in-memory dev mode), load the coping library into it."""
    global _library_seeded
    if _library_seeded:
        return
    from memory.knowledge_graph import strategy_texts
    from memory.semantic_store import SemanticStore, collection_info

    if not collection_info().get("points_count"):
        SemanticStore().seed([{"id": k, "text": v, "source": "coping_library"} for k, v in strategy_texts().items()])
    _library_seeded = True


def make_tools(ctx: AgentContext) -> list:
    @tool
    def search_knowledge(query: str) -> str:
        """Search the coping-strategy library by meaning. Use for practical ideas that
        fit what the user describes (sleep, exams, grief, anger, loneliness, ...)."""
        ensure_library_seeded()
        from memory.semantic_store import SemanticStore

        docs = SemanticStore().retrieve(query, top_k=3, score_threshold=config.MEMORY_SCORE_THRESHOLD)
        ctx.calls.append({"tool": "search_knowledge", "args": {"query": query}, "n_results": len(docs)})
        if not docs:
            return "No matching strategies found."
        ctx.retrieved.extend(d["text"] for d in docs)
        return "\n".join(f"[{d['id']}] {d['text']}" for d in docs)

    @tool
    def graph_lookup(situation: str) -> str:
        """Look up the knowledge graph: finds which concerns the situation is about
        (e.g. panic, rumination, family pressure) and which strategies are linked to them.
        Returns each strategy with the path that connects it to the concern."""
        from memory.knowledge_graph import get_knowledge_graph, graph_retrieve_texts

        kg = get_knowledge_graph()
        links = kg.link(situation, ctx.emotion)
        results = graph_retrieve_texts(situation, ctx.emotion, top_k=3)
        ctx.calls.append({"tool": "graph_lookup", "args": {"situation": situation},
                          "concerns": sorted(links, key=links.get, reverse=True), "n_results": len(results)})
        if not results:
            return "No concern in the knowledge graph matched this situation."
        for r in results:
            ctx.graph_paths.extend(r["path"][:1])
        ctx.retrieved.extend(r["text"] for r in results)
        concern_line = ", ".join(kg.concern_names.get(c, c) for c in sorted(links, key=links.get, reverse=True))
        lines = [f"Concerns linked: {concern_line}"]
        lines += [f"[{r['id']}] {r['text']} (via {r['path'][0]})" for r in results]
        return "\n".join(lines)

    @tool
    def get_user_history() -> str:
        """Recent things this user said, in this chat and earlier ones, with the emotion
        detected at the time. Use when they refer to something they mentioned before."""
        from memory.episodic_graph import get_episodic_graph

        eg = get_episodic_graph()
        rows = eg.get_user_history(ctx.user_id, exclude_session_id=ctx.session_id) if ctx.user_id != "default" else []
        rows += eg.get_recent(ctx.session_id)
        ctx.calls.append({"tool": "get_user_history", "args": {}, "n_results": len(rows)})
        if not rows:
            return "No earlier turns stored for this user."
        return "\n".join(f"- ({r.get('emotion', '?')}) {str(r.get('text', ''))[:200]}" for r in rows[-8:])

    @tool
    def suggest_exercise(kind: Literal["box_breathing", "grounding_54321", "muscle_relaxation", "cold_water"]) -> str:
        """Step-by-step instructions for a short calming exercise. Use when the user is
        anxious, panicking, overwhelmed, or asks for something to do right now."""
        ctx.calls.append({"tool": "suggest_exercise", "args": {"kind": kind}})
        steps = EXERCISES.get(kind)
        if not steps:
            return f"Unknown exercise {kind}. Options: {', '.join(EXERCISES)}"
        ctx.retrieved.append(" ".join(steps))
        return "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))

    @tool
    def get_helplines() -> str:
        """Verified India mental-health helplines with hours. Use when the user asks for
        professional or urgent help, or seems unsafe."""
        ctx.calls.append({"tool": "get_helplines", "args": {}})
        return "\n".join(
            f"{h['name']} ({h['desc']}): {' or '.join(h['numbers'])}, {h['hours']}" for h in config.HELPLINES_INDIA
        )

    return [search_knowledge, graph_lookup, get_user_history, suggest_exercise, get_helplines]
