"""Episodic / procedural graphs and bridge graph context against a real Neo4j server."""

import time

import pytest


def test_episodic_graph_uses_real_driver(clean_neo4j):
    from memory.episodic_graph import EpisodicGraph

    eg = EpisodicGraph()
    try:
        assert eg._is_mock is False, "expected a real Neo4j connection (NEO4J_MOCK=false)"
        assert eg._driver is not None
    finally:
        eg.close()


def test_episodic_turns_roundtrip_with_next_edges(clean_neo4j):
    from memory.episodic_graph import EpisodicGraph

    eg = EpisodicGraph()
    try:
        for i, (text, emo) in enumerate(
            [("I feel anxious about exams", "fear"), ("I couldn't sleep", "sadness"), ("A bit better today", "joy")]
        ):
            eg.add_turn("sess-int-1", i, text, emo, -0.2 * i, 0.1)

        recent = eg.get_recent("sess-int-1", n=5)
        assert [r["turn_num"] for r in recent] == [0, 1, 2]
        assert recent[-1]["text"] == "A bit better today"
    finally:
        eg.close()

    with clean_neo4j.session() as s:
        n_edges = s.run(
            "MATCH (:Turn {session_id:$sid})-[r:NEXT]->(:Turn {session_id:$sid}) RETURN count(r) AS c",
            sid="sess-int-1",
        ).single()["c"]
    assert n_edges == 2


def test_episodic_get_recent_respects_limit_and_order(clean_neo4j):
    from memory.episodic_graph import EpisodicGraph

    eg = EpisodicGraph()
    try:
        for i in range(6):
            eg.add_turn("sess-int-2", i, f"turn {i}", "neutral", 0.0, 0.0)
        recent = eg.get_recent("sess-int-2", n=3)
        assert [r["turn_num"] for r in recent] == [3, 4, 5]
    finally:
        eg.close()


def test_procedural_profile_persists_in_graph(clean_neo4j):
    from memory.procedural_graph import ProceduralGraph

    pg = ProceduralGraph()
    try:
        assert pg._is_mock is False
        pg.update("sess-int-3", "sadness", ["sleep"])
        pg.update("sess-int-3", "sadness", ["work"])
        pg.update("sess-int-3", "fear", [])
        profile = pg.get_profile("sess-int-3")
    finally:
        pg.close()

    assert profile["turn_count"] == 3
    assert profile["dominant_emotion"] == "sadness"
    assert profile["emotion_history"] == {"sadness": 2, "fear": 1}


def test_cross_session_history_roundtrip_in_neo4j(clean_neo4j):
    """
    Replaces a test that hand-created (User)-[:HAD_EPISODE]->(Episode) nodes. The app
    never wrote those, so the test passed while the feature was dead (docs/REVIEW_LOG.md, RL-02).
    This test goes through the same write path /chat uses.
    """
    from memory.episodic_graph import EpisodicGraph

    eg = EpisodicGraph()
    try:
        eg.add_turn("old-1", 0, "exams went badly", "sadness", -0.7, -0.4, user_id="u-int-1")
        eg.add_turn("old-1", 1, "slept a bit better", "neutral", 0.0, 0.0, user_id="u-int-1")
        eg.add_turn("other-user", 0, "not mine", "joy", 0.8, 0.6, user_id="u-int-2")
        eg.add_turn("new-1", 0, "hi again", "neutral", 0.0, 0.0, user_id="u-int-1")
        rows = eg.get_user_history("u-int-1", exclude_session_id="new-1")
    finally:
        eg.close()
    assert [r["text"] for r in rows] == ["exams went badly", "slept a bit better"]


def test_procedural_topics_persist_in_neo4j(clean_neo4j):
    """RL-01: topic tags used to be dropped when a real Neo4j was used."""
    from memory.procedural_graph import ProceduralGraph

    pg = ProceduralGraph()
    try:
        pg.update("sess-int-topics", "sadness", ["sleep", "work"])
        pg.update("sess-int-topics", "fear", ["sleep"])
        profile = pg.get_profile("sess-int-topics")
    finally:
        pg.close()
    assert profile["top_topics"][0] == "sleep" and set(profile["top_topics"]) == {"sleep", "work"}


def test_knowledge_graph_neo4j_matches_in_memory(clean_neo4j):
    """GraphRAG: Cypher traversal and the in-process graph must rank strategies identically."""
    from memory import knowledge_graph as kgm

    spec = kgm.load_graph_spec()
    mem = kgm.KnowledgeGraph(spec=spec)
    neo = kgm.KnowledgeGraph(backend=kgm.Neo4jGraphBackend(spec, driver=clean_neo4j), spec=spec)
    for text, emo in [("I keep having panic attacks before exams", "fear"),
                      ("my grandmother died and I can't stop crying", "sadness"),
                      ("my parents are pressuring me about my career", "anger")]:
        links = mem.link(text, emo)
        a = [(r["id"], r["score"]) for r in mem.retrieve(text, emo, top_k=8, links=links)]
        b = [(r["id"], r["score"]) for r in neo.retrieve(text, emo, top_k=8, links=links)]
        assert a == b, text
    with clean_neo4j.session() as s:
        n = s.run("MATCH (:Concern)-[h:HELPED_BY]->(:Strategy) RETURN count(h) AS c").single()["c"]
    assert n == sum(len(st["helps"]) for st in spec["strategies"])


def test_unreachable_neo4j_falls_back_to_mock(monkeypatch):
    """Null-object fallback: a dead graph store means in-process memory, not a failed turn."""
    import config
    from memory.episodic_graph import EpisodicGraph

    monkeypatch.setattr(config, "NEO4J_URI", "bolt://127.0.0.1:7699")  # nothing listens here

    t0 = time.perf_counter()
    eg = EpisodicGraph()
    eg.add_turn("sess-dead", 0, "hello", "neutral", 0.0, 0.0)
    assert eg._is_mock is True
    assert eg.get_recent("sess-dead") and eg.get_recent("sess-dead")[0]["text"] == "hello"
    assert time.perf_counter() - t0 < 15.0


def test_bridge_graph_context_empty_when_neo4j_down(monkeypatch):
    import config
    import api_bridge

    monkeypatch.setattr(config, "NEO4J_URI", "bolt://127.0.0.1:7699")
    t0 = time.perf_counter()
    assert api_bridge.get_graph_context("unknown-user", "s") == []
    assert time.perf_counter() - t0 < 15.0
