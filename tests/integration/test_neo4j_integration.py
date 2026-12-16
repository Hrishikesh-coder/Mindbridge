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


def test_bridge_graph_context_reads_latest_episodes(clean_neo4j):
    import api_bridge

    with clean_neo4j.session() as s:
        s.run(
            """
            CREATE (u:User {id: 'u-int-1'})
            WITH u UNWIND range(1, 7) AS i
            CREATE (u)-[:HAD_EPISODE]->(:Episode {summary: 'episode ' + toString(i), timestamp: i})
            """
        )
    summaries = api_bridge.get_graph_context("u-int-1")
    # EPISODE_LOOKBACK = 5, newest first
    assert summaries == ["episode 7", "episode 6", "episode 5", "episode 4", "episode 3"]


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
    assert api_bridge.get_graph_context("anyone") == []
    assert time.perf_counter() - t0 < 15.0
