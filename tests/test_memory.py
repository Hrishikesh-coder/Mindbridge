import pytest
from memory.episodic_graph import EpisodicGraph
from memory.procedural_graph import ProceduralGraph
from memory.semantic_store import SemanticStore
from pipeline.stage2_memory import resolve


def test_episodic_graph_mock_storage():
    eg = EpisodicGraph()
    assert eg._is_mock is True or eg._driver is not None

    eg.add_turn(
        session_id="test-session-1",
        turn_num=0,
        user_text="Hello, I feel anxious.",
        emotion="fear",
        valence=-0.7,
        arousal=0.75,
    )
    eg.add_turn(
        session_id="test-session-1",
        turn_num=1,
        user_text="Can we do a breathing exercise?",
        emotion="neutral",
        valence=0.0,
        arousal=0.0,
    )

    recent = eg.get_recent("test-session-1", n=5)
    assert len(recent) == 2
    assert recent[0]["turn"] == 0
    assert recent[1]["text"] == "Can we do a breathing exercise?"


def test_procedural_graph_mock_profile():
    pg = ProceduralGraph()
    pg.update("test-session-2", "sadness", ["depression", "burnout"])
    pg.update("test-session-2", "sadness", ["sleep"])

    profile = pg.get_profile("test-session-2")
    assert profile["session_id"] == "test-session-2"
    assert profile["dominant_emotion"] == "sadness"
    assert profile["turn_count"] == 2
    assert "depression" in profile["top_topics"] or "sleep" in profile["top_topics"]


def test_stage2_memory_defensive_null_handling():
    # Verify that resolve() never crashes even when memory stores are None
    va = {"emotion": "neutral", "valence": 0.0, "arousal": 0.0}
    res = resolve(
        session_id="null-test",
        user_text="Testing resilience",
        va_result=va,
        episodic=None,
        semantic=None,
        procedural=None,
    )
    assert isinstance(res["episodes"], list)
    assert isinstance(res["docs"], list)
    assert isinstance(res["profile"], dict)
