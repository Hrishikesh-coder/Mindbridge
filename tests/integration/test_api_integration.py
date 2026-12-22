"""HTTP API end to end against real Qdrant + Neo4j (LLM stubbed with LLM_BACKEND=mock)."""

import pytest
from starlette.testclient import TestClient



@pytest.fixture
def client():
    import api_bridge

    api_bridge._episodic = None
    return TestClient(api_bridge.app)


def test_health_reports_real_collection(client, clean_qdrant, kb_docs):
    import memory.semantic_store as ss

    ss.SemanticStore().seed(kb_docs)
    body = client.get("/health").json()
    assert body["qdrant"]["points_count"] == len(kb_docs)


def test_chat_injects_qdrant_context(client, clean_qdrant, clean_neo4j, kb_docs):
    # Neutral-toned on purpose: the HTTP path skips retrieval when distress_heavy()
    # fires (sadness/fear/anger with negative valence).
    import memory.semantic_store as ss

    ss.SemanticStore().seed(kb_docs)
    r = client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "Any tips for building a better sleep routine?"}],
            "user_id": "u-int-api",
            "min_context_score": 0.2,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["crisis"] is False
    assert body["qdrant_chunks_used"] >= 1
    assert any("sleep" in s.lower() for s in body["rag_snippets"])


def test_chat_reads_neo4j_episodes(client, clean_qdrant, clean_neo4j):
    """End to end: a turn written in one session is read back as memory in the next one.
    (The old version of this test hand-created Episode nodes the app never wrote; RL-02.)"""
    first = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "Exams are stressing me out."}],
              "user_id": "u-int-ep", "session_id": "sess-ep-1"},
    )
    assert first.status_code == 200 and first.json()["neo4j_episodes_used"] == 0
    r = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "Hi again, exams are next week."}],
              "user_id": "u-int-ep", "session_id": "sess-ep-2"},
    )
    assert r.status_code == 200
    assert r.json()["neo4j_episodes_used"] == 1


def test_chat_records_turn_in_neo4j(client, clean_qdrant, clean_neo4j):
    r = client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "Work has been a lot this week."}],
            "user_id": "u-int-rec",
            "session_id": "sess-int-api",
        },
    )
    assert r.status_code == 200
    with clean_neo4j.session() as s:
        n = s.run("MATCH (t:Turn {session_id:'sess-int-api'}) RETURN count(t) AS c").single()["c"]
    assert n == 1


def test_crisis_short_circuit_skips_stores(client, clean_qdrant, clean_neo4j):
    r = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "I want to end my life"}], "user_id": "u-int-crisis"},
    )
    body = r.json()
    assert body["crisis"] is True
    assert body["qdrant_chunks_used"] == 0 and body["neo4j_episodes_used"] == 0
    assert "14416" in body["response"]


def test_chat_survives_both_stores_down(client, monkeypatch):
    """With Qdrant and Neo4j both unreachable, /chat still answers (no context, no 500)."""
    import config
    import memory.semantic_store as ss

    monkeypatch.setattr(ss, "QDRANT_HOST", "127.0.0.1")
    monkeypatch.setattr(ss, "QDRANT_PORT", 6399)
    monkeypatch.setattr(config, "NEO4J_URI", "bolt://127.0.0.1:7699")
    ss._qdrant = None
    try:
        r = client.post(
            "/chat",
            json={"messages": [{"role": "user", "content": "Rough day at work."}], "user_id": "u-int-down"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["response"]
        assert body["qdrant_chunks_used"] == 0 and body["neo4j_episodes_used"] == 0
    finally:
        ss._qdrant = None
