"""Tests for bugs found while reviewing the codebase (see docs/REVIEW_LOG.md)."""

import importlib
import sys

from starlette.testclient import TestClient


def test_va_router_falls_back_when_transformers_is_missing(monkeypatch):
    # RL-03: a top-level `from transformers import pipeline` made the module fail to import.
    monkeypatch.setitem(sys.modules, "transformers", None)
    import pipeline.stage1_va_router as r

    r = importlib.reload(r)
    r._classifier = None
    out = r.route("I feel so sad and hopeless")
    assert out["emotion"] == "sadness" and out["confidence"] == 0.5
    monkeypatch.undo()
    importlib.reload(r)


def test_cross_session_memory_comes_from_the_episodic_graph():
    # RL-02: get_graph_context queried (User)-[:HAD_EPISODE]->(Episode) nodes nobody wrote.
    import api_bridge
    from memory.episodic_graph import get_episodic_graph

    get_episodic_graph().add_turn("old-session", 0, "my exams went badly", "sadness", -0.7, -0.4, user_id="mem-user")
    ctx = api_bridge.get_graph_context("mem-user", "new-session")
    assert any("my exams went badly" in c for c in ctx)
    assert api_bridge.get_graph_context("mem-user", "old-session") == []  # current session excluded
    assert api_bridge.get_graph_context("default", "x") == []  # anonymous users never share memory


def test_stream_runs_output_guard_and_sends_replace_event(monkeypatch):
    # RL-04: /chat/stream imported the output guard and safety check but never called them.
    import api_bridge

    class Leaky:
        model = "leaky"

        async def astream_chat(self, **_):
            for t in ["I'm sorry you feel hopeless. ", "The tallest tower here is 300 metres tall."]:
                yield t

    monkeypatch.setattr(api_bridge, "get_llm", lambda: Leaky())
    r = TestClient(api_bridge.app).post("/chat/stream", json={"messages": [{"role": "user", "content": "I feel hopeless and alone"}]})
    assert "event: replace" in r.text
    replaced = r.text.split("event: replace", 1)[1]
    assert "metres" not in replaced and "[DONE]" in replaced


def test_conversation_logs_are_off_by_default(tmp_path, monkeypatch):
    # RL-05: raw user messages were written to disk by default.
    import config
    from memory import conversation_logger as cl

    assert config.CONVERSATION_LOG_ENABLED is False and config.COUNSEL_EVAL_LOG_ENABLED is False
    log = tmp_path / "log.json"
    monkeypatch.setenv("CONVERSATION_LOG_PATH", str(log))
    cl.append_chat_turn(session_id="s", user_id="u", user_message="private", assistant_message="ok",
                        crisis=False, model="m", signals=None, qdrant_chunks_used=0, neo4j_episodes_used=0)
    assert not log.exists()
