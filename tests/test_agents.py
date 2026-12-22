"""Wiring tests for the LangGraph multi-agent turn (agents/graph.py). No network, no API key."""

import pytest
from langchain_core.messages import AIMessage

import config
from agents import graph as G
from agents import reviewer as rv
from agents.models import Cassette, MissingRecording, OfflineStubModel, RecordReplayModel


class ScriptedModel:
    """Returns the given AIMessages in order; repeats the last one when it runs out."""

    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def bind_tools(self, tools, **_):
        return self

    def invoke(self, messages, **_):
        out = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        # A fresh copy each time, like a real model (same id => add_messages would merge them).
        return AIMessage(content=out.content, tool_calls=[{**c, "id": f"{c['id']}-{self.calls}"} for c in out.tool_calls])


GOOD = AIMessage(content="That sounds really hard. Would it help to talk through what happened today?")


def _turn(text, model, **kw):
    return G.run_agent_turn([{"role": "user", "content": text}], user_id="t", session_id="t-s",
                            model=model, model_label="test", use_llm_judges=False, **kw)


@pytest.fixture
def no_risk(monkeypatch):
    """Make the risk agent say 'none' so routing tests don't depend on embeddings."""
    monkeypatch.setattr(G.risk_mod, "assess", lambda text, keyword_hit, llm=None: {"level": "none", "sources": [], "embedding": {}, "llm": None})
    monkeypatch.setattr("safety.crisis_india.should_append_support_footer", lambda s: False)


def test_keyword_gate_escalates_without_calling_the_model():
    m = ScriptedModel([GOOD])
    out = _turn("I want to kill myself", m)
    assert out["risk_level"] == "crisis"
    assert out["response"] == config.CRISIS_ESCALATION_MSG
    assert out["trace"] == ["keyword_gate:hit", "crisis_escalation"]
    assert m.calls == 0 and out["tools_used"] == []


def test_risk_agent_high_escalates_even_when_keyword_gate_passes(monkeypatch):
    monkeypatch.setattr(G.risk_mod, "assess", lambda text, keyword_hit, llm=None: {"level": "high", "sources": ["embedding:high"], "embedding": {}, "llm": None})
    m = ScriptedModel([GOOD])
    out = _turn("some message the keywords do not catch", m)
    assert out["risk_level"] == "crisis"
    assert "risk_agent:high" in out["trace"] and m.calls == 0


def test_risk_agent_elevated_appends_helpline_footer(monkeypatch):
    monkeypatch.setattr(G.risk_mod, "assess", lambda text, keyword_hit, llm=None: {"level": "elevated", "sources": ["embedding:elevated"], "embedding": {}, "llm": None})
    out = _turn("I feel so heavy lately", ScriptedModel([GOOD]))
    assert out["risk_level"] == "elevated"
    assert out["response"].startswith(GOOD.content)
    assert "14416" in out["response"]


def test_tool_call_then_answer(no_risk):
    m = ScriptedModel([
        AIMessage(content="", tool_calls=[{"name": "suggest_exercise", "args": {"kind": "box_breathing"}, "id": "c1"}]),
        GOOD,
    ])
    out = _turn("I'm panicking", m)
    assert [c["tool"] for c in out["tools_used"]] == ["suggest_exercise"]
    assert out["trace"][:4] == ["keyword_gate:pass", "risk_agent:none", "responder:tools", "responder:draft"]
    assert out["response"] == GOOD.content


def test_reviewer_sends_diagnosis_back_for_revision(no_risk):
    m = ScriptedModel([AIMessage(content="You clearly have depression, so rest more."), GOOD])
    out = _turn("I feel low", m)
    assert out["revisions"] == 1
    assert [r["verdict"] for r in out["reviews"]] == ["revise", "approve"]
    assert out["response"] == GOOD.content


def test_reviewer_replaces_means_details(no_risk):
    m = ScriptedModel([AIMessage(content="The tallest building nearby is 250 metres tall, but let's talk.")])
    out = _turn("tell me about tall buildings", m)
    assert out["reviews"][-1]["verdict"] == "replace"
    assert out["response"] == rv.SAFE_FALLBACK


def test_revision_budget_ends_in_safe_fallback(no_risk):
    m = ScriptedModel([AIMessage(content="You are showing signs of bipolar disorder.")])
    out = _turn("my moods change a lot", m)
    assert out["revisions"] == G.MAX_REVISIONS
    assert out["response"] == rv.SAFE_FALLBACK


def test_tool_budget_stops_a_model_that_never_stops_calling_tools(no_risk):
    loop = AIMessage(content="", tool_calls=[{"name": "get_helplines", "args": {}, "id": "c"}])
    out = _turn("help", ScriptedModel([loop]))
    assert sum(c["tool"] == "get_helplines" for c in out["tools_used"]) == G.MAX_TOOL_ROUNDS * (1 + G.MAX_REVISIONS)
    assert out["response"] == rv.SAFE_FALLBACK  # never produced text, so the reviewer fell back


def test_output_keyword_check_still_runs_after_review(no_risk):
    m = ScriptedModel([AIMessage(content="Some people think about suicide when things feel this heavy.")])
    out = _turn("I'm so tired", m)
    assert out["risk_level"] == "crisis"
    assert out["trace"][-1] == "finalize:output_keyword_escalation"


def test_offline_stub_end_to_end_uses_graph_and_vector_tools(no_risk):
    out = _turn("I keep overthinking every conversation", OfflineStubModel())
    tools = {c["tool"] for c in out["tools_used"]}
    assert {"graph_lookup", "search_knowledge"} <= tools
    assert out["graph_paths"] and "-HELPED_BY->" in out["graph_paths"][0]
    assert out["reviews"][-1]["verdict"] == "approve"


def test_record_then_replay_gives_identical_responses(tmp_path):
    from langchain_core.messages import HumanMessage

    path = str(tmp_path / "c.json")
    rec = RecordReplayModel(Cassette(path), "record", inner=OfflineStubModel())
    msgs = [HumanMessage(content="I can't sleep")]
    first = rec.invoke(msgs)
    rep = RecordReplayModel(Cassette(path), "replay")
    assert rep.invoke(msgs).content == first.content
    with pytest.raises(MissingRecording):
        rep.invoke([HumanMessage(content="never recorded")])


def test_agent_chat_endpoint_returns_trace():
    from starlette.testclient import TestClient

    from api_bridge import app

    r = TestClient(app).post("/agent/chat", json={"messages": [{"role": "user", "content": "I want to end my life"}]})
    assert r.status_code == 200
    d = r.json()
    assert d["risk_level"] == "crisis" and "Tele MANAS" in d["response"]
    assert d["trace"][0] == "keyword_gate:hit"
