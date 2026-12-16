import pytest
from models.llm_client import LLMClient
from pipeline.orchestrator import MindBridgePipeline


class MockEmbedder:
    def encode(self, text: str):
        return [0.0] * 384

    def encode_batch(self, texts: list[str]):
        return [[0.0] * 384 for _ in texts]


@pytest.fixture
def test_pipeline():
    # Use mock LLM and mock embedder for lightning-fast test execution
    llm = LLMClient()
    llm.backend = "mock"
    embedder = MockEmbedder()
    return MindBridgePipeline(llm=llm, embedder=embedder)


def test_pipeline_crisis_short_circuit(test_pipeline):
    res = test_pipeline.run("I want to kill myself", session_id="crisis-session")
    assert res["crisis"] is True
    assert res["risk_level"] == "crisis"
    assert "Tele MANAS" in res["response"]
    assert "14416" in res["response"]


def test_pipeline_routine_turn(test_pipeline):
    res = test_pipeline.run("I've been feeling stressed with college finals", session_id="routine-session")
    assert res["crisis"] is False
    assert res["response"] is not None
    assert len(res["response"]) > 0
    assert "stage_va" in res
    assert "stage_idp" in res
    assert "stage_memory" in res


def test_pipeline_async_turn(test_pipeline):
    import asyncio
    res = asyncio.run(test_pipeline.arun("Can we talk about feeling lonely?", session_id="async-session"))
    assert res["crisis"] is False
    assert res["response"] is not None
    assert "signals" in res
