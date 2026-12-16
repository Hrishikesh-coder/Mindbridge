import pytest
from starlette.testclient import TestClient
from api_bridge import app


@pytest.fixture
def client():
    return TestClient(app)


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert "service" in data


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_chat_crisis_short_circuit(client):
    payload = {
        "messages": [
            {"role": "user", "content": "I can't go on, I want to kill myself"}
        ],
        "user_id": "test-user-crisis",
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["crisis"] is True
    assert data["risk_level"] == "crisis"
    assert "Tele MANAS" in data["response"]
    assert "14416" in data["response"]


def test_chat_routine_response(client):
    payload = {
        "messages": [
            {"role": "user", "content": "I am having trouble sleeping lately."}
        ],
        "user_id": "test-user-routine",
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["crisis"] is False
    assert len(data["response"]) > 0
    assert "signals" in data


def test_chat_stream_crisis(client):
    payload = {
        "messages": [
            {"role": "user", "content": "I want to suicide"}
        ],
        "user_id": "test-user-stream-crisis",
    }
    response = client.post("/chat/stream", json=payload)
    assert response.status_code == 200
    text = response.text
    assert "Tele MANAS" in text
    assert "[DONE]" in text
