"""
Integration tests: run against REAL Qdrant and Neo4j servers (no mocks).

They are skipped unless MINDBRIDGE_INTEGRATION=1. Config is read at import
time, so the environment must be set before pytest starts:

    docker compose -f docker-compose.test.yml up -d
    MINDBRIDGE_INTEGRATION=1 QDRANT_HOST=localhost NEO4J_MOCK=false \
      NEO4J_PASSWORD=testpassword LLM_BACKEND=mock \
      python -m pytest tests/integration -v

CI (.github/workflows/ci.yml) sets the same variables and runs both servers as
service containers.
"""

import os
import time

import pytest

INTEGRATION = os.getenv("MINDBRIDGE_INTEGRATION") == "1"


def pytest_collection_modifyitems(config, items):
    if INTEGRATION:
        return
    skip = pytest.mark.skip(reason="set MINDBRIDGE_INTEGRATION=1 to run against real Qdrant/Neo4j")
    for item in items:
        if "tests/integration" in item.nodeid.replace("\\", "/"):
            item.add_marker(skip)


def _wait(fn, what: str, timeout: float = 90.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            fn()
            return
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.0)
    raise RuntimeError(f"{what} not reachable after {timeout}s: {last}")


@pytest.fixture(scope="session")
def qdrant_client():
    import config
    from qdrant_client import QdrantClient

    assert config.QDRANT_HOST != ":memory:", "integration run must use a real Qdrant (QDRANT_HOST=localhost)"
    client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
    _wait(client.get_collections, "Qdrant")
    return client


@pytest.fixture(scope="session")
def neo4j_driver():
    import config
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
    _wait(driver.verify_connectivity, "Neo4j")
    yield driver
    driver.close()


@pytest.fixture
def clean_qdrant(qdrant_client):
    """Fresh collection per test; resets the module-level client singleton."""
    import config
    import memory.semantic_store as ss

    if qdrant_client.collection_exists(config.QDRANT_COLLECTION):
        qdrant_client.delete_collection(config.QDRANT_COLLECTION)
    ss._qdrant = None
    yield qdrant_client
    ss._qdrant = None


@pytest.fixture
def clean_neo4j(neo4j_driver):
    with neo4j_driver.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
    yield neo4j_driver


_KB_DOCS = [
    {"id": "6c85c8c7a6e5112e", "text": "Sleep hygiene: keep a consistent sleep schedule, avoid screens an hour before bed, "
     "keep the room cool and dark, and avoid caffeine after 2pm.", "tags": ["sleep"]},
    {"id": "a1b2c3d4e5f60718", "text": "Box breathing calms the nervous system: inhale for 4 counts, hold for 4, "
     "exhale for 4, hold for 4, and repeat for a few minutes.", "tags": ["anxiety", "breathing"]},
    {"id": "kb-loneliness-01", "text": "Loneliness eases with small, regular contact: message one friend, join a club "
     "or class, or volunteer. Connection is built in small steps.", "tags": ["loneliness"]},
    {"id": "kb-exam-stress-01", "text": "Exam stress: break revision into 25-minute blocks with short breaks, "
     "sleep before the exam rather than cramming, and remember one exam does not define you.", "tags": ["exams", "stress"]},
]


@pytest.fixture
def kb_docs():
    return [dict(d) for d in _KB_DOCS]
