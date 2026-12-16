"""Semantic store against a real Qdrant server."""

import time

import pytest



def test_store_connects_to_real_server_not_memory(clean_qdrant):
    import memory.semantic_store as ss
    from qdrant_client import QdrantClient

    client = ss._get_qdrant()
    assert isinstance(client, QdrantClient)
    # The collection must have been created on the server, not in-process.
    assert clean_qdrant.collection_exists(ss.QDRANT_COLLECTION)


def test_seed_accepts_dataset_hash_ids_and_preserves_them(clean_qdrant, kb_docs):
    """Regression: hash IDs like '6c85c8c7a6e5112e' were rejected by Qdrant with HTTP 400."""
    import memory.semantic_store as ss

    stored = ss.SemanticStore().seed(kb_docs)
    assert stored == len(kb_docs)
    assert ss.collection_info()["points_count"] == len(kb_docs)

    docs = ss.SemanticStore().retrieve("I keep waking up at 3am and can't fall back asleep", top_k=2, score_threshold=0.0)
    assert docs, "retrieval returned nothing from a seeded collection"
    assert docs[0]["id"] == "6c85c8c7a6e5112e"


def test_reseeding_same_ids_is_idempotent(clean_qdrant, kb_docs):
    import memory.semantic_store as ss

    ss.SemanticStore().seed(kb_docs)
    ss.SemanticStore().seed(kb_docs)
    assert ss.collection_info()["points_count"] == len(kb_docs)


def test_search_similar_returns_relevant_text(clean_qdrant, kb_docs):
    """Regression: client.search() no longer exists; the old code silently returned []."""
    import memory.semantic_store as ss

    ss.SemanticStore().seed(kb_docs)
    chunks = ss.search_similar("my heart races before presentations, how do I calm down", top_k=1, score_threshold=0.0)
    assert len(chunks) == 1
    assert "breathing" in chunks[0].lower()


def test_score_threshold_filters_unrelated_queries(clean_qdrant, kb_docs):
    import memory.semantic_store as ss

    ss.SemanticStore().seed(kb_docs)
    assert ss.search_similar("quarterly tax filing deadline for LLPs", top_k=3, score_threshold=0.6) == []


def test_unreachable_qdrant_degrades_to_empty_without_hanging(monkeypatch, clean_qdrant):
    """Null-object fallback: a dead vector store yields no context, not an error or a hang."""
    import memory.semantic_store as ss

    monkeypatch.setattr(ss, "QDRANT_HOST", "127.0.0.1")
    monkeypatch.setattr(ss, "QDRANT_PORT", 6399)  # nothing listens here
    ss._qdrant = None

    t0 = time.perf_counter()
    assert ss.SemanticStore().retrieve("anything at all") == []
    assert ss.search_similar("anything at all") == []
    assert "error" in ss.collection_info()
    assert time.perf_counter() - t0 < 10.0
