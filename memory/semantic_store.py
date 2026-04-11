"""
memory/semantic_store.py

Vector store using Qdrant — matches config.py exactly.

Responsibilities:
  1. Lazy-load the sentence-transformer embedder (all-MiniLM-L6-v2, 384-dim)
  2. Lazy-init the Qdrant client and create the collection if it doesn't exist
  3. search_similar(query, top_k) → List[str]  — used by api_bridge for RAG
  4. store_texts(texts)                         — used by seed_knowledge.py

Qdrant modes (controlled by QDRANT_HOST in config.py / .env):
  ":memory:"   → in-process, ephemeral (great for dev/testing, no install needed)
  "localhost"  → persistent local Qdrant server  (run: docker run -p 6333:6333 qdrant/qdrant)
  "https://xxx.cloud.qdrant.io" → Qdrant Cloud (set QDRANT_API_KEY in .env)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from typing import List, Optional
from config import (
    QDRANT_HOST,
    QDRANT_PORT,
    QDRANT_COLLECTION,
    EMBEDDER_MODEL,
    EMBED_DIM,
    MEMORY_TOP_K,
)

# ── Singletons ─────────────────────────────────────────────────────────────
_embedder = None
_qdrant   = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        print(f"[SemanticStore] Loading embedder: {EMBEDDER_MODEL}")
        _embedder = SentenceTransformer(EMBEDDER_MODEL)
        print("[SemanticStore] Embedder ready.")
    return _embedder


def _get_qdrant():
    global _qdrant
    if _qdrant is not None:
        return _qdrant

    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    # ── Choose connection mode ──────────────────────────────────────────────
    if QDRANT_HOST == ":memory:":
        print("[SemanticStore] Qdrant: in-memory mode (ephemeral)")
        client = QdrantClient(":memory:")
    elif QDRANT_HOST.startswith("https://"):
        # Qdrant Cloud
        api_key = os.getenv("QDRANT_API_KEY", "")
        print(f"[SemanticStore] Qdrant: cloud @ {QDRANT_HOST}")
        client = QdrantClient(url=QDRANT_HOST, api_key=api_key)
    else:
        # Local persistent server
        print(f"[SemanticStore] Qdrant: local @ {QDRANT_HOST}:{QDRANT_PORT}")
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    # ── Ensure collection exists ────────────────────────────────────────────
    existing = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION not in existing:
        print(f"[SemanticStore] Creating collection '{QDRANT_COLLECTION}' ({EMBED_DIM}-dim cosine)")
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )
    else:
        print(f"[SemanticStore] Collection '{QDRANT_COLLECTION}' already exists.")

    _qdrant = client
    return _qdrant


# ── Public API ─────────────────────────────────────────────────────────────

def embed_text(text: str) -> List[float]:
    """Embed a single string → 384-dim float list."""
    model = _get_embedder()
    return model.encode(text, normalize_embeddings=True).tolist()


def search_similar(
    query: str,
    top_k: int = MEMORY_TOP_K,
    score_threshold: float = 0.35,
) -> List[str]:
    """
    Embed `query`, search Qdrant, return top-k text chunks above threshold.
    Returns [] gracefully if Qdrant is unavailable.
    """
    try:
        client  = _get_qdrant()
        vector  = embed_text(query)

        results = client.search(
            collection_name=QDRANT_COLLECTION,
            query_vector=vector,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )

        chunks = []
        for hit in results:
            text = hit.payload.get("text") or hit.payload.get("content", "")
            if text:
                chunks.append(text)

        if chunks:
            print(f"[SemanticStore] Found {len(chunks)} relevant chunks (query: '{query[:50]}...')")
        else:
            print(f"[SemanticStore] No chunks above threshold {score_threshold}")

        return chunks

    except Exception as e:
        print(f"[SemanticStore] Search failed: {e}")
        return []


def store_texts(
    texts: List[str],
    metadata_list: Optional[List[dict]] = None,
    batch_size: int = 64,
) -> int:
    """
    Embed and store a list of text strings into Qdrant.
    Returns the number of successfully stored items.

    metadata_list: optional list of dicts (same length as texts),
                   merged into each point's payload.
    """
    from qdrant_client.models import PointStruct
    import uuid

    client   = _get_qdrant()
    embedder = _get_embedder()
    stored   = 0

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        batch_meta  = (metadata_list or [{}] * len(texts))[i : i + batch_size]

        vectors = embedder.encode(
            batch_texts,
            normalize_embeddings=True,
            show_progress_bar=len(batch_texts) > 10,
        ).tolist()

        points = []
        for text, vector, meta in zip(batch_texts, vectors, batch_meta):
            payload = {"text": text}
            if meta:
                payload.update(meta)
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload=payload,
                )
            )

        client.upsert(collection_name=QDRANT_COLLECTION, points=points)
        stored += len(points)
        print(f"[SemanticStore] Stored {stored}/{len(texts)} chunks...")

    return stored


def store_text(text: str, metadata: Optional[dict] = None) -> bool:
    """Convenience wrapper to store a single text string."""
    n = store_texts([text], [metadata or {}])
    return n == 1


def collection_info() -> dict:
    """Return basic stats about the collection."""
    try:
        client = _get_qdrant()
        info = client.get_collection(QDRANT_COLLECTION)
        # qdrant-client ≥1.9 renamed vectors_count → points_count
        # support both old and new attribute names safely
        points = (
            getattr(info, "points_count", None)
            or getattr(info, "vectors_count", None)
            or 0
        )
        return {
            "collection": QDRANT_COLLECTION,
            "points_count": points,
            "status": str(info.status),
        }
    except Exception as e:
        return {"error": str(e)}