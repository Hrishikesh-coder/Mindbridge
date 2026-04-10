# memory/semantic_store.py
"""
Semantic memory — dense vector store of coping strategies,
therapeutic frameworks, and support documents.
Backed by Qdrant.
"""

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter,
    FieldCondition, MatchAny,
)
import config
from models.embedder import Embedder


class SemanticStore:

    def __init__(self, embedder: Embedder):
        self.embedder = embedder

        if config.QDRANT_HOST == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(
                host=config.QDRANT_HOST,
                port=config.QDRANT_PORT,
            )

        self._ensure_collection()

    def _ensure_collection(self):
        existing = [c.name for c in self.client.get_collections().collections]
        if config.QDRANT_COLLECTION not in existing:
            self.client.create_collection(
                collection_name=config.QDRANT_COLLECTION,
                vectors_config=VectorParams(
                    size=config.EMBED_DIM,
                    distance=Distance.COSINE,
                ),
            )

    # ── Seeding ─────────────────────────────────────────

    def seed(self, documents: list[dict]) -> None:
        """Upsert all documents. Safe to call multiple times."""
        points = [
            PointStruct(
                id=i,
                vector=self.embedder.encode(doc["text"]),
                payload=doc,
            )
            for i, doc in enumerate(documents)
        ]
        self.client.upsert(
            collection_name=config.QDRANT_COLLECTION,
            points=points,
        )

    # ── Retrieval ───────────────────────────────────────

    def retrieve(
        self,
        query:   str,
        top_k:   int = config.MEMORY_TOP_K,
        tags:    list[str] | None = None,
    ) -> list[dict]:
        """
        Hybrid retrieval: dense cosine similarity.
        Optionally filter by tags (e.g. ['CBT', 'anxiety']).
        """
        
        encoded = self.embedder.encode(query)
        vec = encoded.tolist() if hasattr(encoded, 'tolist') else list(encoded)

        query_filter = None
        if tags:
            query_filter = Filter(
                must=[FieldCondition(key="tags", match=MatchAny(any=tags))]
            )

        response = self.client.query_points(
            collection_name=config.QDRANT_COLLECTION,
            query=vec,
            limit=top_k,
            query_filter=query_filter,  # correct param name
            with_payload=True,          # explicitly request payload
        )

        hits = response.points  # ← this was the missing piece

        return [
            {
                "text":  h.payload["text"],
                "score": round(h.score, 4),
                "tags":  h.payload.get("tags", []),
                "id":    h.payload.get("id", ""),
            }
            for h in hits
        ]