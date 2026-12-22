# memory/procedural_graph.py
"""
Procedural memory — tracks recurring user patterns:
avoidance triggers, preferred coping styles, emotional vocabulary.
Stored as a simple dict (mock) or Neo4j property graph (prod).
"""

import os
import config
from collections import defaultdict, Counter

USE_MOCK = os.getenv("NEO4J_MOCK", "true").lower() == "true"

try:
    from neo4j import GraphDatabase
    _HAS_NEO4J = True
except ImportError:
    _HAS_NEO4J = False


class ProceduralGraph:

    def __init__(self):
        self._profiles: dict[str, dict] = defaultdict(
            lambda: {"emotions": Counter(), "topics": Counter(), "turn_count": 0}
        )
        self._driver = None
        self._is_mock = USE_MOCK or not _HAS_NEO4J

        if not self._is_mock:
            try:
                self._driver = GraphDatabase.driver(
                    config.NEO4J_URI,
                    auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
                )
            except Exception as e:
                print(f"[ProceduralGraph] Failed to connect to Neo4j, falling back to mock: {e}")
                self._is_mock = True
                self._driver = None

    # ── Update ──────────────────────────────────────────

    def update(
        self,
        session_id: str,
        emotion:    str,
        tags:       list[str],
    ) -> None:
        if self._is_mock:
            p = self._profiles[session_id]
            p["emotions"][emotion] += 1
            for tag in tags:
                p["topics"][tag] += 1
            p["turn_count"] += 1
            return

        with self._driver.session() as s:
            s.run(
                """
                MERGE (u:UserProfile {session_id: $sid})
                SET u.turn_count = coalesce(u.turn_count, 0) + 1
                """,
                sid=session_id,
            )
            s.run(
                """
                MERGE (u:UserProfile {session_id: $sid})
                MERGE (e:Emotion {label: $emotion})
                MERGE (u)-[r:EXPRESSED]->(e)
                SET r.count = coalesce(r.count, 0) + 1
                """,
                sid=session_id,
                emotion=emotion,
            )
            # Topic tags were previously only counted in mock mode, so top_topics was
            # always missing with a real Neo4j. Store them as MENTIONED edges.
            for tag in tags:
                s.run(
                    """
                    MERGE (u:UserProfile {session_id: $sid})
                    MERGE (t:Topic {label: $tag})
                    MERGE (u)-[r:MENTIONED]->(t)
                    SET r.count = coalesce(r.count, 0) + 1
                    """,
                    sid=session_id,
                    tag=tag,
                )

    # ── Read ────────────────────────────────────────────

    def get_profile(self, session_id: str) -> dict:
        if self._is_mock:
            p = self._profiles[session_id]
            dominant_emotion = (
                p["emotions"].most_common(1)[0][0]
                if p["emotions"] else "unknown"
            )
            top_topics = [t for t, _ in p["topics"].most_common(3)]
            return {
                "session_id":       session_id,
                "turn_count":       p["turn_count"],
                "dominant_emotion": dominant_emotion,
                "top_topics":       top_topics,
                "emotion_history":  dict(p["emotions"]),
            }

        with self._driver.session() as s:
            result = s.run(
                """
                MATCH (u:UserProfile {session_id: $sid})
                OPTIONAL MATCH (u)-[r:EXPRESSED]->(e:Emotion)
                RETURN u.turn_count AS turn_count,
                       collect({emotion: e.label, count: r.count}) AS emotions
                """,
                sid=session_id,
            )
            row = result.single()
            if not row:
                return {"session_id": session_id, "turn_count": 0, "top_topics": []}
            # OPTIONAL MATCH yields one {emotion: null} entry when there are no edges.
            emotions = sorted(
                [e for e in row["emotions"] if e.get("emotion")],
                key=lambda x: x["count"],
                reverse=True,
            )
            topics = s.run(
                """
                MATCH (:UserProfile {session_id: $sid})-[r:MENTIONED]->(t:Topic)
                RETURN t.label AS label ORDER BY r.count DESC LIMIT 3
                """,
                sid=session_id,
            )
            return {
                "session_id":       session_id,
                "turn_count":       row["turn_count"],
                "dominant_emotion": emotions[0]["emotion"] if emotions else "unknown",
                "top_topics":       [t["label"] for t in topics],
                "emotion_history":  {e["emotion"]: e["count"] for e in emotions},
            }

    def close(self):
        if not self._is_mock and self._driver:
            self._driver.close()