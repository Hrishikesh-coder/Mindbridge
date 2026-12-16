# memory/episodic_graph.py
"""
Episodic memory — stores every conversation turn as a node
with temporal edges in Neo4j.

In dev mode (USE_MOCK=True), uses a plain Python list
so you don't need a running Neo4j instance.
"""

import os
import config

USE_MOCK = os.getenv("NEO4J_MOCK", "true").lower() == "true"

try:
    from neo4j import GraphDatabase
    _HAS_NEO4J = True
except ImportError:
    _HAS_NEO4J = False


class EpisodicGraph:

    def __init__(self):
        self._store: list[dict] = []
        self._driver = None
        self._is_mock = USE_MOCK or not _HAS_NEO4J

        if not self._is_mock:
            try:
                self._driver = GraphDatabase.driver(
                    config.NEO4J_URI,
                    auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
                )
                self._init_schema()
            except Exception as e:
                print(f"[EpisodicGraph] Failed to connect to Neo4j, falling back to mock: {e}")
                self._is_mock = True
                self._driver = None

    # ── Schema ──────────────────────────────────────────

    def _init_schema(self):
        with self._driver.session() as s:
            s.run("CREATE CONSTRAINT IF NOT EXISTS FOR (t:Turn) REQUIRE t.id IS UNIQUE")

    # ── Write ───────────────────────────────────────────

    def add_turn(
        self,
        session_id: str,
        turn_num:   int,
        user_text:  str,
        emotion:    str,
        valence:    float,
        arousal:    float,
    ) -> None:
        if self._is_mock:
            self._store.append({
                "session_id": session_id,
                "turn":       turn_num,
                "text":       user_text,
                "emotion":    emotion,
                "valence":    valence,
                "arousal":    arousal,
            })
            return

        with self._driver.session() as s:
            s.run(
                """
                MERGE (t:Turn {id: $id})
                SET   t.session_id = $session_id,
                      t.turn_num   = $turn_num,
                      t.text       = $text,
                      t.emotion    = $emotion,
                      t.valence    = $valence,
                      t.arousal    = $arousal
                """,
                id=f"{session_id}_{turn_num}",
                session_id=session_id,
                turn_num=turn_num,
                text=user_text,
                emotion=emotion,
                valence=valence,
                arousal=arousal,
            )
            # link to previous turn
            if turn_num > 0:
                s.run(
                    """
                    MATCH (prev:Turn {id: $prev_id}), (curr:Turn {id: $curr_id})
                    MERGE (prev)-[:NEXT]->(curr)
                    """,
                    prev_id=f"{session_id}_{turn_num - 1}",
                    curr_id=f"{session_id}_{turn_num}",
                )

    # ── Read ────────────────────────────────────────────

    def get_recent(self, session_id: str, n: int = config.EPISODE_LOOKBACK) -> list[dict]:
        if self._is_mock:
            relevant = [e for e in self._store if e["session_id"] == session_id]
            return relevant[-n:]

        with self._driver.session() as s:
            result = s.run(
                """
                MATCH (t:Turn {session_id: $session_id})
                RETURN t ORDER BY t.turn_num DESC LIMIT $n
                """,
                session_id=session_id,
                n=n,
            )
            rows = [dict(r["t"]) for r in result]
            return list(reversed(rows))

    def close(self):
        if not self._is_mock and self._driver:
            self._driver.close()