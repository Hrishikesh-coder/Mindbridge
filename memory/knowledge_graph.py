"""
memory/knowledge_graph.py

Coping knowledge graph + graph retrieval (GraphRAG).

Schema (data/knowledge_graph.json):

    (:Emotion)-[:SIGNALS {weight}]->(:Concern)-[:HELPED_BY {weight}]->(:Strategy)-[:USES]->(:Technique)

Retrieval, in three steps:
  1. Link the user's message to Concern nodes: cosine similarity between the message
     embedding and each concern's description (same MiniLM embedder as Qdrant), plus a
     smaller boost from the emotion classifier's label via SIGNALS edges.
  2. One hop: score each Strategy by sum(concern_score * HELPED_BY.weight).
  3. Two hops: strategies that share a Technique with a strong one-hop strategy get a
     small extra score, so related techniques surface below direct matches.

Every result carries the path that produced it (e.g. "anxiety -HELPED_BY-> kb006"),
so the agent tool and the API can say *why* a strategy was picked.

Backends: an in-process graph (default, used in tests and CI) and Neo4j
(NEO4J_MOCK=false). Both run the same algorithm; tests/integration checks they agree.

The weights below were fixed before measuring, not tuned on evals/retrieval.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Optional

import config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPH_PATH = os.path.join(ROOT, "data", "knowledge_graph.json")
LIBRARY_PATH = os.path.join(ROOT, "data", "coping_library.jsonl")

LINK_MIN_SIM = 0.30        # below this, a concern is not linked from text
LINK_TOP_N = 3             # at most this many concerns per message
EMOTION_BOOST = 0.20       # SIGNALS weight is multiplied by this
TWO_HOP_FACTOR = 0.15      # share of a strong neighbour's score passed over a shared technique
RRF_K = 60                 # reciprocal-rank-fusion constant (standard value)


# ── Data loading ───────────────────────────────────────────────────────────

def load_library_jsonl(path: str = LIBRARY_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def strategy_texts() -> dict[str, str]:
    """id -> text for every strategy document (dummy_kb kb001-kb010 + coping library)."""
    from data.dummy_kb import KNOWLEDGE_BASE

    docs = {d["id"]: d["text"] for d in KNOWLEDGE_BASE}
    for d in load_library_jsonl():
        docs[d["id"]] = d["text"]
    return docs


def load_graph_spec(path: str = GRAPH_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    _validate(spec)
    return spec


def _validate(spec: dict) -> None:
    concern_ids = {c["id"] for c in spec["concerns"]}
    tech_ids = {t["id"] for t in spec["techniques"]}
    for s in spec["strategies"]:
        bad = set(s["helps"]) - concern_ids
        if bad:
            raise ValueError(f"{s['id']}: unknown concerns {sorted(bad)}")
        bad_t = set(s["techniques"]) - tech_ids
        if bad_t:
            raise ValueError(f"{s['id']}: unknown techniques {sorted(bad_t)}")
    for emo, links in spec["emotion_signals"].items():
        bad = set(links) - concern_ids
        if bad:
            raise ValueError(f"emotion {emo}: unknown concerns {sorted(bad)}")


# ── Concern linking (shared by both backends) ──────────────────────────────

class ConcernLinker:
    """Maps free text to Concern nodes by embedding similarity."""

    def __init__(self, concerns: list[dict], embed_batch=None):
        self.concerns = concerns
        self._embed_batch = embed_batch
        self._matrix = None

    def _embed(self, texts: list[str]):
        if self._embed_batch is not None:
            return self._embed_batch(texts)
        from memory.semantic_store import _get_embedder

        return _get_embedder().encode(texts, normalize_embeddings=True)

    def _concern_matrix(self):
        if self._matrix is None:
            import numpy as np

            texts = [f"{c['name']}: {c['description']}" for c in self.concerns]
            self._matrix = np.asarray(self._embed(texts), dtype="float32")
        return self._matrix

    def similarities(self, text: str) -> dict[str, float]:
        import numpy as np

        q = np.asarray(self._embed([text]), dtype="float32")[0]
        sims = self._concern_matrix() @ q
        return {c["id"]: float(s) for c, s in zip(self.concerns, sims)}


def link_concerns(
    sims: dict[str, float],
    emotion: Optional[str],
    emotion_signals: dict[str, dict[str, float]],
) -> dict[str, float]:
    """Pick the concerns a message is about. Returns concern_id -> link score."""
    ranked = sorted(sims.items(), key=lambda kv: kv[1], reverse=True)
    links = {cid: s for cid, s in ranked[:LINK_TOP_N] if s >= LINK_MIN_SIM}
    for cid, w in (emotion_signals.get((emotion or "").lower()) or {}).items():
        links[cid] = links.get(cid, 0.0) + EMOTION_BOOST * w
    return links


# ── Backends ───────────────────────────────────────────────────────────────

class InMemoryGraphBackend:
    name = "memory"

    def __init__(self, spec: dict):
        self.helped_by: dict[str, dict[str, float]] = defaultdict(dict)  # concern -> {strategy: w}
        self.uses: dict[str, set[str]] = {}                              # strategy -> techniques
        self.used_by: dict[str, set[str]] = defaultdict(set)             # technique -> strategies
        for s in spec["strategies"]:
            self.uses[s["id"]] = set(s["techniques"])
            for t in s["techniques"]:
                self.used_by[t].add(s["id"])
            for cid, w in s["helps"].items():
                self.helped_by[cid][s["id"]] = float(w)

    def one_hop(self, links: dict[str, float]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for cid, ls in links.items():
            for sid, w in self.helped_by.get(cid, {}).items():
                r = out.setdefault(sid, {"score": 0.0, "via": []})
                r["score"] += ls * w
                r["via"].append(cid)
        return out

    def neighbours_by_technique(self, strategy_ids: list[str]) -> dict[str, dict[str, set[str]]]:
        """strategy -> {neighbour: shared techniques}."""
        out: dict[str, dict[str, set[str]]] = {}
        for sid in strategy_ids:
            nb: dict[str, set[str]] = defaultdict(set)
            for t in self.uses.get(sid, ()):
                for other in self.used_by[t]:
                    if other != sid:
                        nb[other].add(t)
            out[sid] = dict(nb)
        return out


class Neo4jGraphBackend:
    """Same queries as InMemoryGraphBackend, answered by Cypher."""

    name = "neo4j"

    def __init__(self, spec: dict, driver=None):
        if driver is None:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(
                config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
            )
        self._driver = driver
        self.sync(spec)

    def sync(self, spec: dict) -> None:
        """Idempotently load the graph (MERGE), replacing old edge weights."""
        with self._driver.session() as s:
            s.run("CREATE CONSTRAINT IF NOT EXISTS FOR (c:Concern) REQUIRE c.id IS UNIQUE")
            s.run("CREATE CONSTRAINT IF NOT EXISTS FOR (s:Strategy) REQUIRE s.id IS UNIQUE")
            s.run(
                "UNWIND $rows AS r MERGE (c:Concern {id: r.id}) SET c.name = r.name, c.description = r.description",
                rows=spec["concerns"],
            )
            s.run(
                "UNWIND $rows AS r MERGE (t:Technique {id: r.id}) SET t.name = r.name",
                rows=spec["techniques"],
            )
            s.run("MATCH (:Concern)-[h:HELPED_BY]->(:Strategy) DELETE h")
            s.run("MATCH (:Strategy)-[u:USES]->(:Technique) DELETE u")
            s.run("MATCH (:Emotion)-[g:SIGNALS]->(:Concern) DELETE g")
            s.run(
                """
                UNWIND $rows AS r
                MERGE (s:Strategy {id: r.id})
                WITH s, r
                UNWIND r.techniques AS tid
                MATCH (t:Technique {id: tid})
                MERGE (s)-[:USES]->(t)
                """,
                rows=spec["strategies"],
            )
            s.run(
                """
                UNWIND $rows AS r
                MATCH (c:Concern {id: r.cid}), (s:Strategy {id: r.sid})
                MERGE (c)-[h:HELPED_BY]->(s) SET h.weight = r.w
                """,
                rows=[
                    {"cid": cid, "sid": st["id"], "w": float(w)}
                    for st in spec["strategies"]
                    for cid, w in st["helps"].items()
                ],
            )
            s.run(
                """
                UNWIND $rows AS r
                MERGE (e:Emotion {label: r.emo})
                WITH e, r
                MATCH (c:Concern {id: r.cid})
                MERGE (e)-[g:SIGNALS]->(c) SET g.weight = r.w
                """,
                rows=[
                    {"emo": emo, "cid": cid, "w": float(w)}
                    for emo, links in spec["emotion_signals"].items()
                    for cid, w in links.items()
                ],
            )

    def one_hop(self, links: dict[str, float]) -> dict[str, dict]:
        with self._driver.session() as s:
            rows = s.run(
                """
                UNWIND $links AS l
                MATCH (c:Concern {id: l.id})-[h:HELPED_BY]->(st:Strategy)
                RETURN st.id AS id, sum(l.score * h.weight) AS score, collect(c.id) AS via
                """,
                links=[{"id": k, "score": float(v)} for k, v in links.items()],
            ).data()
        return {r["id"]: {"score": r["score"], "via": r["via"]} for r in rows}

    def neighbours_by_technique(self, strategy_ids: list[str]) -> dict[str, dict[str, set[str]]]:
        with self._driver.session() as s:
            rows = s.run(
                """
                UNWIND $ids AS sid
                MATCH (a:Strategy {id: sid})-[:USES]->(t:Technique)<-[:USES]-(b:Strategy)
                WHERE b.id <> sid
                RETURN sid, b.id AS nb, collect(t.id) AS techs
                """,
                ids=strategy_ids,
            ).data()
        out: dict[str, dict[str, set[str]]] = {sid: {} for sid in strategy_ids}
        for r in rows:
            out[r["sid"]][r["nb"]] = set(r["techs"])
        return out

    def close(self):
        self._driver.close()


# ── Public graph object ────────────────────────────────────────────────────

class KnowledgeGraph:
    def __init__(self, backend=None, spec: Optional[dict] = None, embed_batch=None):
        self.spec = spec or load_graph_spec()
        self.backend = backend or InMemoryGraphBackend(self.spec)
        self.linker = ConcernLinker(self.spec["concerns"], embed_batch=embed_batch)
        self.concern_names = {c["id"]: c["name"] for c in self.spec["concerns"]}

    def link(self, text: str, emotion: Optional[str] = None) -> dict[str, float]:
        return link_concerns(self.linker.similarities(text), emotion, self.spec["emotion_signals"])

    def retrieve(
        self,
        text: str,
        emotion: Optional[str] = None,
        top_k: int = 5,
        links: Optional[dict[str, float]] = None,
    ) -> list[dict]:
        """Ranked strategies: [{id, score, path}] (path explains the graph walk)."""
        links = self.link(text, emotion) if links is None else links
        if not links:
            return []
        hop1 = self.backend.one_hop(links)
        results = {
            sid: {
                "id": sid,
                "score": r["score"],
                "path": [f"{cid} -HELPED_BY-> {sid}" for cid in sorted(set(r["via"]))],
            }
            for sid, r in hop1.items()
        }
        # Two hops: pass a fraction of the strongest strategies' scores to technique neighbours.
        strong = sorted(hop1, key=lambda k: hop1[k]["score"], reverse=True)[:3]
        for src, nbs in self.backend.neighbours_by_technique(strong).items():
            for nb, techs in nbs.items():
                bonus = TWO_HOP_FACTOR * hop1[src]["score"]
                r = results.setdefault(nb, {"id": nb, "score": 0.0, "path": []})
                r["score"] += bonus
                if len(r["path"]) < 3:
                    r["path"].append(f"{src} -USES-> {sorted(techs)[0]} <-USES- {nb}")
        ranked = sorted(results.values(), key=lambda r: (-r["score"], r["id"]))
        for r in ranked:
            r["score"] = round(r["score"], 4)
        return ranked[:top_k]


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    """Reciprocal rank fusion of several ranked id lists."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))


# ── Singleton used by the app and the agent tools ──────────────────────────

_graph: Optional[KnowledgeGraph] = None


def get_knowledge_graph() -> KnowledgeGraph:
    global _graph
    if _graph is None:
        backend = None
        if os.getenv("NEO4J_MOCK", "true").lower() != "true":
            try:
                backend = Neo4jGraphBackend(load_graph_spec())
            except Exception as e:  # noqa: BLE001
                print(f"[KnowledgeGraph] Neo4j unavailable, using in-memory graph: {e}")
        _graph = KnowledgeGraph(backend=backend)
    return _graph


def graph_retrieve_texts(text: str, emotion: Optional[str], top_k: int) -> list[dict[str, Any]]:
    """Graph results with document text attached (for prompts and the agent tool)."""
    texts = strategy_texts()
    out = []
    for r in get_knowledge_graph().retrieve(text, emotion, top_k=top_k):
        if r["id"] in texts:
            out.append({**r, "text": texts[r["id"]]})
    return out
