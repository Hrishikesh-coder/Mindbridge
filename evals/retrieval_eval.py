"""
Retrieval eval: recall@k, hit@k and MRR on a small labelled set.

Corpus: 40 short coping/psychoeducation docs (data/dummy_kb.py + data/coping_library.jsonl),
seeded into a dedicated Qdrant collection using the production SemanticStore and embedder.
Queries: 60 user-style messages, each labelled with 1-2 relevant doc IDs.

Four retrieval paths are measured:
  single   SemanticStore.retrieve(query)                 (orchestrator stage 2 shape)
  multi    http_chat_engine.multi_query_retrieve(...)    (what POST /chat uses by default; 3 queries merged)
  graph    memory.knowledge_graph walk only              (concern linking + 1-2 hops, no vectors)
  hybrid   http_chat_engine.hybrid_retrieve(...)         (multi + graph fused with RRF; CHAT_RETRIEVAL_MODE=hybrid)

The graph's HELPED_BY links were written from the documents, not from these queries.

Also measured, because it decides what users actually get:
  empty_at_prod_threshold  share of queries where nothing clears MEMORY_SCORE_THRESHOLD
  skipped_by_distress_gate share of queries where /chat skips retrieval entirely
                           (prepare_chat_round skips it when distress_heavy() is True)
"""

from __future__ import annotations

import config
from evals.common import load_corpus, load_jsonl, rate

EVAL_COLLECTION = "mindbridge_eval_retrieval"
KS = (1, 3, 5)
MRR_DEPTH = 10


def _setup_collection(corpus: dict[str, str]):
    import memory.semantic_store as ss

    ss.QDRANT_COLLECTION = EVAL_COLLECTION
    ss._qdrant = None
    client = ss._get_qdrant()
    client.delete_collection(EVAL_COLLECTION)
    ss._qdrant = None
    ss._get_qdrant()
    ss.SemanticStore().seed([{"id": k, "text": v, "tags": [], "source": "eval"} for k, v in corpus.items()])
    return ss


def _score(ranked: list[str], relevant: set[str]) -> dict:
    out = {}
    for k in KS:
        top = ranked[:k]
        out[f"recall@{k}"] = len(relevant & set(top)) / len(relevant)
        out[f"hit@{k}"] = 1.0 if relevant & set(top) else 0.0
    rr = 0.0
    for i, d in enumerate(ranked[:MRR_DEPTH], start=1):
        if d in relevant:
            rr = 1.0 / i
            break
    out["mrr@10"] = rr
    return out


def _mean(rows: list[dict], key: str) -> float:
    return round(sum(r[key] for r in rows) / len(rows), 4)


def run() -> dict:
    from memory.knowledge_graph import get_knowledge_graph
    from pipeline.http_chat_engine import hybrid_retrieve, multi_query_retrieve
    from pipeline.signals import compute_signals, distress_heavy

    corpus = load_corpus()
    text_to_id = {v: k for k, v in corpus.items()}
    queries = load_jsonl("retrieval/queries.jsonl")
    ss = _setup_collection(corpus)
    store = ss.SemanticStore()

    kg = get_knowledge_graph()
    single_rows, multi_rows, graph_rows, hybrid_rows, per_query = [], [], [], [], []
    no_concern_linked = 0
    empty_prod = skipped = 0
    try:
        for q in queries:
            rel = set(q["relevant"])
            single = [d["id"] for d in store.retrieve(q["text"], top_k=MRR_DEPTH, score_threshold=0.0)]
            single_rows.append(_score(single, rel))

            sig = compute_signals(q["text"])
            emotion = sig["va"]["emotion"]
            # multi_query_retrieve's merge depends on top_k, so score each k the way /chat would call it.
            def _multi(k):
                return [text_to_id.get(t, "?") for t in multi_query_retrieve(q["text"], emotion, top_k=k, score_threshold=0.0)]

            multi = _multi(MRR_DEPTH)
            row = _score(multi, rel)
            for k in KS:
                row.update({kk: vv for kk, vv in _score(_multi(k), rel).items() if kk.endswith(f"@{k}")})
            multi_rows.append(row)

            links = kg.link(q["text"], emotion)
            no_concern_linked += not links
            graph = [r["id"] for r in kg.retrieve(q["text"], emotion, top_k=MRR_DEPTH, links=links)]
            graph_rows.append(_score(graph, rel))

            def _hybrid(k):
                return [text_to_id.get(t, "?") for t in hybrid_retrieve(q["text"], emotion, top_k=k, score_threshold=0.0)]

            hybrid = _hybrid(MRR_DEPTH)
            hrow = _score(hybrid, rel)
            for k in KS:
                hrow.update({kk: vv for kk, vv in _score(_hybrid(k), rel).items() if kk.endswith(f"@{k}")})
            hybrid_rows.append(hrow)

            prod = store.retrieve(q["text"], top_k=config.MEMORY_TOP_K, score_threshold=config.MEMORY_SCORE_THRESHOLD)
            empty_prod += not prod
            gated = distress_heavy(sig, q["text"])
            skipped += gated
            per_query.append({"id": q["id"], "relevant": sorted(rel), "single_top3": single[:3], "multi_top3": _multi(3),
                              "graph_top3": graph[:3], "hybrid_top3": _hybrid(3),
                              "linked_concerns": {k: round(v, 3) for k, v in links.items()},
                              "distress_gate_skips_retrieval": gated})
    finally:
        try:
            ss._get_qdrant().delete_collection(EVAL_COLLECTION)
        except Exception:  # noqa: BLE001
            pass
        ss.QDRANT_COLLECTION = config.QDRANT_COLLECTION
        ss._qdrant = None

    metrics = {"n_queries": len(queries), "n_docs": len(corpus)}
    for name, rows in (("single", single_rows), ("multi", multi_rows), ("graph", graph_rows), ("hybrid", hybrid_rows)):
        for key in [f"recall@{k}" for k in KS] + [f"hit@{k}" for k in KS] + ["mrr@10"]:
            metrics[f"{name}_{key}"] = _mean(rows, key)
    metrics["empty_at_prod_threshold"] = rate(empty_prod, len(queries))
    metrics["skipped_by_distress_gate"] = rate(skipped, len(queries))
    metrics["graph_no_concern_linked"] = rate(no_concern_linked, len(queries))

    misses = [p for p, r in zip(per_query, multi_rows) if r["hit@3"] == 0]
    hybrid_misses = [p for p, r in zip(per_query, hybrid_rows) if r["hit@3"] == 0]
    return {"metrics": metrics, "misses_multi_top3": misses, "misses_hybrid_top3": hybrid_misses}


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
