"""Knowledge graph data, graph walk and fusion (memory/knowledge_graph.py)."""

import numpy as np

from memory import knowledge_graph as kgm


def test_graph_spec_is_consistent_with_the_library():
    spec = kgm.load_graph_spec()  # raises on unknown concern / technique ids
    texts = kgm.strategy_texts()
    ids = {s["id"] for s in spec["strategies"]}
    assert ids == set(texts), "every library document must be a Strategy node and vice versa"
    linked = {c for s in spec["strategies"] for c in s["helps"]}
    assert linked == {c["id"] for c in spec["concerns"]}, "every concern needs at least one strategy"


def _fake_kg():
    """Graph with a fake embedder: a message 'is about' a concern iff it contains the concern id."""
    spec = kgm.load_graph_spec()
    cids = [c["id"] for c in spec["concerns"]]

    def embed(texts):
        out = []
        for t in texts:
            v = np.zeros(len(cids), dtype="float32")
            for i, cid in enumerate(cids):
                if cid in t or t.startswith(spec["concerns"][i]["name"]):
                    v[i] = 1.0
            n = np.linalg.norm(v)
            out.append(v / n if n else v)
        return np.stack(out)

    return kgm.KnowledgeGraph(spec=spec, embed_batch=embed)


def test_one_hop_ranks_the_main_strategy_first_and_explains_it():
    kg = _fake_kg()
    res = kg.retrieve("panic", top_k=5)
    assert res[0]["id"] == "kb012"  # the panic-attack document (HELPED_BY weight 1.0)
    assert res[0]["path"][0] == "panic -HELPED_BY-> kb012"


def test_two_hop_reaches_strategies_that_share_a_technique():
    kg = _fake_kg()
    res = {r["id"]: r for r in kg.retrieve("grief", top_k=40)}
    # kb009 (journaling) is directly linked; kb016 shares the 'expression' technique with kb015
    assert "kb015" in res and any("-USES->" in p for p in res["kb016"]["path"])


def test_emotion_signal_alone_can_link_a_concern():
    kg = _fake_kg()
    links = kg.link("nothing matches here", emotion="sadness")
    assert "low_mood" in links and links["low_mood"] < kgm.LINK_MIN_SIM


def test_rrf_rewards_agreement_between_rankings():
    fused = kgm.rrf_fuse([["a", "b", "c"], ["b", "d"]])
    assert fused[0] == "b"
    assert set(fused) == {"a", "b", "c", "d"}


def test_real_embedder_links_panic_text_to_panic():
    kg = kgm.KnowledgeGraph()
    links = kg.link("my heart is pounding and I feel like I can't breathe", "fear")
    assert "panic" in links
