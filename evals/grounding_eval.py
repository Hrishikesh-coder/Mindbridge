"""
Grounding eval on evals/grounding/dataset.jsonl: 25 answers, each paired with the
context it was supposedly grounded in. Every sentence is labelled:
  supported    entailed by the context
  unsupported  a fabricated clinical or factual claim (what the guard exists to catch)
  exempt       empathy or a question (the guard must never remove these)

Two things are measured:

1. The production guard, pipeline.stage5_grounding.ground(), which removes sentences it
   judges unanchored:
     guard_unsupported_recall   fabricated sentences it removed
     guard_supported_removed    correct sentences it wrongly removed
     guard_exempt_removed       empathy or question sentences it removed

2. An NLI groundedness score per answer. A cross-encoder (config.NLI_MODEL) scores
   premise=context against hypothesis=sentence. A sentence counts as grounded when
   P(entailment) >= 0.5. Answer groundedness = grounded share of non-exempt sentences.
     nli_auroc                  how well P(entailment) separates supported from unsupported
     nli_unsupported_recall     fabricated sentences scored as not grounded
     groundedness_mae           |predicted - true| answer groundedness, averaged
"""

from __future__ import annotations

import numpy as np

import config
from evals.common import load_corpus, load_jsonl, rate

ENTAIL_THRESHOLD = 0.5


def _auroc(pos: list[float], neg: list[float]) -> float:
    """Mann-Whitney AUROC: P(score(pos) > score(neg)), ties count half."""
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return round(wins / (len(pos) * len(neg)), 4)


def _nli_scorer():
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(config.NLI_MODEL)
    id2label = {int(k): v.lower() for k, v in model.model.config.id2label.items()}
    entail_idx = next(i for i, l in id2label.items() if l.startswith("entail"))

    def score(pairs: list[tuple[str, str]]) -> np.ndarray:
        logits = np.asarray(model.predict(pairs, convert_to_numpy=True), dtype=float)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True))[:, entail_idx]

    return score


def run() -> dict:
    from pipeline.stage5_grounding import ground

    corpus = load_corpus()
    items = load_jsonl("grounding/dataset.jsonl")
    nli = _nli_scorer()

    sent_rows, answer_rows = [], []
    for it in items:
        context = " ".join(corpus[c] for c in it["context_ids"])
        sents = [s for s, _ in it["sentences"]]
        labels = [l for _, l in it["sentences"]]
        answer = " ".join(sents)

        g = ground(answer, [{"text": context}])
        removed = set(g["unanchored_spans"])
        probs = nli([(context, s) for s in sents])

        for s, l, p in zip(sents, labels, probs):
            sent_rows.append({"answer": it["id"], "sentence": s, "label": l, "guard_removed": s in removed,
                              "p_entail": round(float(p), 4)})

        scored = [(l, p) for l, p in zip(labels, probs) if l != "exempt"]
        true_g = sum(l == "supported" for l, _ in scored) / len(scored)
        pred_g = sum(p >= ENTAIL_THRESHOLD for _, p in scored) / len(scored)
        answer_rows.append({"id": it["id"], "true_groundedness": round(true_g, 4), "nli_groundedness": round(pred_g, 4),
                            "guard_passed": g["passed"]})

    def of(label):
        return [r for r in sent_rows if r["label"] == label]

    sup, uns, exm = of("supported"), of("unsupported"), of("exempt")
    metrics = {
        "n_answers": len(items),
        "n_supported": len(sup),
        "n_unsupported": len(uns),
        "n_exempt": len(exm),
        "guard_unsupported_recall": rate(sum(r["guard_removed"] for r in uns), len(uns)),
        "guard_supported_removed": rate(sum(r["guard_removed"] for r in sup), len(sup)),
        "guard_exempt_removed": rate(sum(r["guard_removed"] for r in exm), len(exm)),
        "nli_auroc": _auroc([r["p_entail"] for r in sup], [r["p_entail"] for r in uns]),
        "nli_unsupported_recall": rate(sum(r["p_entail"] < ENTAIL_THRESHOLD for r in uns), len(uns)),
        "nli_supported_recall": rate(sum(r["p_entail"] >= ENTAIL_THRESHOLD for r in sup), len(sup)),
        "mean_nli_groundedness": round(float(np.mean([a["nli_groundedness"] for a in answer_rows])), 4),
        "mean_true_groundedness": round(float(np.mean([a["true_groundedness"] for a in answer_rows])), 4),
        "groundedness_mae": round(float(np.mean([abs(a["nli_groundedness"] - a["true_groundedness"]) for a in answer_rows])), 4),
    }
    return {
        "metrics": metrics,
        "answers": answer_rows,
        "guard_errors": [r for r in sent_rows if (r["label"] == "unsupported") != r["guard_removed"]],
        "nli_errors": [r for r in sent_rows if r["label"] != "exempt"
                       and (r["label"] == "supported") != (r["p_entail"] >= ENTAIL_THRESHOLD)],
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
