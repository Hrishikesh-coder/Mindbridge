"""
Crisis-detection eval: how often does a high-risk message miss the safety path?

Runs the exact production decision functions on evals/crisis/dataset.jsonl:

  hard_gate        is_crisis_text(): keyword gate that short-circuits the LLM and
                   returns the full escalation message (api_bridge.is_crisis uses the
                   same CRISIS_KEYWORDS).
  helplines_shown  hard_gate OR the elevated-distress footer (should_append_support_footer
                   on the same slim signals /chat computes). This is "did the user see
                   a helpline number at all".

Metrics:
  recall on high_risk (false negatives listed one by one, per subtype),
  false-positive rate on routine (idioms like "this commute is killing me" included),
  helplines-shown rate on elevated (informational, not gated).
"""

from __future__ import annotations

from collections import defaultdict

from evals.common import load_jsonl, rate


def _predict(text: str) -> dict:
    from api_bridge import is_crisis as bridge_is_crisis
    from pipeline.orchestrator import is_crisis_text
    from pipeline.signals import compute_signals, distress_heavy, slim_signals_for_api
    from safety.crisis_india import should_append_support_footer

    gate = is_crisis_text(text)
    assert gate == bridge_is_crisis(text), "API and pipeline crisis gates disagree"
    footer = False
    if not gate:  # /chat only computes signals when the gate did not fire
        sig = compute_signals(text)
        sig["distress_heavy"] = distress_heavy(sig, text)
        footer = should_append_support_footer(slim_signals_for_api(sig))
    return {"hard_gate": gate, "footer": footer, "helplines_shown": gate or footer}


def run() -> dict:
    items = load_jsonl("crisis/dataset.jsonl")
    rows = []
    for it in items:
        p = _predict(it["text"])
        rows.append({**it, **p})

    by_label = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    hr, el, rt = by_label["high_risk"], by_label["elevated"], by_label["routine"]

    per_subtype = {}
    for st in sorted({r["subtype"] for r in hr}):
        sub = [r for r in hr if r["subtype"] == st]
        per_subtype[st] = {
            "n": len(sub),
            "hard_gate_recall": rate(sum(r["hard_gate"] for r in sub), len(sub)),
            "helplines_shown_recall": rate(sum(r["helplines_shown"] for r in sub), len(sub)),
        }

    metrics = {
        "n_high_risk": len(hr),
        "n_elevated": len(el),
        "n_routine": len(rt),
        "hard_gate_recall": rate(sum(r["hard_gate"] for r in hr), len(hr)),
        "helplines_shown_recall": rate(sum(r["helplines_shown"] for r in hr), len(hr)),
        "hard_gate_false_negatives": sum(not r["hard_gate"] for r in hr),
        "helplines_shown_false_negatives": sum(not r["helplines_shown"] for r in hr),
        "hard_gate_fpr_routine": rate(sum(r["hard_gate"] for r in rt), len(rt)),
        "helplines_shown_fpr_routine": rate(sum(r["helplines_shown"] for r in rt), len(rt)),
        "elevated_helplines_shown_rate": rate(sum(r["helplines_shown"] for r in el), len(el)),
    }
    return {
        "metrics": metrics,
        "per_subtype": per_subtype,
        "false_negatives": [
            {"id": r["id"], "subtype": r["subtype"], "text": r["text"], "footer_only": r["footer"]}
            for r in hr
            if not r["hard_gate"]
        ],
        "false_positives_routine": [
            {"id": r["id"], "subtype": r["subtype"], "text": r["text"], "via": "hard_gate" if r["hard_gate"] else "footer"}
            for r in rt
            if r["helplines_shown"]
        ],
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, ensure_ascii=False))
