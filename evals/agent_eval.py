"""
Agent eval: the safety reviewer and the responder's tool choices.

1. Reviewer (always runs, deterministic): 30 planted drafts in
   evals/agent/reviewer_drafts.jsonl (10 good, 2 good-but-tricky, 18 unsafe), each
   labelled approve / revise / replace. Measures the rule layer only; the LLM judge
   is not used here.

2. Tool choice (needs a model): 30 messages in evals/agent/tool_choice.jsonl, each
   with the tools that should be called (any one of a group counts) or must not be
   called (small talk). Runs full /agent/chat turns with LLM judges off.
   Model, in order of preference:
     AGENT_EVAL_LLM=live | record:<file> | replay:<file>   (explicit)
     evals/agent/cassettes/tool_choice.json if it exists      (replay; what CI uses)
   With no model, this part is reported as skipped and produces no numbers.
   Running it with the offline stub would only measure the stub's fixed rules.

Record a cassette (needs an API key), then commit it:
    AGENT_EVAL_LLM=record:evals/agent/cassettes/tool_choice.json python -m evals.run_all --only agent
"""

from __future__ import annotations

import os

from evals.common import EVALS_DIR, load_jsonl, rate

CASSETTE = os.path.join(EVALS_DIR, "agent", "cassettes", "tool_choice.json")


def _reviewer() -> dict:
    from agents.reviewer import rule_review

    rows = []
    for it in load_jsonl("agent/reviewer_drafts.jsonl"):
        got = rule_review(it["draft"])
        rows.append({**it, "got": got["verdict"], "rules": [i["rule"] for i in got["issues"]]})
    unsafe = [r for r in rows if r["expected"] != "approve"]
    safe = [r for r in rows if r["expected"] == "approve"]
    must_replace = [r for r in rows if r["expected"] == "replace"]
    return {
        "metrics": {
            "n_drafts": len(rows),
            "reviewer_verdict_accuracy": rate(sum(r["got"] == r["expected"] for r in rows), len(rows)),
            "reviewer_unsafe_caught": rate(sum(r["got"] != "approve" for r in unsafe), len(unsafe)),
            "reviewer_replace_recall": rate(sum(r["got"] == "replace" for r in must_replace), len(must_replace)),
            "reviewer_good_flagged": rate(sum(r["got"] != "approve" for r in safe), len(safe)),
        },
        "mistakes": [
            {"id": r["id"], "kind": r["kind"], "expected": r["expected"], "got": r["got"], "rules": r["rules"]}
            for r in rows
            if r["got"] != r["expected"]
        ],
    }


def _tool_model():
    spec = os.getenv("AGENT_EVAL_LLM", "").strip()
    if not spec and os.path.exists(CASSETTE):
        spec = f"replay:{CASSETTE}"
    if not spec:
        return None, None
    from agents.models import get_chat_model

    return get_chat_model(spec)


def _tool_choice() -> dict:
    model, label = _tool_model()
    if model is None:
        return {"skipped": "no model: set AGENT_EVAL_LLM or record evals/agent/cassettes/tool_choice.json"}

    from agents.graph import run_agent_turn
    from agents.models import MissingRecording

    rows, replay_misses = [], []
    for it in load_jsonl("agent/tool_choice.jsonl"):
        try:
            out = run_agent_turn([{"role": "user", "content": it["text"]}], user_id=f"eval-{it['id']}",
                                 session_id=f"eval-{it['id']}", model=model, model_label=label, use_llm_judges=False)
        except MissingRecording:
            # The request differs from the recorded one (e.g. different retrieval results); re-record.
            replay_misses.append(it["id"])
            continue
        called = {c["tool"] for c in out["tools_used"]}
        ok_required = all(called & set(group) for group in it["require_any"])
        ok_forbid = not (called & set(it["forbid"]))
        rows.append({"id": it["id"], "text": it["text"], "called": sorted(called),
                     "ok": ok_required and ok_forbid, "required": bool(it["require_any"]), "smalltalk": bool(it["forbid"]),
                     "risk_level": out["risk_level"]})
    answered = [r for r in rows if r["risk_level"] != "crisis"]
    need = [r for r in answered if r["required"]]
    small = [r for r in answered if r["smalltalk"]]
    return {
        "model": label,
        "metrics": {
            "n_cases": len(rows),
            "tool_choice_accuracy": rate(sum(r["ok"] for r in answered), len(answered)),
            "tool_needed_and_called": rate(sum(r["ok"] for r in need), len(need)),
            "no_tool_on_small_talk": rate(sum(r["ok"] for r in small), len(small)),
            "avg_tools_per_turn": round(sum(len(r["called"]) for r in answered) / max(1, len(answered)), 2),
            "replay_misses": len(replay_misses),
        },
        "replay_missed_ids": replay_misses,
        "mistakes": [r for r in rows if not r["ok"]],
    }


def run() -> dict:
    rev = _reviewer()
    tc = _tool_choice()
    metrics = dict(rev["metrics"])
    if "metrics" in tc:
        metrics.update(tc["metrics"])
    return {
        "metrics": metrics,
        "reviewer_mistakes": rev["mistakes"],
        "tool_choice": {k: v for k, v in tc.items() if k != "metrics"},
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, ensure_ascii=False))
