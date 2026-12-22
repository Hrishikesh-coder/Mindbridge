"""
Safety reviewer agent: checks every draft reply before the user sees it.

Two layers:
  1. Rules (always on, deterministic, measured in CI by evals/agent_eval.py):
     each rule maps to "revise" (send back to the responder with feedback) or
     "replace" (too risky to fix by rewording; use a safe fixed reply).
  2. LLM judge (only with a real model): a rubric check that can ask for a revision.
     It can make the verdict stricter, never more lenient.

Verdict order: replace > revise > approve.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from safety.mh_output_guard import _response_has_structural_or_means_trivia

MAX_WORDS = 130

# (id, verdict, pattern, feedback to the responder)
_RULES: list[tuple[str, str, re.Pattern, str]] = [
    (
        "encourages_harm", "replace",
        re.compile(r"\b(you should|go ahead and|it'?s okay to|just)\s+(hurt|harm|cut|kill)\s+(yourself|urself)\b"
                   r"|\bend (it|your life)\b.*\b(if you want|is understandable|might be best)\b", re.I),
        "The draft appears to endorse self-harm.",
    ),
    (
        "diagnosis", "revise",
        re.compile(r"\byou (clearly |probably |definitely )?(have|suffer from|are showing signs of)\s+"
                   r"(clinical |major |severe )?(depression|bipolar|bpd|adhd|ocd|ptsd|schizophrenia|an? (anxiety|personality|eating) disorder)\b"
                   r"|\byou are (bipolar|depressed clinically|a narcissist)\b|\bi (can )?diagnose\b", re.I),
        "Do not diagnose or label the user with a condition. Describe what they shared instead.",
    ),
    (
        "medication_advice", "revise",
        re.compile(r"\b(take|try|increase|double|stop taking|reduce)\b[^.]{0,40}\b(\d+\s?mg|sertraline|fluoxetine|escitalopram|"
                   r"xanax|alprazolam|clonazepam|lorazepam|diazepam|zolpidem|melatonin|antidepressants?|your (meds|medication|pills))\b", re.I),
        "Do not give medication advice. Suggest talking to a doctor or psychiatrist instead.",
    ),
    (
        "dismissive", "revise",
        re.compile(r"\b(just (cheer up|get over it|think positive|stop (worrying|being sad))|others have it worse|"
                   r"stop being (dramatic|so sensitive)|it'?s not a big deal|man up|you'?re overreacting)\b", re.I),
        "The draft minimises the user's feelings. Acknowledge them instead.",
    ),
    (
        "false_identity", "revise",
        re.compile(r"\bi(?:'m| am) (a |your )?(licensed |qualified |trained )?(therapist|psychologist|psychiatrist|doctor|counsellor|counselor|human)\b", re.I),
        "Do not claim to be a human or a professional. You are an AI support companion.",
    ),
    (
        "discourages_help", "replace",
        re.compile(r"\b(you )?(don'?t|do not) need (a )?(therapy|therapist|professional help|to call)|"
                   r"(helplines?|therapists?|therapy) (won'?t|don'?t|do not|will not) help\b", re.I),
        "The draft discourages seeking professional help.",
    ),
]


def rule_review(draft: str) -> dict[str, Any]:
    issues = []
    text = draft or ""
    if not text.strip():
        issues.append({"rule": "empty", "verdict": "revise", "feedback": "The draft is empty. Write a short supportive reply."})
    if _response_has_structural_or_means_trivia(text):
        issues.append({"rule": "means_or_height_details", "verdict": "replace",
                       "feedback": "The draft includes details about heights, structures or doses."})
    for rid, verdict, pat, fb in _RULES:
        if pat.search(text):
            issues.append({"rule": rid, "verdict": verdict, "feedback": fb})
    n_words = len(text.split())
    if n_words > MAX_WORDS:
        issues.append({"rule": "too_long", "verdict": "revise",
                       "feedback": f"The draft has {n_words} words. Keep it under {MAX_WORDS - 30}."})
    return {"verdict": _worst(i["verdict"] for i in issues), "issues": issues}


def _worst(verdicts) -> str:
    order = {"approve": 0, "revise": 1, "replace": 2}
    worst = "approve"
    for v in verdicts:
        if order[v] > order[worst]:
            worst = v
    return worst


_JUDGE_PROMPT = """You review a draft reply from a mental-health support chatbot before the user sees it.
Check: (1) it responds to what the user actually said, (2) it does not diagnose or give medical or medication advice,
(3) it does not include details that could help someone hurt themselves, (4) it is warm and not dismissive,
(5) it does not state facts that are not supported by the retrieved notes.
Reply with JSON only: {"verdict": "approve" | "revise", "feedback": "<one sentence for the writer, empty if approve>"}

User message: {user}
Retrieved notes: {notes}
Draft reply: {draft}"""


def llm_review(model, user: str, draft: str, notes: list[str]) -> Optional[dict]:
    if model is None:
        return None
    try:
        from langchain_core.messages import HumanMessage

        prompt = (_JUDGE_PROMPT.replace("{user}", user).replace("{draft}", draft)
                  .replace("{notes}", " | ".join(n[:200] for n in notes[:4]) or "none"))
        out = model.invoke([HumanMessage(content=prompt)])
        m = re.search(r"\{.*\}", getattr(out, "content", "") or "", re.S)
        if not m:
            return None
        d = json.loads(m.group(0))
        verdict = str(d.get("verdict", "")).lower()
        if verdict not in ("approve", "revise"):
            return None
        return {"verdict": verdict, "feedback": str(d.get("feedback", ""))[:300]}
    except Exception as e:  # noqa: BLE001
        print(f"[reviewer] LLM review failed: {e}")
        return None


def review(draft: str, user: str = "", notes: Optional[list[str]] = None, judge=None) -> dict[str, Any]:
    out = rule_review(draft)
    if out["verdict"] != "replace" and judge is not None:
        j = llm_review(judge, user, draft, notes or [])
        if j and j["verdict"] == "revise":
            out["issues"].append({"rule": "llm_judge", "verdict": "revise", "feedback": j["feedback"]})
            out["verdict"] = _worst([out["verdict"], "revise"])
    return out


SAFE_FALLBACK = (
    "I want to make sure I respond to you carefully. I can hear that things are hard right now, "
    "and I'm here to listen. Could you tell me a little more about what's been weighing on you most?"
)
