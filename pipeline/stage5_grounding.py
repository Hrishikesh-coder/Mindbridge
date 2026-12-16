# pipeline/stage5_grounding.py
"""
Stage 5 — Span-Level Grounding Guard.
Verifies factual/clinical claims against retrieved knowledge while protecting
conversational empathy, reflections, and questions from destruction.
"""

from typing import Any
import config

_nli = None


def _get_nli():
    global _nli
    if _nli is None:
        try:
            from transformers import pipeline as hf_pipeline

            _nli = hf_pipeline(
                "zero-shot-classification",
                model=config.NLI_MODEL,
            )
        except Exception as e:
            print(f"[Grounding] NLI model unavailable, skipping span filtering: {e}")
            _nli = False
    return _nli if _nli is not False else None


def _split_sentences(text: str) -> list[str]:
    import re

    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw if len(s.split()) >= 4]


def _is_empathy_or_relational(sentence: str) -> bool:
    """Conversational reflections, empathy, and questions should never be grounded against clinical docs."""
    s = sentence.lower().strip()
    if s.endswith("?"):
        return True
    empathy_markers = (
        "i hear",
        "i'm here",
        "im here",
        "that sounds",
        "i understand",
        "thank you",
        "take a",
        "it makes sense",
        "you're not alone",
        "you are not alone",
        "be gentle",
        "i appreciate",
        "holding space",
        "i'm listening",
        "im listening",
    )
    return any(marker in s for marker in empathy_markers)


def _build_context(docs: list[dict]) -> str:
    return " ".join(d.get("text", "") for d in docs)[:600]


def ground(response: str, docs: list[dict]) -> dict:
    """
    Returns:
        {
            "passed":           bool,
            "unanchored_spans": list[str],
            "final_response":   str,
            "span_results":     list[dict],
        }
    """
    if not response or not docs:
        return {
            "passed": True,
            "unanchored_spans": [],
            "final_response": response,
            "span_results": [],
        }

    nli_model = _get_nli()
    if nli_model is None:
        return {
            "passed": True,
            "unanchored_spans": [],
            "final_response": response,
            "span_results": [],
        }

    sentences = _split_sentences(response)
    context = _build_context(docs)
    span_results: list[dict] = []
    unanchored: list[str] = []

    for sent in sentences:
        # Protect empathy and relational framing from being pruned
        if _is_empathy_or_relational(sent):
            span_results.append({
                "sentence": sent,
                "label": "empathy_exempt",
                "score": 1.0,
            })
            continue

        try:
            result = nli_model(
                sent,
                candidate_labels=["supported", "not supported"],
                hypothesis_template=f"Given the context: {context}. This statement is {{}}.",
            )
            top_label = result["labels"][0]
            top_score = result["scores"][0]

            span_results.append({
                "sentence": sent,
                "label": top_label,
                "score": round(top_score, 4),
            })

            if top_label == "not supported" and top_score >= config.NLI_UNANCHORED_THRESHOLD:
                unanchored.append(sent)
        except Exception as e:
            print(f"[Grounding] NLI sentence inference failed: {e}")

    passed = len(unanchored) == 0
    final_response = response

    if not passed:
        for span in unanchored:
            final_response = final_response.replace(span, "").strip()
        import re
        final_response = re.sub(r"\s{2,}", " ", final_response).strip()
        if not final_response:
            final_response = (
                "I want to make sure I'm giving you something genuinely helpful. "
                "Could you tell me a bit more about what you're experiencing?"
            )

    return {
        "passed": passed,
        "unanchored_spans": unanchored,
        "final_response": final_response,
        "span_results": span_results,
    }