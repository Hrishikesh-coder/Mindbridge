# pipeline/stage5_grounding.py
"""
Stage 5 — Span-Level Grounding Guard.
Uses an NLI model to verify that every claim in the generated
response is anchored to retrieved knowledge.
Unanchored spans trigger a surgical rewrite, not full regeneration.
"""

from transformers import pipeline as hf_pipeline
import config

_nli = hf_pipeline(
    "zero-shot-classification",
    model=config.NLI_MODEL,
)


def _split_sentences(text: str) -> list[str]:
    import re
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in raw if len(s.split()) >= 5]   # skip fragments


def _build_context(docs: list[dict]) -> str:
    return " ".join(d["text"] for d in docs)[:600]   # cap to avoid NLI token overflow


def ground(response: str, docs: list[dict]) -> dict:
    """
    Returns:
        {
            "passed":           bool,
            "unanchored_spans": list[str],
            "final_response":   str,         # rewritten if needed
            "span_results":     list[dict],  # per-sentence NLI detail
        }
    """
    sentences = _split_sentences(response)
    context   = _build_context(docs)
    span_results: list[dict] = []
    unanchored:   list[str]  = []

    for sent in sentences:
        result = _nli(
            sent,
            candidate_labels=["supported", "not supported"],
            hypothesis_template=f"Given the context: {context}. This statement is {{}}.",
        )
        top_label = result["labels"][0]
        top_score = result["scores"][0]

        span_results.append({
            "sentence":  sent,
            "label":     top_label,
            "score":     round(top_score, 4),
        })

        if top_label == "not supported" and top_score >= config.NLI_UNANCHORED_THRESHOLD:
            unanchored.append(sent)

    passed = len(unanchored) == 0

    # Surgical rewrite: remove unanchored spans from the response
    final_response = response
    if not passed:
        for span in unanchored:
            final_response = final_response.replace(span, "").strip()
        # clean up double spaces / leading punctuation artifacts
        import re
        final_response = re.sub(r"\s{2,}", " ", final_response)
        final_response = final_response.strip(". ").strip()
        if not final_response:
            final_response = (
                "I want to make sure I'm giving you something genuinely helpful. "
                "Could you tell me a bit more about what you're experiencing?"
            )

    return {
        "passed":           passed,
        "unanchored_spans": unanchored,
        "final_response":   final_response,
        "span_results":     span_results,
    }