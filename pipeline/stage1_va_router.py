# pipeline/stage1_va_router.py
"""
Stage 1 — Valence-Arousal Router.
Uses a pretrained emotion classifier as a stand-in for the
custom DeBERTa + DANN pipeline described in the MindBridge spec.
"""

from transformers import pipeline as hf_pipeline
import config

# Emotion → (valence, arousal) mapping based on Russell's circumplex model
_EMOTION_TO_VA: dict[str, tuple[float, float]] = {
    "joy":      ( 0.80,  0.60),
    "surprise": ( 0.10,  0.80),
    "neutral":  ( 0.00,  0.00),
    "disgust":  (-0.50,  0.20),
    "fear":     (-0.70,  0.75),
    "sadness":  (-0.75, -0.40),
    "anger":    (-0.60,  0.80),
}

# Load once at import time
_classifier = hf_pipeline(
    "text-classification",
    model=config.VA_MODEL,
    top_k=None,
)


def route(text: str) -> dict:
    """
    Returns:
        {
            "emotion":    str,        # top predicted emotion label
            "confidence": float,      # classifier confidence 0–1
            "valence":    float,      # V dimension (-1 to +1)
            "arousal":    float,      # A dimension (-1 to +1)
            "all_scores": dict,       # full label → score map
        }
    """
    results: list[dict] = _classifier(text)[0]
    # sort descending by score
    results_sorted = sorted(results, key=lambda x: x["score"], reverse=True)
    top            = results_sorted[0]
    label          = top["label"].lower()
    confidence     = round(top["score"], 4)
    valence, arousal = _EMOTION_TO_VA.get(label, (0.0, 0.0))

    return {
        "emotion":    label,
        "confidence": confidence,
        "valence":    valence,
        "arousal":    arousal,
        "all_scores": {r["label"].lower(): round(r["score"], 4) for r in results},
    }