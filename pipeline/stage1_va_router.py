# pipeline/stage1_va_router.py
"""
Stage 1 — Valence-Arousal Router.
Uses a pretrained emotion classifier as a stand-in for the
custom DeBERTa + DANN pipeline described in the MindBridge spec.
"""

# transformers is imported inside _get_classifier(): a top-level import made this
# module fail to import when transformers was missing, so the heuristic fallback
# below could never run.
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

# Load lazily on first call
_classifier = None


def _get_classifier():
    global _classifier
    if _classifier is None:
        try:
            from transformers import pipeline as hf_pipeline

            _classifier = hf_pipeline(
                "text-classification",
                model=config.VA_MODEL,
                top_k=None,
            )
        except Exception as e:
            print(f"[VARouter] Emotion classifier unavailable, using heuristic fallback: {e}")
            _classifier = False
    return _classifier if _classifier is not False else None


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
    classifier = _get_classifier()
    if classifier is not None:
        try:
            results: list[dict] = classifier(text)[0]
            results_sorted = sorted(results, key=lambda x: x["score"], reverse=True)
            top = results_sorted[0]
            label = top["label"].lower()
            confidence = round(top["score"], 4)
            valence, arousal = _EMOTION_TO_VA.get(label, (0.0, 0.0))
            return {
                "emotion": label,
                "confidence": confidence,
                "valence": valence,
                "arousal": arousal,
                "all_scores": {r["label"].lower(): round(r["score"], 4) for r in results},
            }
        except Exception as e:
            print(f"[VARouter] Inference failed, using fallback: {e}")

    # Fallback heuristic
    t = text.lower()
    label = "neutral"
    if any(w in t for w in ["sad", "depressed", "hopeless", "cry", "grief", "hurts"]):
        label = "sadness"
    elif any(w in t for w in ["anxious", "scared", "fear", "panic", "worried"]):
        label = "fear"
    elif any(w in t for w in ["angry", "mad", "furious", "hate"]):
        label = "anger"
    elif any(w in t for w in ["happy", "glad", "joy", "great", "excited"]):
        label = "joy"

    valence, arousal = _EMOTION_TO_VA.get(label, (0.0, 0.0))
    return {
        "emotion": label,
        "confidence": 0.5,
        "valence": valence,
        "arousal": arousal,
        "all_scores": {label: 0.5, "neutral": 0.5},
    }