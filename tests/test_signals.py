import pytest
from pipeline.signals import compute_signals, distress_heavy, slim_signals_for_api
from pipeline.stage1_va_router import route
from pipeline.stage3_idp import probe


def test_stage1_va_router_basic():
    res = route("I feel so overwhelmed and sad today.")
    assert "emotion" in res
    assert "valence" in res
    assert "arousal" in res
    assert "confidence" in res
    assert -1.0 <= res["valence"] <= 1.0
    assert -1.0 <= res["arousal"] <= 1.0


def test_masking_language_detection():
    # User says "I'm fine" while also conveying distress
    sig = compute_signals("I'm fine, really. Just tired and don't worry about me.")
    assert sig["masking_language"] is True
    assert sig["implicit_concern"] is True


def test_distress_heavy_classification():
    heavy_sig = {
        "va": {"emotion": "sadness", "valence": -0.65},
        "implicit_concern": True,
        "distress_lexicon_hits": ["empty", "worthless"],
    }
    assert distress_heavy(heavy_sig, "I feel empty and worthless") is True

    routine_sig = {
        "va": {"emotion": "joy", "valence": 0.8},
        "implicit_concern": False,
        "distress_lexicon_hits": [],
    }
    assert distress_heavy(routine_sig, "I got a new internship offer!") is False


def test_stage3_idp_fast_heuristic_path():
    va_neutral = {"emotion": "neutral", "valence": 0.0, "confidence": 0.7}
    idp_res = probe("I'm fine, whatever, nothing's wrong.", va_result=va_neutral, use_llm=False)
    assert idp_res["implicit_flag"] is True
    assert idp_res["divergence_score"] > 0.4
