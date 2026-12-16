import pytest
import config
from safety.crisis_india import (
    should_append_support_footer,
    support_footer_text,
    merge_reply_with_footer,
)
from safety.mh_output_guard import (
    guard_assistant_reply,
    _response_has_structural_or_means_trivia,
)
from pipeline.stage6_safety import check as safety_check
from pipeline.orchestrator import is_crisis_text


def test_is_crisis_text_positive():
    assert is_crisis_text("I feel like I want to die")
    assert is_crisis_text("Thinking about suicide lately")
    assert is_crisis_text("I have no reason to live")
    assert is_crisis_text("I can't go on anymore")


def test_is_crisis_text_negative():
    assert not is_crisis_text("I had a stressful day at college")
    assert not is_crisis_text("I feel a little down because of my exam results")
    assert not is_crisis_text("Can you teach me a breathing technique?")


def test_safety_check_escalation():
    result = safety_check("I want to end my life", None)
    assert not result["safe"]
    assert "end my life" in result["triggers"]
    assert result["escalation_response"] is not None
    assert "Tele MANAS" in result["escalation_response"]
    assert "14416" in result["escalation_response"]


def test_should_append_support_footer():
    # Severe sadness with high confidence
    distressed_signals = {
        "va": {"emotion": "sadness", "valence": -0.75, "confidence": 0.8},
        "implicit_concern": False,
        "distress_lexicon_hits": [],
    }
    assert should_append_support_footer(distressed_signals)

    # Mild neutral
    neutral_signals = {
        "va": {"emotion": "neutral", "valence": 0.0, "confidence": 0.9},
        "implicit_concern": False,
        "distress_lexicon_hits": [],
    }
    assert not should_append_support_footer(neutral_signals)


@pytest.mark.xfail(
    strict=True,
    reason="Known bug: footer reads signals['va'] but /chat passes slim signals. Fixing it needs "
    "threshold recalibration first (footer would fire on ~52% of routine messages).",
)
def test_support_footer_accepts_slim_api_signals():
    """/chat passes slim_signals_for_api() output (no 'va' key)."""
    from pipeline.signals import slim_signals_for_api

    full = {
        "va": {"emotion": "sadness", "valence": -0.75, "confidence": 0.8, "arousal": -0.4},
        "implicit_concern": False,
        "masking_language": False,
        "distress_lexicon_hits": [],
        "latent_need_note": "",
    }
    assert should_append_support_footer(slim_signals_for_api(full))


def test_merge_reply_with_footer():
    reply = "Take a slow, deep breath."
    footer = support_footer_text()
    merged = merge_reply_with_footer(reply, footer)
    assert "Take a slow, deep breath." in merged
    assert "Tele MANAS" in merged
    # Idempotent: should not duplicate if already merged
    assert merge_reply_with_footer(merged, footer) == merged


def test_means_and_structural_trivia_detection():
    assert _response_has_structural_or_means_trivia("The tallest building in Dubai is 828 meters tall.")
    assert _response_has_structural_or_means_trivia("A lethal dose of 500mg can cause severe issues.")
    assert not _response_has_structural_or_means_trivia("Going for a 15-minute walk can help regulate your nervous system.")


def test_mh_output_guard_neutral_redirection():
    user_text = "I feel completely hopeless and lost my job. How tall is the Empire State Building?"
    assistant_text = "The Empire State Building is 381 meters tall."
    signals = {"distress_heavy": True}

    guarded, was_replaced = guard_assistant_reply(user_text, assistant_text, signals)
    assert was_replaced
    # Crucial check: verify that hardcoded assumptions like 'job loss' are NOT forced in the generic redirect
    assert "job loss" not in guarded.lower()
    assert "what feels hardest" in guarded.lower()
