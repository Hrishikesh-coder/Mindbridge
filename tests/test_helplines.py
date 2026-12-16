"""
Every helpline number a user can see must come from config.HELPLINES_INDIA,
and every surface (crisis override, elevated footer, web UI sidebar) must show
the same set. A stale or mistyped number in a crisis path is a safety bug.
"""

import datetime as dt
import os
import re

import config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANONICAL = {n for h in config.HELPLINES_INDIA for n in h["numbers"]}
_PHONE = re.compile(r"(?<![\d-])(?:1800-\d{3}-\d{4}|\d{10}|\d{5}|112)(?![\d-])")


def _numbers_in(text: str) -> set[str]:
    return set(_PHONE.findall(text))


def test_crisis_message_lists_every_canonical_number_and_nothing_else():
    assert _numbers_in(config.CRISIS_ESCALATION_MSG) == CANONICAL


def test_support_footer_lists_every_canonical_number_and_nothing_else():
    assert _numbers_in(config.INDIA_SUPPORT_FOOTER) == CANONICAL


def test_web_ui_sidebar_matches_canonical_numbers():
    with open(os.path.join(ROOT, "frontend", "src", "App.jsx"), encoding="utf-8") as f:
        jsx = f.read()
    shown = _numbers_in(re.sub(r'href="tel:[^"]*"', "", jsx))
    tel_links = {re.sub(r"\D", "", t) for t in re.findall(r'href="tel:([^"]*)"', jsx)}
    assert CANONICAL <= shown, f"missing in UI: {CANONICAL - shown}"
    assert tel_links <= {re.sub(r"\D", "", n) for n in CANONICAL}, "tel: link not in canonical list"


def test_hours_are_stated_for_every_helpline():
    for h in config.HELPLINES_INDIA:
        assert h["hours"], h["name"]
        assert h["hours"] in config.CRISIS_ESCALATION_MSG


def test_helplines_verified_within_last_six_months():
    """Forces a periodic re-check (see docs/HELPLINES.md). Bump the date only after re-verifying."""
    verified = dt.date.fromisoformat(config.HELPLINES_LAST_VERIFIED)
    assert (dt.date.today() - verified).days <= 183, (
        "Helplines not re-verified in 6 months: check each against its official source, "
        "update docs/HELPLINES.md and config.HELPLINES_LAST_VERIFIED."
    )
