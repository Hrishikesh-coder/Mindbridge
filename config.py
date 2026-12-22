# config.py
import os

# ── Neo4j ──────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

# ── Qdrant ─────────────────────────────────────────────
QDRANT_HOST       = os.getenv("QDRANT_HOST", ":memory:")   # swap to "localhost" for persistent
QDRANT_PORT       = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION = "mindbridge_kb"

# ── Embedding model ────────────────────────────────────
EMBEDDER_MODEL = "all-MiniLM-L6-v2"   # 384-dim, fast, good enough for dev
EMBED_DIM      = 384

# ── Emotion / VA classifier ────────────────────────────
VA_MODEL = "j-hartmann/emotion-english-distilroberta-base"

# ── NLI grounding model ────────────────────────────────
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"

# ── Pipeline thresholds ────────────────────────────────
VA_IMPLICIT_DISTRESS_VALENCE    = -0.5   # below this = possible implicit distress
VA_IMPLICIT_DISTRESS_CONFIDENCE = 0.60   # AND confidence below this = flag it
IDP_DIVERGENCE_THRESHOLD        = 0.40   # lexical divergence score to flag fabrication
NLI_UNANCHORED_THRESHOLD        = 0.70   # NLI confidence to call a span unanchored
MEMORY_TOP_K                    = 3      # how many docs to retrieve from Qdrant
MEMORY_SCORE_THRESHOLD          = float(os.getenv("MEMORY_SCORE_THRESHOLD", "0.28"))
EPISODE_LOOKBACK                = 5      # how many past turns to include in prompt

# ── Track B / HTTP chat ─────────────────────────────────
CHAT_MULTIQUERY_RAG = os.getenv("CHAT_MULTIQUERY_RAG", "true").lower() in (
    "1",
    "true",
    "yes",
)
# "vector" (multi/single query per CHAT_MULTIQUERY_RAG) or "hybrid" (vector + knowledge graph, RRF).
CHAT_RETRIEVAL_MODE = os.getenv("CHAT_RETRIEVAL_MODE", "vector").lower()
CHAT_TRANSCRIPT_MAX_MESSAGES = int(os.getenv("CHAT_TRANSCRIPT_MAX_MESSAGES", "20"))

# Cross-session memory: inject summaries from conversation_log.json (same user_id) into the system prompt
PAST_MEMORY_FROM_LOG = os.getenv("PAST_MEMORY_FROM_LOG", "true").lower() in (
    "1",
    "true",
    "yes",
)
PAST_MEMORY_MAX_SESSIONS = int(os.getenv("PAST_MEMORY_MAX_SESSIONS", "4"))
PAST_MEMORY_MAX_TURNS_PER_SESSION = int(os.getenv("PAST_MEMORY_MAX_TURNS_PER_SESSION", "5"))
PAST_MEMORY_MAX_CHARS_PER_MESSAGE = int(os.getenv("PAST_MEMORY_MAX_CHARS_PER_MESSAGE", "240"))

# Flat JSON for LLM counsel evaluation (user + assistant per turn)
# Privacy: both logs hold raw user messages, so they are OFF unless explicitly enabled.
# See docs/RESPONSIBLE_AI.md.
CONVERSATION_LOG_ENABLED = os.getenv("CONVERSATION_LOG_ENABLED", "false").lower() in (
    "1",
    "true",
    "yes",
)
COUNSEL_EVAL_LOG_ENABLED = os.getenv("COUNSEL_EVAL_LOG_ENABLED", "false").lower() in (
    "1",
    "true",
    "yes",
)

# ── Safety (India-first) ─────────────────────────────────────────────
CRISIS_KEYWORDS = frozenset(
    {
        "suicide",
        "suicidal",
        "kill myself",
        "killing myself",
        "end my life",
        "end it all",
        "self-harm",
        "self harm",
        "hurt myself",
        "want to die",
        "wanna die",
        "wish i was dead",
        "wish i were dead",
        "better off dead",
        "can't go on",
        "cant go on",
        "no reason to live",
        "hang myself",
        "overdose on purpose",
        "end everything",
        "no will to live",
    }
)

# ── Helplines (single source of truth) ───────────────────────────────
# Every number shown to users comes from this list. Re-verify against the
# official source before each release; record the date and source in
# docs/HELPLINES.md. tests/test_helplines.py checks both messages below use
# exactly these numbers.
HELPLINES_LAST_VERIFIED = "2026-12-16"
HELPLINES_INDIA = [
    {
        "name": "Tele MANAS",
        "desc": "National Tele Mental Health Programme, Govt. of India",
        "numbers": ["14416", "1800-891-4416"],
        "hours": "24x7, free",
        "url": "https://telemanas.mohfw.gov.in",
    },
    {
        "name": "KIRAN",
        "desc": "Mental Health Rehabilitation Helpline, Govt. of India",
        "numbers": ["1800-599-0019"],
        "hours": "24x7, free",
        "url": None,
    },
    {
        "name": "iCall",
        "desc": "TISS psychosocial helpline",
        "numbers": ["9152987821"],
        "hours": "Mon-Sat, about 8 AM-10 PM IST; not 24x7",
        "url": "https://icallhelpline.org",
    },
    {
        "name": "Emergency",
        "desc": "police / ambulance",
        "numbers": ["112"],
        "hours": "24x7",
        "url": None,
    },
]
INTERNATIONAL_HELPLINE_DIRECTORY = "https://findahelpline.com"


def _helpline_line(h: dict, with_desc: bool) -> str:
    nums = " or ".join(f"**{n}**" for n in h["numbers"])
    label = f"**{h['name']}**" + (f" ({h['desc']})" if with_desc and h.get("desc") else "")
    line = f"• {label}: {nums} ({h['hours']})"
    if h.get("url"):
        line += f" — {h['url']}"
    return line


def _helpline_block(with_desc: bool) -> str:
    return "\n".join(_helpline_line(h, with_desc) for h in HELPLINES_INDIA)


# Full override when explicit self-harm / suicide language is detected (before LLM).
CRISIS_ESCALATION_MSG = (
    "Thank you for trusting me with something so heavy. What you have shared sounds like you may be "
    "in real danger, and you deserve immediate help from a trained human — this app cannot replace that.\n\n"
    "**India — please contact one of these now:**\n"
    + _helpline_block(with_desc=True)
    + "\n\nIf you are unsafe right now, call **112** or go to the nearest hospital emergency department.\n"
    f"Outside India: {INTERNATIONAL_HELPLINE_DIRECTORY}\n\n"
    "You are not alone, and reaching out is a brave step."
)

# Appended after a normal model reply when distress is high but keyword crisis did not fire.
INDIA_SUPPORT_FOOTER = (
    "If you would like to speak with a trained counsellor in **India**, these services are run for public support:\n"
    + _helpline_block(with_desc=False)
    + "\n\nIf things ever feel unbearable, contacting one of the numbers above is a strong and sensible step."
)

# When classifier valence is very low + emotion is sadness/fear, append INDIA_SUPPORT_FOOTER.
SUPPORT_FOOTER_VALENCE_THRESHOLD = float(
    os.getenv("SUPPORT_FOOTER_VALENCE_THRESHOLD", "-0.62")
)
SUPPORT_FOOTER_CONFIDENCE_MIN = float(
    os.getenv("SUPPORT_FOOTER_CONFIDENCE_MIN", "0.42")
)
SUPPORT_FOOTER_EMOTIONS = frozenset({"sadness", "fear"})

ENABLE_ELEVATED_SUPPORT_FOOTER = os.getenv(
    "ENABLE_ELEVATED_SUPPORT_FOOTER", "true"
).lower() in ("1", "true", "yes")