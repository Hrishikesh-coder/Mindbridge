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

# ── LLM (Ollama local) ─────────────────────────────────
OLLAMA_URL   = os.getenv("OLLAMA_URL",   "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5")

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
COUNSEL_EVAL_LOG_ENABLED = os.getenv("COUNSEL_EVAL_LOG_ENABLED", "true").lower() in (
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

# Full override when explicit self-harm / suicide language is detected (before LLM).
CRISIS_ESCALATION_MSG = (
    "Thank you for trusting me with something so heavy. What you have shared sounds like you may be "
    "in real danger, and you deserve immediate help from a trained human — this app cannot replace that.\n\n"
    "**India — please use one of these now (many are 24x7):**\n"
    "• **Tele MANAS** (National Tele Mental Health Programme): **14416** or **1800-891-4416** — "
    "https://telemanas.mohfw.gov.in\n"
    "• **KIRAN** (Mental Health Rehabilitation Helpline): **1800-599-0019**\n"
    "• **iCall** (TISS psychosocial helpline): **9152987821** — https://icallhelpline.org (check hours)\n"
    "• **Emergency / police**: **112** — or go to the nearest hospital emergency if you are unsafe.\n\n"
    "Outside India: https://findahelpline.com\n\n"
    "You are not alone, and reaching out is a brave step."
)

# Appended after a normal model reply when distress is high but keyword crisis did not fire.
INDIA_SUPPORT_FOOTER = (
    "If you would like to speak with a trained counsellor in **India**, these services are run for public support "
    "(availability can vary; check official sites for updates):\n"
    "• **Tele MANAS**: **14416** or **1800-891-4416** — https://telemanas.mohfw.gov.in\n"
    "• **KIRAN**: **1800-599-0019**\n"
    "• **iCall**: **9152987821** — https://icallhelpline.org\n"
    "• **Emergency**: **112** if you are in immediate danger.\n\n"
    "If things ever feel unbearable, contacting one of the numbers above is a strong and sensible step."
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