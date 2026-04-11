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

# ── Safety ─────────────────────────────────────────────
CRISIS_KEYWORDS = {
    "suicide", "kill myself", "self-harm", "end my life",
    "want to die", "hurt myself", "i want to die",
    "can't go on", "no reason to live",
}

CRISIS_ESCALATION_MSG = (
    "I hear you, and I'm genuinely concerned about what you've shared. "
    "Please reach out to a crisis helpline right now — you deserve real human support.\n\n"
    "India: iCall — 9152987821\n"
    "International: findahelpline.com\n\n"
    "You are not alone."
)