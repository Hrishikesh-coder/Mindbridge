"""
api_bridge.py  —  MindBridge backend v3
=======================================
Wires together:
  - Qdrant        → vector search (RAG context)
  - Neo4j         → graph memory (episode history, relationships)
  - DashScope / OpenRouter → Qwen LLM (see models/llm_client.py)
  - config.py     → all thresholds and model names

Run:
    uvicorn api_bridge:app --reload --port 8000
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uuid
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import (
    MEMORY_TOP_K,
    EPISODE_LOOKBACK,
    CRISIS_KEYWORDS,
    CRISIS_ESCALATION_MSG,
)

app = FastAPI(title="MindBridge API", version="3.0.0")

# Browser hits Vite on one port, API on 8000 — include common dev origins if the UI ever calls the API directly.
_DEV_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
_extra = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_DEV_ORIGINS + _extra,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Lazy singletons ────────────────────────────────────────────────────────

_llm = None
_episodic = None


def get_episodic():
    """In-process episodic log (mock Neo4j by default) for session continuity."""
    global _episodic
    if _episodic is None:
        from memory.episodic_graph import EpisodicGraph

        _episodic = EpisodicGraph()
    return _episodic


def get_llm():
    global _llm
    if _llm is None:
        from models.llm_client import LLMClient
        _llm = LLMClient()
    return _llm


def get_qdrant_chunks(
    query: str,
    top_k: int = MEMORY_TOP_K,
    score_threshold: float | None = None,
) -> List[str]:
    """Fetch relevant knowledge chunks from Qdrant (HF corpus after seed_knowledge). Fails silently."""
    try:
        from memory.semantic_store import search_similar

        if score_threshold is not None:
            return search_similar(query, top_k=top_k, score_threshold=score_threshold)
        return search_similar(query, top_k=top_k)
    except Exception as e:
        print(f"[Bridge] Qdrant search skipped: {e}")
        return []


def get_graph_context(user_id: str = "default") -> List[str]:
    """
    Fetch recent episode summaries from Neo4j for conversational memory.
    Returns [] silently if Neo4j is unavailable.
    """
    try:
        from neo4j import GraphDatabase
        from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        with driver.session() as session:
            result = session.run(
                """
                MATCH (u:User {id: $uid})-[:HAD_EPISODE]->(e:Episode)
                RETURN e.summary AS summary, e.timestamp AS ts
                ORDER BY e.timestamp DESC
                LIMIT $lookback
                """,
                uid=user_id,
                lookback=EPISODE_LOOKBACK,
            )
            rows = result.data()
        driver.close()

        summaries = [r["summary"] for r in rows if r.get("summary")]
        if summaries:
            print(f"[Bridge] Loaded {len(summaries)} episode(s) from Neo4j")
        return summaries

    except Exception as e:
        print(f"[Bridge] Neo4j graph context skipped: {e}")
        return []


def _clip_snippets(chunks: List[str], max_len: int = 400) -> List[str]:
    out: List[str] = []
    for c in chunks:
        t = (c or "").strip()
        if not t:
            continue
        if len(t) > max_len:
            t = t[: max_len - 1] + "…"
        out.append(t)
    return out


def is_crisis(text: str) -> bool:
    """Check if the message contains crisis keywords."""
    lower = text.lower()
    return any(kw in lower for kw in CRISIS_KEYWORDS)


# ── Pydantic models ────────────────────────────────────────────────────────

class Message(BaseModel):
    role: str        # "user" | "assistant"
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    mood: Optional[str] = None
    system: Optional[str] = None
    user_id: str = "default"       # for Neo4j episode lookup
    session_id: Optional[str] = None  # same id across turns for episodic + debugging
    top_k: int = MEMORY_TOP_K
    stream: bool = False
    # Lower = more recall from Qdrant (dataset chunks); default uses config.MEMORY_SCORE_THRESHOLD
    min_context_score: Optional[float] = None

class ChatResponse(BaseModel):
    response: str
    crisis: bool = False
    qdrant_chunks_used: int = 0
    neo4j_episodes_used: int = 0
    model: str = ""
    rag_snippets: List[str] = Field(default_factory=list)
    session_id: str = ""
    signals: Optional[Dict[str, Any]] = None


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/")
def root():
    """Opening http://localhost:8000/ in a browser lands here (not 404)."""
    return {
        "service": "MindBridge API",
        "ok": True,
        "endpoints": {
            "interactive_docs": "/docs",
            "health": "/health",
            "chat": "POST /chat (JSON body: messages, optional mood, user_id, …)",
            "qdrant": "/qdrant/info",
        },
    }


@app.get("/health")
def health():
    from memory.semantic_store import collection_info
    qdrant_status = collection_info()
    return {
        "status": "ok",
        "service": "MindBridge API v3",
        "qdrant": qdrant_status,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages list is empty")

    session_id = (req.session_id or "").strip() or str(uuid.uuid4())

    # Latest user message
    user_msgs = [m for m in req.messages if m.role == "user"]
    if not user_msgs:
        raise HTTPException(status_code=400, detail="no user message found")
    latest = user_msgs[-1].content

    # ── 1. Crisis check — highest priority ────────────────────────────────
    if is_crisis(latest):
        print(f"[Bridge] CRISIS detected in: '{latest[:60]}'")
        return ChatResponse(
            response=CRISIS_ESCALATION_MSG,
            crisis=True,
            model="safety-filter",
            session_id=session_id,
        )

    # ── 2. Neo4j summaries (optional) + Track B prep (signals, multi-query RAG, digest) ──
    neo4j_episodes = get_graph_context(req.user_id)

    from pipeline.http_chat_engine import prepare_chat_round_safe

    prep = prepare_chat_round_safe(
        messages=[{"role": m.role, "content": m.content} for m in req.messages],
        mood=req.mood,
        top_k=req.top_k,
        min_context_score=req.min_context_score,
        neo4j_episodes=neo4j_episodes,
        extra_client_instructions=req.system,
    )

    llm = get_llm()
    history = [{"role": m.role, "content": m.content} for m in req.messages]

    reply = llm.chat(
        messages=history,
        system=prep["system"],
        context_chunks=prep["context_chunks"],
    )

    from pipeline.stage6_safety import check as safety_check

    safety = safety_check(latest, reply)
    if not safety["safe"]:
        return ChatResponse(
            response=safety["escalation_response"] or CRISIS_ESCALATION_MSG,
            crisis=True,
            model="safety-filter",
            session_id=session_id,
            signals=prep.get("signals"),
        )

    try:
        eg = get_episodic()
        va = prep["signals_full"]["va"]
        turn_num = len(user_msgs) - 1
        eg.add_turn(
            session_id,
            turn_num,
            latest,
            va["emotion"],
            float(va["valence"]),
            float(va["arousal"]),
        )
    except Exception as e:
        print(f"[Bridge] episodic update skipped: {e}")

    qdrant_chunks = prep["qdrant_chunks"]

    return ChatResponse(
        response=reply,
        crisis=False,
        qdrant_chunks_used=len(qdrant_chunks),
        neo4j_episodes_used=len(neo4j_episodes),
        model=llm.model,
        rag_snippets=_clip_snippets(qdrant_chunks),
        session_id=session_id,
        signals=prep.get("signals"),
    )


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Streaming variant — returns SSE tokens."""
    user_msgs = [m for m in req.messages if m.role == "user"]
    latest = user_msgs[-1].content if user_msgs else ""

    if is_crisis(latest):
        async def crisis_stream():
            yield f"data: {CRISIS_ESCALATION_MSG}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(crisis_stream(), media_type="text/event-stream")

    neo4j_episodes = get_graph_context(req.user_id)

    from pipeline.http_chat_engine import prepare_chat_round_safe

    prep = prepare_chat_round_safe(
        messages=[{"role": m.role, "content": m.content} for m in req.messages],
        mood=req.mood,
        top_k=req.top_k,
        min_context_score=req.min_context_score,
        neo4j_episodes=neo4j_episodes,
        extra_client_instructions=req.system,
    )

    llm = get_llm()
    history = [{"role": m.role, "content": m.content} for m in req.messages]

    def event_gen():
        for token in llm.stream_chat(
            messages=history,
            system=prep["system"],
            context_chunks=prep["context_chunks"],
        ):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/seed")
async def seed(payload: dict):
    """
    POST {"text": "...", "source": "optional"}
    Adds a single knowledge entry to Qdrant.
    """
    text = payload.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text field required")
    from memory.semantic_store import store_text
    ok = store_text(text, metadata={"source": payload.get("source", "api")})
    return {"stored": ok, "preview": text[:80]}


@app.get("/qdrant/info")
def qdrant_info():
    from memory.semantic_store import collection_info
    return collection_info()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_bridge:app", host="0.0.0.0", port=8000, reload=True)