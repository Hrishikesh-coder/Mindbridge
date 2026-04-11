"""
api_bridge.py  —  MindBridge backend v3
=======================================
Wires together:
  - Qdrant        → vector search (RAG context)
  - Neo4j         → graph memory (episode history, relationships)
  - OpenRouter    → Qwen LLM
  - config.py     → all thresholds and model names

Run:
    uvicorn api_bridge:app --reload --port 8000
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, List

from config import (
    MEMORY_TOP_K,
    EPISODE_LOOKBACK,
    CRISIS_KEYWORDS,
    CRISIS_ESCALATION_MSG,
)

app = FastAPI(title="MindBridge API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Lazy singletons ────────────────────────────────────────────────────────

_llm = None

def get_llm():
    global _llm
    if _llm is None:
        from models.llm_client import LLMClient
        _llm = LLMClient()
    return _llm


def get_qdrant_chunks(query: str, top_k: int = MEMORY_TOP_K) -> List[str]:
    """Fetch relevant knowledge chunks from Qdrant. Fails silently."""
    try:
        from memory.semantic_store import search_similar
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
    top_k: int = MEMORY_TOP_K
    stream: bool = False

class ChatResponse(BaseModel):
    response: str
    crisis: bool = False
    qdrant_chunks_used: int = 0
    neo4j_episodes_used: int = 0
    model: str = ""


# ── Endpoints ──────────────────────────────────────────────────────────────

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
        )

    # ── 2. Qdrant — fetch relevant knowledge chunks ────────────────────────
    qdrant_chunks = get_qdrant_chunks(latest, top_k=req.top_k)

    # ── 3. Neo4j — fetch past episode summaries ────────────────────────────
    neo4j_episodes = get_graph_context(req.user_id)

    # ── 4. Build context block ─────────────────────────────────────────────
    context_parts: List[str] = []

    if neo4j_episodes:
        context_parts.append(
            "Previous session context:\n" + "\n".join(f"- {s}" for s in neo4j_episodes)
        )

    if qdrant_chunks:
        context_parts.append(
            "Relevant knowledge:\n" + "\n".join(f"- {c}" for c in qdrant_chunks)
        )

    # ── 5. System prompt ───────────────────────────────────────────────────
    mood_prefix = f"The user is currently feeling {req.mood}. " if req.mood else ""
    base_system = (
        f"{mood_prefix}"
        "You are MindBridge, a compassionate, empathetic mental health support assistant. "
        "Be warm, non-judgmental, and supportive. Ask one thoughtful follow-up question. "
        "Encourage professional help when appropriate. Keep responses concise (2-4 sentences). "
        "Never diagnose. Focus on emotional support and evidence-based coping strategies."
    )

    system = req.system or base_system

    # ── 6. Call Qwen via OpenRouter ────────────────────────────────────────
    llm = get_llm()
    history = [{"role": m.role, "content": m.content} for m in req.messages]

    reply = llm.chat(
        messages=history,
        system=system,
        context_chunks=context_parts if context_parts else None,
    )

    return ChatResponse(
        response=reply,
        crisis=False,
        qdrant_chunks_used=len(qdrant_chunks),
        neo4j_episodes_used=len(neo4j_episodes),
        model=llm.model,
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

    qdrant_chunks  = get_qdrant_chunks(latest, top_k=req.top_k)
    neo4j_episodes = get_graph_context(req.user_id)

    context_parts = []
    if neo4j_episodes:
        context_parts.append("Previous session context:\n" + "\n".join(f"- {s}" for s in neo4j_episodes))
    if qdrant_chunks:
        context_parts.append("Relevant knowledge:\n" + "\n".join(f"- {c}" for c in qdrant_chunks))

    mood_prefix = f"The user is feeling {req.mood}. " if req.mood else ""
    system = f"{mood_prefix}You are MindBridge, a compassionate mental health support assistant. Be warm and concise."

    llm = get_llm()
    history = [{"role": m.role, "content": m.content} for m in req.messages]

    def event_gen():
        for token in llm.stream_chat(
            messages=history,
            system=system,
            context_chunks=context_parts if context_parts else None,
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