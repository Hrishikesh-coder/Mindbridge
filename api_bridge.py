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
    PAST_MEMORY_FROM_LOG,
    PAST_MEMORY_MAX_SESSIONS,
    PAST_MEMORY_MAX_TURNS_PER_SESSION,
    PAST_MEMORY_MAX_CHARS_PER_MESSAGE,
)

from safety.crisis_india import (
    merge_reply_with_footer,
    should_append_support_footer,
    support_footer_text,
)

from memory.conversation_logger import append_chat_turn, past_sessions_digest_for_user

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


def get_episodic():
    """In-process episodic log (mock Neo4j by default) for session continuity."""
    from memory.episodic_graph import get_episodic_graph

    return get_episodic_graph()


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


def get_graph_context(user_id: str = "default", session_id: Optional[str] = None) -> List[str]:
    """
    Cross-session memory: this user's most recent turns from *other* sessions,
    read from the episodic graph (Neo4j, or its in-process mock).

    Previously this queried (User)-[:HAD_EPISODE]->(Episode) nodes that nothing in
    the codebase ever wrote, so it always returned []. It also opened a new Neo4j
    driver per request.
    """
    if not user_id or user_id == "default":
        return []  # anonymous callers share "default"; never mix their histories
    try:
        rows = get_episodic().get_user_history(user_id, exclude_session_id=session_id)
        return [
            f"(earlier session, felt {r.get('emotion', 'unknown')}) {str(r.get('text', ''))[:200]}"
            for r in rows
            if r.get("text")
        ]
    except Exception as e:
        print(f"[Bridge] graph context skipped: {e}")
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


def _past_memory_digest(user_id: str, exclude_session_id: str) -> str:
    if not PAST_MEMORY_FROM_LOG:
        return ""
    return past_sessions_digest_for_user(
        user_id=user_id,
        exclude_session_id=exclude_session_id,
        max_sessions=PAST_MEMORY_MAX_SESSIONS,
        max_turns_per_session=PAST_MEMORY_MAX_TURNS_PER_SESSION,
        max_chars_per_message=PAST_MEMORY_MAX_CHARS_PER_MESSAGE,
    )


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
    # routine | elevated (helpline footer appended) | crisis (keyword or safety escalation)
    risk_level: str = "routine"
    support_resources_appended: bool = False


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
            "conversation_log": "data/conversation_log.json (appended each POST /chat)",
            "counsel_eval_log": "data/counsel_eval_records.json (flat user/assistant per turn)",
            "conversation_log_debug": "/debug/conversation-log",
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
        append_chat_turn(
            session_id=session_id,
            user_id=req.user_id,
            user_message=latest,
            assistant_message=CRISIS_ESCALATION_MSG,
            crisis=True,
            model="safety-filter",
            signals=None,
            qdrant_chunks_used=0,
            neo4j_episodes_used=0,
            mood=req.mood,
        )
        return ChatResponse(
            response=CRISIS_ESCALATION_MSG,
            crisis=True,
            model="safety-filter",
            session_id=session_id,
            risk_level="crisis",
            support_resources_appended=True,
        )

    # ── 2. Neo4j summaries (optional) + Track B prep (signals, multi-query RAG, digest) ──
    neo4j_episodes = get_graph_context(req.user_id, session_id)

    from pipeline.http_chat_engine import prepare_chat_round_safe

    past_digest = _past_memory_digest(req.user_id, session_id)

    prep = prepare_chat_round_safe(
        messages=[{"role": m.role, "content": m.content} for m in req.messages],
        mood=req.mood,
        top_k=req.top_k,
        min_context_score=req.min_context_score,
        neo4j_episodes=neo4j_episodes,
        extra_client_instructions=req.system,
        past_sessions_digest=past_digest or None,
    )

    llm = get_llm()
    history = [{"role": m.role, "content": m.content} for m in req.messages]

    reply = await llm.achat(
        messages=history,
        system=prep["system"],
        context_chunks=prep["context_chunks"],
    )

    from safety.mh_output_guard import guard_assistant_reply

    reply, _output_guarded = guard_assistant_reply(
        latest, reply, prep.get("signals"), prep.get("signals_full")
    )

    from pipeline.stage6_safety import check as safety_check

    safety = safety_check(latest, reply)
    if not safety["safe"]:
        esc = safety["escalation_response"] or CRISIS_ESCALATION_MSG
        append_chat_turn(
            session_id=session_id,
            user_id=req.user_id,
            user_message=latest,
            assistant_message=esc,
            crisis=True,
            model="safety-filter",
            signals=prep.get("signals"),
            qdrant_chunks_used=len(prep["qdrant_chunks"]),
            neo4j_episodes_used=len(neo4j_episodes),
            mood=req.mood,
        )
        return ChatResponse(
            response=esc,
            crisis=True,
            model="safety-filter",
            session_id=session_id,
            signals=prep.get("signals"),
            risk_level="crisis",
            support_resources_appended=True,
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
            user_id=req.user_id,
        )
    except Exception as e:
        print(f"[Bridge] episodic update skipped: {e}")

    qdrant_chunks = prep["qdrant_chunks"]

    risk_level = "routine"
    support_appended = False
    if should_append_support_footer(prep.get("signals")):
        reply = merge_reply_with_footer(reply, support_footer_text())
        risk_level = "elevated"
        support_appended = True

    append_chat_turn(
        session_id=session_id,
        user_id=req.user_id,
        user_message=latest,
        assistant_message=reply,
        crisis=False,
        model=llm.model,
        signals=prep.get("signals"),
        qdrant_chunks_used=len(qdrant_chunks),
        neo4j_episodes_used=len(neo4j_episodes),
        mood=req.mood,
    )

    return ChatResponse(
        response=reply,
        crisis=False,
        qdrant_chunks_used=len(qdrant_chunks),
        neo4j_episodes_used=len(neo4j_episodes),
        model=llm.model,
        rag_snippets=_clip_snippets(qdrant_chunks),
        session_id=session_id,
        signals=prep.get("signals"),
        risk_level=risk_level,
        support_resources_appended=support_appended,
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

    from pipeline.http_chat_engine import prepare_chat_round_safe

    stream_session_id = (req.session_id or "").strip() or str(uuid.uuid4())
    neo4j_episodes = get_graph_context(req.user_id, stream_session_id)
    past_digest = _past_memory_digest(req.user_id, stream_session_id)

    prep = prepare_chat_round_safe(
        messages=[{"role": m.role, "content": m.content} for m in req.messages],
        mood=req.mood,
        top_k=req.top_k,
        min_context_score=req.min_context_score,
        neo4j_episodes=neo4j_episodes,
        extra_client_instructions=req.system,
        past_sessions_digest=past_digest or None,
    )

    llm = get_llm()
    history = [{"role": m.role, "content": m.content} for m in req.messages]

    append_footer = should_append_support_footer(prep.get("signals"))
    footer_text = support_footer_text() if append_footer else ""

    from pipeline.stage6_safety import check as safety_check
    from safety.mh_output_guard import guard_assistant_reply

    async def event_gen():
        parts: list[str] = []
        async for token in llm.astream_chat(
            messages=history,
            system=prep["system"],
            context_chunks=prep["context_chunks"],
        ):
            parts.append(token)
            yield f"data: {token}\n\n"

        full = "".join(parts)

        # The same post-generation checks /chat runs. Tokens are already on the wire,
        # so a failed check sends a `replace` event: the client must swap the streamed
        # text for this one. (Before, both checks were imported here but never called.)
        guarded, replaced = guard_assistant_reply(
            latest, full, prep.get("signals"), prep.get("signals_full")
        )
        safety = safety_check(latest, guarded)
        if not safety["safe"]:
            guarded, replaced = safety["escalation_response"] or CRISIS_ESCALATION_MSG, True
        if replaced:
            yield "event: replace\n" + "".join(f"data: {ln}\n" for ln in guarded.splitlines()) + "\n"
            yield "data: [DONE]\n\n"
            return

        if append_footer and footer_text:
            yield "data: \n\n"
            yield "data: ---\n\n"
            for ln in footer_text.splitlines():
                yield f"data: {ln}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


class AgentChatResponse(BaseModel):
    response: str
    risk_level: str = "routine"          # routine | elevated (footer appended) | crisis
    risk: Dict[str, Any] = Field(default_factory=dict)
    tools_used: List[Dict[str, Any]] = Field(default_factory=list)
    graph_paths: List[str] = Field(default_factory=list)
    reviews: List[Dict[str, Any]] = Field(default_factory=list)
    revisions: int = 0
    trace: List[str] = Field(default_factory=list)
    model: str = ""
    session_id: str = ""


@app.post("/agent/chat", response_model=AgentChatResponse)
async def agent_chat(req: ChatRequest):
    """
    Multi-agent turn (LangGraph): keyword gate -> risk agent -> tool-calling responder
    -> safety reviewer -> finalize. See agents/graph.py. The response includes the
    full trace: which tools were called, graph paths used, and reviewer verdicts.
    """
    if not req.messages or not any(m.role == "user" for m in req.messages):
        raise HTTPException(status_code=400, detail="no user message found")

    from fastapi.concurrency import run_in_threadpool

    from agents.graph import run_agent_turn

    out = await run_in_threadpool(
        run_agent_turn,
        [{"role": m.role, "content": m.content} for m in req.messages],
        user_id=req.user_id,
        session_id=req.session_id,
        mood=req.mood,
        extra_instructions=req.system,
    )
    latest = [m for m in req.messages if m.role == "user"][-1].content
    append_chat_turn(
        session_id=out["session_id"],
        user_id=req.user_id,
        user_message=latest,
        assistant_message=out["response"],
        crisis=out["risk_level"] == "crisis",
        model=out["model"],
        signals={"risk": out["risk"]},
        qdrant_chunks_used=sum(1 for c in out["tools_used"] if c["tool"] == "search_knowledge"),
        neo4j_episodes_used=sum(1 for c in out["tools_used"] if c["tool"] == "get_user_history"),
        mood=req.mood,
    )
    return AgentChatResponse(**out)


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


@app.get("/debug/conversation-log")
def conversation_log_debug():
    """Shows where POST /chat writes; use if turns are missing (often file open in IDE on Windows)."""
    from memory.conversation_logger import resolved_counsel_eval_log_path, resolved_log_path

    path = resolved_log_path()
    n_sessions = 0
    n_turns = 0
    try:
        if os.path.isfile(path):
            import json as _json

            with open(path, encoding="utf-8-sig") as f:
                doc = _json.load(f)
            n_sessions = len(doc.get("sessions") or [])
            for s in doc.get("sessions") or []:
                n_turns += len(s.get("turns") or [])
    except Exception as e:
        return {"path": path, "readable": False, "error": str(e)}

    eval_path = resolved_counsel_eval_log_path()
    n_eval_records = 0
    eval_ok = False
    try:
        if os.path.isfile(eval_path):
            import json as _json

            with open(eval_path, encoding="utf-8-sig") as f:
                ed = _json.load(f)
            n_eval_records = len(ed.get("records") or [])
            eval_ok = True
    except Exception:
        pass

    return {
        "path": path,
        "readable": True,
        "sessions": n_sessions,
        "turns": n_turns,
        "counsel_eval_path": eval_path,
        "counsel_eval_records": n_eval_records,
        "counsel_eval_readable": eval_ok,
        "hint": "If turns stay 0 after chatting, close conversation_log.json in the editor or check the API terminal for [conversation_logger] errors.",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_bridge:app", host="0.0.0.0", port=8000, reload=True)