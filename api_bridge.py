"""
MindBridge API Bridge
Connects the React frontend to the existing memory/pipeline backend.
Run with: uvicorn api_bridge:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import sys, os

# ── Add project root to path so we can import existing modules ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = FastAPI(title="MindBridge API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / Response models ──
class Message(BaseModel):
    role: str   # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    mood: Optional[str] = None
    system: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    sources: Optional[List[str]] = None


# ── Lazy-load your existing pipeline ──
_pipeline = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        try:
            # ── Option A: import your existing pipeline directly ──
            # Adjust the import path to match your project structure:
            # e.g. from pipeline.chat_pipeline import MindBridgePipeline
            # _pipeline = MindBridgePipeline()

            # ── Option B: import llm_client directly ──
            from models.llm_client import LLMClient
            _pipeline = LLMClient()
        except ImportError as e:
            print(f"Warning: Could not load pipeline ({e}). Using fallback.")
            _pipeline = "fallback"
    return _pipeline


@app.get("/health")
def health():
    return {"status": "ok", "service": "MindBridge API"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    pipeline = get_pipeline()

    # Build history string for context
    history = [{"role": m.role, "content": m.content} for m in req.messages]
    user_message = history[-1]["content"] if history else ""

    system_prompt = req.system or (
        "You are MindBridge, a compassionate mental health support assistant. "
        "Be warm, non-judgmental, and supportive. Keep responses concise (2-4 sentences). "
        "Never diagnose. Focus on emotional support and evidence-based coping strategies."
    )

    if req.mood:
        system_prompt = f"The user is feeling {req.mood}. " + system_prompt

    try:
        # ── Try using your existing pipeline ──
        if pipeline != "fallback":
            # Adjust this call to match your LLMClient / pipeline API:
            # e.g. response = pipeline.chat(user_message, history=history, system=system_prompt)
            response = pipeline.generate(
                messages=history,
                system=system_prompt,
            )
            if isinstance(response, dict):
                reply = response.get("response") or response.get("message") or str(response)
            else:
                reply = str(response)
        else:
            raise RuntimeError("Pipeline not loaded")

    except Exception as e:
        # ── Fallback: call LLM directly via llm_client ──
        print(f"Pipeline error: {e} — attempting direct LLM call")
        try:
            from models.llm_client import LLMClient
            client = LLMClient()
            reply = client.chat(messages=history, system=system_prompt)
        except Exception as e2:
            print(f"Direct LLM call also failed: {e2}")
            reply = (
                "I'm here for you. It seems I'm having a small technical issue "
                "right now. Please try again in a moment."
            )

    return ChatResponse(response=reply)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_bridge:app", host="0.0.0.0", port=8000, reload=True)
