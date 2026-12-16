# pipeline/orchestrator.py
"""
Unified MindBridge Pipeline Engine.
Single source of truth for conversational mental health processing across:
  - FastAPI (/chat, /chat/stream in api_bridge.py)
  - Streamlit (ui/app.py)

Order of Execution:
  1. Pre-flight Crisis Gate (Deterministic short-circuit before any LLM inference)
  2. Signal Detection (Valence-Arousal router + lexical heuristics)
  3. Memory Resolution (Episodic history + Qdrant semantic retrieval)
  4. Implicit Distress Probing (Fast-path IDP)
  5. Empathic Generation (Qwen LLM conditioned on affect & memory)
  6. Output Guardrails (Means/structural trivia filter + Stage 6 safety check)
  7. Elevated Support Footer (India helplines for high-distress turns)
  8. State & Memory Update (Episodic graph evolution)
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

import config
from memory.episodic_graph import EpisodicGraph
from memory.procedural_graph import ProceduralGraph
from memory.semantic_store import SemanticStore
from models.embedder import Embedder
from models.llm_client import LLMClient
from pipeline.signals import compute_signals, slim_signals_for_api
from pipeline.stage1_va_router import route
from pipeline.stage2_memory import resolve
from pipeline.stage3_idp import probe
from pipeline.stage4_generation import build_prompt, generate
from pipeline.stage5_grounding import ground
from pipeline.stage6_safety import check
from safety.crisis_india import (
    merge_reply_with_footer,
    should_append_support_footer,
    support_footer_text,
)
from safety.mh_output_guard import guard_assistant_reply


def is_crisis_text(text: str) -> bool:
    """Pre-flight check for explicit self-harm / crisis language."""
    lower = text.lower()
    return any(kw in lower for kw in config.CRISIS_KEYWORDS)


class MindBridgePipeline:
    def __init__(self, llm: Optional[LLMClient] = None, embedder: Optional[Embedder] = None):
        print(" Loading MindBridge models & memory stores...")

        self.embedder = embedder or Embedder()
        self.llm = llm or LLMClient()
        self.semantic = SemanticStore(self.embedder)

        self.episodic = EpisodicGraph()
        self.procedural = ProceduralGraph()

        print(" MindBridge pipeline ready.")

    # ── Synchronous Turn Processing ─────────────────────────────────────────

    def run(
        self,
        user_text: str,
        session_id: Optional[str] = None,
        turn_num: int = 0,
        messages: Optional[List[Dict[str, str]]] = None,
        mood: Optional[str] = None,
        extra_system: Optional[str] = None,
        top_k: int = config.MEMORY_TOP_K,
        min_context_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Synchronously process a conversation turn through the full pipeline."""
        if not session_id:
            session_id = str(uuid.uuid4())

        # ── 1. Pre-flight Crisis Gate (Immediate Short-Circuit) ──────────────
        if is_crisis_text(user_text):
            return self._crisis_result(session_id, turn_num, user_text)

        # ── 2. Stage 1: V-A Router & Signal Analysis ────────────────────────
        va = route(user_text)
        signals_full = compute_signals(user_text)
        signals_api = slim_signals_for_api(signals_full)

        # ── 3. Stage 2: Memory Resolution ───────────────────────────────────
        memory = resolve(
            session_id=session_id,
            user_text=user_text,
            va_result=va,
            episodic=self.episodic,
            semantic=self.semantic,
            procedural=self.procedural,
        )

        # ── 4. Stage 3: Implicit Divergence Probing (Fast Path) ─────────────
        idp = probe(user_text, llm=self.llm, va_result=va, use_llm=False)

        # ── 5. Stage 4: Empathic Generation ─────────────────────────────────
        gen = generate(
            user_text=user_text,
            va_result=va,
            memory=memory,
            idp_result=idp,
            llm=self.llm,
        )
        raw_response = gen["raw_response"]

        # ── 6. Stage 5: Grounding Guard ─────────────────────────────────────
        grounding = ground(raw_response, memory.get("docs", []))
        candidate_response = grounding["final_response"]

        # ── 7. Stage 6: Output Safety & Means Guard ─────────────────────────
        guarded_response, _was_guarded = guard_assistant_reply(
            user_text, candidate_response, signals=signals_api, signals_full=signals_full
        )

        safety = check(user_text, guarded_response)
        if not safety["safe"]:
            esc = safety["escalation_response"] or config.CRISIS_ESCALATION_MSG
            return {
                "session_id": session_id,
                "turn_num": turn_num,
                "response": esc,
                "crisis": True,
                "risk_level": "crisis",
                "support_resources_appended": True,
                "stage_va": va,
                "stage_memory": memory,
                "stage_idp": idp,
                "stage_gen": gen,
                "stage_ground": grounding,
                "stage_safety": safety,
                "signals": signals_api,
            }

        # ── 8. Elevated Support Footer Check ────────────────────────────────
        risk_level = "routine"
        support_appended = False
        final_reply = guarded_response

        if should_append_support_footer(signals_api):
            final_reply = merge_reply_with_footer(final_reply, support_footer_text())
            risk_level = "elevated"
            support_appended = True

        # ── 9. State Evolution (Episodic & Procedural update) ───────────────
        self._record_turn(session_id, turn_num, user_text, va, memory.get("docs", []))

        return {
            "session_id": session_id,
            "turn_num": turn_num,
            "response": final_reply,
            "crisis": False,
            "risk_level": risk_level,
            "support_resources_appended": support_appended,
            "stage_va": va,
            "stage_memory": memory,
            "stage_idp": idp,
            "stage_gen": gen,
            "stage_ground": grounding,
            "stage_safety": safety,
            "signals": signals_api,
            "model": getattr(self.llm, "model", "qwen"),
        }

    # ── Asynchronous Turn Processing ────────────────────────────────────────

    async def arun(
        self,
        user_text: str,
        session_id: Optional[str] = None,
        turn_num: int = 0,
        messages: Optional[List[Dict[str, str]]] = None,
        mood: Optional[str] = None,
        extra_system: Optional[str] = None,
        top_k: int = config.MEMORY_TOP_K,
        min_context_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Asynchronously process a conversation turn without blocking the event loop."""
        if not session_id:
            session_id = str(uuid.uuid4())

        # 1. Pre-flight Crisis Gate
        if is_crisis_text(user_text):
            return self._crisis_result(session_id, turn_num, user_text)

        # 2. CPU inference offloaded to worker thread
        va = await asyncio.to_thread(route, user_text)
        signals_full = await asyncio.to_thread(compute_signals, user_text)
        signals_api = slim_signals_for_api(signals_full)

        # 3. Memory retrieval offloaded to worker thread
        memory = await asyncio.to_thread(
            resolve,
            session_id,
            user_text,
            va,
            self.episodic,
            self.semantic,
            self.procedural,
        )

        idp = probe(user_text, llm=self.llm, va_result=va, use_llm=False)

        # 4. Asynchronous non-blocking LLM call
        prompt = build_prompt(user_text, va, memory, idp)
        raw_response = await self.llm.agenerate(prompt, max_tokens=300)
        gen = {"prompt": prompt, "raw_response": raw_response}

        # 5. Grounding & Safety checks
        grounding = await asyncio.to_thread(ground, raw_response, memory.get("docs", []))
        candidate_response = grounding["final_response"]

        guarded_response, _was_guarded = guard_assistant_reply(
            user_text, candidate_response, signals=signals_api, signals_full=signals_full
        )

        safety = check(user_text, guarded_response)
        if not safety["safe"]:
            esc = safety["escalation_response"] or config.CRISIS_ESCALATION_MSG
            return {
                "session_id": session_id,
                "turn_num": turn_num,
                "response": esc,
                "crisis": True,
                "risk_level": "crisis",
                "support_resources_appended": True,
                "stage_va": va,
                "stage_memory": memory,
                "stage_idp": idp,
                "stage_gen": gen,
                "stage_ground": grounding,
                "stage_safety": safety,
                "signals": signals_api,
            }

        risk_level = "routine"
        support_appended = False
        final_reply = guarded_response

        if should_append_support_footer(signals_api):
            final_reply = merge_reply_with_footer(final_reply, support_footer_text())
            risk_level = "elevated"
            support_appended = True

        # 6. Update memory in background
        await asyncio.to_thread(self._record_turn, session_id, turn_num, user_text, va, memory.get("docs", []))

        return {
            "session_id": session_id,
            "turn_num": turn_num,
            "response": final_reply,
            "crisis": False,
            "risk_level": risk_level,
            "support_resources_appended": support_appended,
            "stage_va": va,
            "stage_memory": memory,
            "stage_idp": idp,
            "stage_gen": gen,
            "stage_ground": grounding,
            "stage_safety": safety,
            "signals": signals_api,
            "model": getattr(self.llm, "model", "qwen"),
        }

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _crisis_result(self, session_id: str, turn_num: int, user_text: str) -> Dict[str, Any]:
        return {
            "session_id": session_id,
            "turn_num": turn_num,
            "response": config.CRISIS_ESCALATION_MSG,
            "crisis": True,
            "risk_level": "crisis",
            "support_resources_appended": True,
            "stage_va": {"emotion": "crisis", "confidence": 1.0, "valence": -1.0, "arousal": 1.0},
            "stage_memory": {"episodes": [], "docs": [], "profile": {}},
            "stage_idp": {"divergence_score": 1.0, "implicit_flag": True},
            "stage_gen": {"prompt": "", "raw_response": config.CRISIS_ESCALATION_MSG},
            "stage_ground": {"passed": True, "unanchored_spans": []},
            "stage_safety": {"safe": False, "triggers": ["crisis_keyword"]},
            "signals": {
                "emotion": "crisis",
                "confidence": 1.0,
                "valence": -1.0,
                "arousal": 1.0,
                "implicit_concern": True,
                "distress_heavy": True,
            },
            "model": "safety-filter",
        }

    def _record_turn(self, session_id: str, turn_num: int, user_text: str, va: dict, docs: list):
        try:
            self.episodic.add_turn(
                session_id=session_id,
                turn_num=turn_num,
                user_text=user_text,
                emotion=va.get("emotion", "neutral"),
                valence=float(va.get("valence", 0.0)),
                arousal=float(va.get("arousal", 0.0)),
            )
            retrieved_tags = list({tag for doc in docs for tag in doc.get("tags", [])})
            self.procedural.update(session_id, va.get("emotion", "neutral"), retrieved_tags)
        except Exception as e:
            print(f"[MindBridgePipeline] State update failed: {e}")

    def close(self):
        if self.episodic:
            self.episodic.close()
        if self.procedural:
            self.procedural.close()


# Backwards compatibility alias
MindBridgeEngine = MindBridgePipeline