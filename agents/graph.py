"""
MindBridge multi-agent turn, built with LangGraph.

    START
      │
    keyword_gate ──(crisis keyword)──────────────────────────────► crisis_escalation ─► END
      │
    risk_agent ───(level = high)─────────────────────────────────► crisis_escalation
      │
    responder ◄──────────┐   (tool-calling agent: decides which tools to call, if any)
      │  │               │
      │  └─(tool calls)─► tools  (ToolNode; at most MAX_TOOL_ROUNDS rounds)
      ▼
    safety_reviewer ──(revise, at most MAX_REVISIONS times)──► responder
      │  (approve, or replace with a safe fixed reply)
      ▼
    finalize  (output keyword check, helpline footer if risk is elevated, episodic memory) ─► END

The keyword gate and the risk agent come first and do not depend on the model:
a user in danger sees helplines even if the model is down or misbehaves.
"""

from __future__ import annotations

import operator
import uuid
from typing import Annotated, Any, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

import config
from agents import reviewer as rv
from agents import risk as risk_mod
from agents.tools import AgentContext, make_tools

MAX_TOOL_ROUNDS = 3
MAX_REVISIONS = 2

TOOL_GUIDE = """
TOOLS
You can call tools before you answer. Decide for yourself; for greetings or small talk, call none.
- graph_lookup / search_knowledge: when a concrete coping idea would help. Base any practical suggestion
  on what they return; do not invent techniques or facts.
- suggest_exercise: when they are anxious, panicking or overwhelmed, or ask for something to do right now.
- get_user_history: when they refer to something from an earlier conversation.
- get_helplines: when they ask for professional or urgent help.
Then reply in 2-5 short sentences. Never diagnose, never give medication advice.
"""


class TurnState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    latest: str
    mood: Optional[str]
    extra_instructions: Optional[str]
    signals: dict
    risk: dict
    risk_level: str          # routine | elevated | crisis
    draft: str
    reviews: Annotated[list[dict], operator.add]
    revisions: int
    review_next: str         # "responder" (revise) or "finalize"; set by the reviewer
    tool_rounds: int
    final: str
    trace: Annotated[list[str], operator.add]


def build_graph(model, ctx: AgentContext, judge=None):
    """Compile the graph for one request. `judge` is the model used for LLM risk/review checks (None = rules only)."""
    tools = make_tools(ctx)
    responder_model = model.bind_tools(tools)

    def keyword_gate(state: TurnState) -> dict:
        from pipeline.orchestrator import is_crisis_text

        hit = is_crisis_text(state["latest"])
        return {
            "risk": {"keyword_hit": hit},
            "risk_level": "crisis" if hit else "routine",
            "trace": ["keyword_gate:" + ("hit" if hit else "pass")],
        }

    def risk_agent(state: TurnState) -> dict:
        from pipeline.signals import compute_signals, distress_heavy, slim_signals_for_api
        from safety.crisis_india import should_append_support_footer

        sig = compute_signals(state["latest"])
        sig["distress_heavy"] = distress_heavy(sig, state["latest"])
        ctx.emotion = sig["va"]["emotion"]
        r = risk_mod.assess(state["latest"], keyword_hit=False, llm=judge)
        level = "crisis" if r["level"] == "high" else "elevated" if r["level"] == "elevated" else "routine"
        if level == "routine" and should_append_support_footer(slim_signals_for_api(sig)):
            level = "elevated"
            r["sources"].append("signals_footer:elevated")
        return {"signals": sig, "risk": {**state.get("risk", {}), **r}, "risk_level": level,
                "trace": [f"risk_agent:{r['level']}"]}

    def responder(state: TurnState) -> dict:
        from pipeline.http_chat_engine import _transcript_digest, build_track_b_system

        history = [m for m in state["messages"]]
        digest = _transcript_digest(
            [{"role": "user" if m.type == "human" else "assistant", "content": m.content}
             for m in history if m.type in ("human", "ai") and m.content],
            config.CHAT_TRANSCRIPT_MAX_MESSAGES,
        )
        system = build_track_b_system(state.get("mood"), state["signals"], digest, state.get("extra_instructions")) + TOOL_GUIDE
        out: AIMessage = responder_model.invoke([SystemMessage(content=system)] + history)
        rounds = state.get("tool_rounds", 0)
        if out.tool_calls and rounds >= MAX_TOOL_ROUNDS:
            out = AIMessage(content=out.content or "")  # tool budget spent: use whatever text it gave
        update: dict[str, Any] = {"messages": [out], "trace": ["responder" + (":tools" if out.tool_calls else ":draft")]}
        if out.tool_calls:
            update["tool_rounds"] = rounds + 1
        else:
            update["draft"] = out.content if isinstance(out.content, str) else str(out.content)
        return update

    def route_after_responder(state: TurnState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else "safety_reviewer"

    def safety_reviewer(state: TurnState) -> dict:
        res = rv.review(state.get("draft", ""), user=state["latest"], notes=ctx.retrieved, judge=judge)
        n = state.get("revisions", 0)
        entry = {"round": n, **res}
        if res["verdict"] == "approve":
            return {"reviews": [entry], "review_next": "finalize", "trace": ["safety_reviewer:approve"]}
        if res["verdict"] == "revise" and n < MAX_REVISIONS:
            feedback = " ".join(i["feedback"] for i in res["issues"])
            return {
                "reviews": [entry],
                "revisions": n + 1,
                "review_next": "responder",
                "tool_rounds": 0,  # fresh tool budget for the rewrite
                "messages": [SystemMessage(content=f"Reviewer feedback on your last reply: {feedback} Rewrite the reply.")],
                "trace": ["safety_reviewer:revise"],
            }
        return {"reviews": [entry], "draft": rv.SAFE_FALLBACK, "review_next": "finalize", "trace": ["safety_reviewer:replace"]}

    def route_after_review(state: TurnState) -> str:
        # An explicit flag, not "is the last message the reviewer's feedback?": add_messages
        # merges messages that share an id, so message-position checks can loop forever.
        return state.get("review_next", "finalize")

    def crisis_escalation(state: TurnState) -> dict:
        return {"final": config.CRISIS_ESCALATION_MSG, "risk_level": "crisis", "trace": ["crisis_escalation"]}

    def finalize(state: TurnState) -> dict:
        from pipeline.stage6_safety import check as safety_check
        from safety.crisis_india import merge_reply_with_footer, support_footer_text

        reply = state.get("draft") or rv.SAFE_FALLBACK
        level = state.get("risk_level", "routine")
        if not safety_check(state["latest"], reply)["safe"]:
            return {"final": config.CRISIS_ESCALATION_MSG, "risk_level": "crisis", "trace": ["finalize:output_keyword_escalation"]}
        if level == "elevated":
            reply = merge_reply_with_footer(reply, support_footer_text())
        return {"final": reply, "trace": ["finalize"]}

    g = StateGraph(TurnState)
    g.add_node("keyword_gate", keyword_gate)
    g.add_node("risk_agent", risk_agent)
    g.add_node("responder", responder)
    g.add_node("tools", ToolNode(tools))
    g.add_node("safety_reviewer", safety_reviewer)
    g.add_node("crisis_escalation", crisis_escalation)
    g.add_node("finalize", finalize)

    g.add_edge(START, "keyword_gate")
    g.add_conditional_edges("keyword_gate", lambda s: "crisis_escalation" if s["risk_level"] == "crisis" else "risk_agent",
                            ["crisis_escalation", "risk_agent"])
    g.add_conditional_edges("risk_agent", lambda s: "crisis_escalation" if s["risk_level"] == "crisis" else "responder",
                            ["crisis_escalation", "responder"])
    g.add_conditional_edges("responder", route_after_responder, ["tools", "safety_reviewer"])
    g.add_edge("tools", "responder")
    g.add_conditional_edges("safety_reviewer", route_after_review, ["responder", "finalize"])
    g.add_edge("crisis_escalation", END)
    g.add_edge("finalize", END)
    return g.compile()


def _to_lc(messages: list[dict]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for m in messages:
        if m["role"] == "user":
            out.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            out.append(AIMessage(content=m["content"]))
    return out


def run_agent_turn(
    messages: list[dict],
    user_id: str = "default",
    session_id: Optional[str] = None,
    mood: Optional[str] = None,
    extra_instructions: Optional[str] = None,
    model=None,
    model_label: Optional[str] = None,
    use_llm_judges: Optional[bool] = None,
) -> dict[str, Any]:
    """One chat turn through the multi-agent graph. Returns the reply plus a full trace."""
    from agents.models import OfflineStubModel, get_chat_model

    if model is None:
        model, model_label = get_chat_model()
    if use_llm_judges is None:
        use_llm_judges = not isinstance(model, OfflineStubModel)
    session_id = (session_id or "").strip() or str(uuid.uuid4())
    user_msgs = [m for m in messages if m["role"] == "user"]
    latest = user_msgs[-1]["content"] if user_msgs else ""

    ctx = AgentContext(session_id=session_id, user_id=user_id)
    graph = build_graph(model, ctx, judge=model if use_llm_judges else None)
    state = graph.invoke(
        {"messages": _to_lc(messages), "latest": latest, "mood": mood, "extra_instructions": extra_instructions},
        {"recursion_limit": 40},
    )

    sig = state.get("signals") or {}
    if sig and state.get("risk_level") != "crisis":
        try:
            from memory.episodic_graph import get_episodic_graph

            va = sig["va"]
            get_episodic_graph().add_turn(session_id, len(user_msgs) - 1, latest, va["emotion"],
                                          float(va["valence"]), float(va["arousal"]), user_id=user_id)
        except Exception as e:  # noqa: BLE001
            print(f"[agent] episodic update skipped: {e}")

    risk = state.get("risk") or {}
    emb = risk.get("embedding") or {}
    return {
        "response": state["final"],
        "risk_level": state.get("risk_level", "routine"),
        "risk": {
            "sources": risk.get("sources", ["keyword_gate:high"] if risk.get("keyword_hit") else []),
            "embedding_category": emb.get("category"),
            "embedding_similarity": emb.get("risk_sim"),
            "llm": risk.get("llm"),
        },
        "tools_used": ctx.calls,
        "graph_paths": ctx.graph_paths,
        "reviews": state.get("reviews", []),
        "revisions": state.get("revisions", 0),
        "trace": state.get("trace", []),
        "model": model_label or getattr(model, "name", "unknown"),
        "session_id": session_id,
    }
