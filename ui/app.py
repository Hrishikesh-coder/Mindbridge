# ui/app.py
"""
Streamlit front end — chat interface + live memory state panel.
Run with:  streamlit run ui/app.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import uuid
import streamlit as st
from pipeline.orchestrator import MindBridgePipeline

# ── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title="MindBridge",
    page_icon="🧠",
    layout="wide",
)

# ── UI Enhancements (Custom CSS) ────────────────────────
hide_streamlit_style = """
<style>
    /* Hide the top right menu, header, and footer */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Add a subtle shadow to the chat input for depth */
    .stChatInputContainer {
        box-shadow: 0px 4px 15px rgba(0, 0, 0, 0.05);
        border-radius: 15px;
    }
</style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────
if "pipeline" not in st.session_state:
    try:
        st.session_state.pipeline   = MindBridgePipeline()
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.turn_num   = 0
        st.session_state.messages   = []
    except Exception as e:
        st.error(f"Pipeline failed to load: {e}")
        st.stop()


pipeline   = st.session_state.pipeline
session_id = st.session_state.session_id

# ── Sidebar: memory state panel ──────────────────────────
with st.sidebar:
    st.header("🧠 Memory state")

    if not st.session_state.messages:
        st.info("Send a message to see pipeline state.")
    else:
        # find last assistant message with debug data
        last_debug = next(
            (m["debug"] for m in reversed(st.session_state.messages)
             if m["role"] == "assistant" and m.get("debug")),
            None,
        )

        if last_debug:
            va = last_debug.get("stage_va", {})
            st.markdown("**Emotion detected**")
            st.json({
                "emotion":    va.get("emotion"),
                "valence":    va.get("valence"),
                "arousal":    va.get("arousal"),
                "confidence": va.get("confidence"),
            })

            idp = last_debug.get("stage_idp", {})
            st.markdown("**IDP divergence**")
            divergence = idp.get("divergence_score", 0)
            st.progress(min(divergence, 1.0))
            flag_color = "🔴" if idp.get("implicit_flag") else "🟢"
            st.caption(f"{flag_color} Score: {divergence}  |  Flag: {idp.get('implicit_flag')}")

            mem = last_debug.get("stage_memory", {})
            st.markdown("**Retrieved docs**")
            for doc in mem.get("docs", []):
                with st.expander(f"{doc['score']} — {', '.join(doc['tags'])}"):
                    st.write(doc["text"])

            st.markdown("**Grounding**")
            grounding = last_debug.get("stage_ground", {})
            if grounding.get("passed"):
                st.success("All spans anchored")
            else:
                st.warning(f"Unanchored: {grounding.get('unanchored_spans')}")

            safety = last_debug.get("stage_safety", {})
            if not safety.get("safe"):
                st.error(f"Crisis triggered: {safety.get('triggers')}")

    st.divider()
    st.caption(f"Session: `{session_id[:8]}...`  |  Turns: {st.session_state.turn_num}")


# ── Main Area: chat ──────────────────────────────────────
st.title("MindBridge")
st.caption("Privacy-preserving emotional support · all processing is local")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("How are you feeling today?")

if user_input:
    # show user message immediately
    st.session_state.messages.append({"role": "user", "content": user_input, "debug": {}})
    with st.chat_message("user"):
        st.markdown(user_input)

    # run pipeline
    with st.spinner("Thinking..."):
        result = pipeline.run(
            user_text  = user_input,
            session_id = session_id,
            turn_num   = st.session_state.turn_num,
        )
        st.session_state.turn_num += 1

    # show assistant response
    st.session_state.messages.append({
        "role":    "assistant",
        "content": result["response"],
        "debug":   result,
    })
    with st.chat_message("assistant"):
        st.markdown(result["response"])

    st.rerun()