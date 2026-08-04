"""
app.py — optional Streamlit demo UI.

Left  = chat (ask questions, see answers).
Right = "under the hood" (what the graph actually did for the last question).

Run:  streamlit run app.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))  # so `import src` works

import streamlit as st
from src.graph import build_graph

st.set_page_config(page_title="OrbitDesk Support Agent", layout="wide")


@st.cache_resource
def get_app():
    return build_graph()


app = get_app()

if "history" not in st.session_state:
    st.session_state.history = []   # each item: {question, state, latency}

# colour per classification (for the badge on the right)
BADGE = {
    "answerable": "success",
    "requires_clarification": "warning",
    "requires_escalation": "warning",
    "out_of_scope": "error",
    "safe_failure": "error",
}

left, right = st.columns([0.55, 0.45])

# ---------------------------------------------------------------- left: chat
with left:
    st.header("💬 OrbitDesk Support")

    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            resp = turn["state"]["final_response"]
            st.write(resp["answer"])
            if resp.get("clarification_question"):
                st.info("❓ " + resp["clarification_question"])

    question = st.chat_input("Ask about OrbitDesk…")
    if question:
        state = {"question": question, "retry_count": 0, "trace": []}
        with st.spinner("Thinking…"):
            t0 = time.perf_counter()
            final = app.invoke(state, config={"recursion_limit": 25})
            latency = time.perf_counter() - t0
        st.session_state.history.append(
            {"question": question, "state": final, "latency": latency})
        st.rerun()

# ------------------------------------------------------- right: under the hood
with right:
    st.header("🔧 Under the hood")

    if not st.session_state.history:
        st.caption("Ask a question on the left to see the graph work.")
    else:
        state = st.session_state.history[-1]["state"]
        latency = st.session_state.history[-1]["latency"]
        resp = state["final_response"]

        # classification badge
        getattr(st, BADGE.get(resp["classification"], "info"))(
            f"classification: **{resp['classification']}**")

        c1, c2 = st.columns(2)
        c1.metric("Confidence", resp["confidence"])
        c2.metric("Latency", f"{latency:.1f}s")

        st.subheader("Execution path")
        st.code(" → ".join(state.get("trace", [])))

        if state.get("verify_notes"):
            st.subheader("Verification")
            for note in state["verify_notes"]:
                st.write("•", note)

        st.subheader("Retrieved evidence")
        for hit in state.get("retrieved", []):
            with st.expander(f"{hit['source_id']}  ·  score {hit['score']}"):
                st.write(hit["text"])

        with st.expander("Raw JSON"):
            st.json(resp)
