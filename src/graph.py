"""
graph.py — wire the nodes into a LangGraph decision graph.

Flow:  retrieve -> triage -> (branch) -> ... -> END
The two branch points are the conditional routing; the verify->generate
cycle is the retry loop (capped by MAX_RETRIES).
"""

from langgraph.graph import StateGraph, START, END

from .state import SupportState, add_trace
from .config import MAX_RETRIES
from .nodes.retrieve import retrieve_node
from .nodes.triage import triage_node
from .nodes.generate import generate_node
from .nodes.verify import verify_node
from .nodes.clarify import clarify_node
from .nodes.escalate import escalate_node
from .nodes.safe import safe_response_node, safe_failure_node


# a tiny node whose only job is to bump the retry counter (loop protection,
# made explicit so it shows up in the graph)
def bump_retry_node(state):
    return {"retry_count": state.get("retry_count", 0) + 1,
            "trace": add_trace(state, "bump_retry")}


# --- conditional routing functions (plain code, no model) ------------------
def route_after_triage(state):
    return state["classification"]          # one of the 4 buckets


def route_after_verify(state):
    if state.get("verified"):
        return "done"
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "retry"
    return "fail"


# --- build + compile -------------------------------------------------------
def build_graph():
    g = StateGraph(SupportState)

    g.add_node("retrieve", retrieve_node)
    g.add_node("triage", triage_node)
    g.add_node("generate", generate_node)
    g.add_node("verify", verify_node)
    g.add_node("bump_retry", bump_retry_node)
    g.add_node("clarify", clarify_node)
    g.add_node("escalate", escalate_node)
    g.add_node("safe_response", safe_response_node)
    g.add_node("safe_failure", safe_failure_node)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "triage")

    # branch 1: after triage, route by classification
    g.add_conditional_edges("triage", route_after_triage, {
        "answerable": "generate",
        "requires_clarification": "clarify",
        "requires_escalation": "escalate",
        "out_of_scope": "safe_response",
    })

    g.add_edge("generate", "verify")

    # branch 2: after verify, pass / retry / give up
    g.add_conditional_edges("verify", route_after_verify, {
        "done": END,
        "retry": "bump_retry",
        "fail": "safe_failure",
    })
    g.add_edge("bump_retry", "generate")     # the retry loop

    g.add_edge("clarify", END)
    g.add_edge("escalate", END)
    g.add_edge("safe_response", END)
    g.add_edge("safe_failure", END)

    return g.compile()
