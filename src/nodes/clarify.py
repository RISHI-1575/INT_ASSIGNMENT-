"""clarify node — ask one focused follow-up question (terminal)."""

from ..schema import build_response
from ..state import add_trace


def clarify_node(state):
    question = state.get("clarification_question") \
        or "Could you share more detail (e.g. the exact feature, IDs, and any error code)?"
    response = build_response(
        state,
        classification="requires_clarification",
        answer="I need a bit more detail before I can answer accurately.",
        clarification_question=question,
        requires_human=False,
    )
    return {"final_response": response, "trace": add_trace(state, "clarify")}
