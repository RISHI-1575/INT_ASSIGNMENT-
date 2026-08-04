"""
safe nodes — two terminal fallbacks:
  - safe_response: out-of-scope requests (polite refusal)
  - safe_failure:  verification failed even after a retry
"""

from ..schema import build_response
from ..state import add_trace


def safe_response_node(state):
    response = build_response(
        state,
        classification="out_of_scope",
        answer=("That request is outside the OrbitDesk support knowledge base, "
                "so I can't help with it here."),
        sources=[],
        requires_human=False,
    )
    return {"final_response": response, "trace": add_trace(state, "safe_response")}


def safe_failure_node(state):
    response = build_response(
        state,
        classification="safe_failure",
        answer=("I couldn't produce an answer I can verify against the documentation, "
                "so I'm not going to guess. Please escalate to a human support engineer."),
        requires_human=True,
        warnings=state.get("verify_notes", []),
    )
    return {"final_response": response, "trace": add_trace(state, "safe_failure")}
