"""
state.py — the shared, typed state that flows through every graph node.

Each node reads what it needs and returns only the keys it changed.
"""

from typing import TypedDict, List


class SupportState(TypedDict, total=False):
    question: str                 # the user's question (input)
    retrieved: List[dict]         # set by retrieve  (source_id, passage, score)
    classification: str           # set by triage
    triage_reason: str            # set by triage
    clarification_question: str   # set by triage/clarify
    answer: str                   # set by generate
    sources: List[dict]           # set by generate  (source_id, passage)
    verified: bool                # set by verify
    verify_notes: List[str]       # set by verify    (what passed/failed)
    retry_count: int              # loop protection
    final_response: dict          # the schema-valid JSON output
    trace: List[str]              # which nodes ran (execution log)


def add_trace(state: SupportState, name: str) -> List[str]:
    """Return the trace list with this node's name appended."""
    return state.get("trace", []) + [name]
