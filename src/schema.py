"""
schema.py — assemble the output JSON and validate it against output_schema.json.

Both are deterministic (plain code) — no model involved.
"""

import os
import json
import jsonschema

_SCHEMA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "data", "output_schema.json")
_SCHEMA = json.load(open(_SCHEMA_PATH))


def _confidence(state, classification):
    """A simple, honest confidence heuristic (documented as such)."""
    hits = state.get("retrieved", [])
    top = hits[0]["score"] if hits else 0.0
    if classification == "answerable":
        return round(min(0.95, 0.4 + top), 2)
    if classification in ("requires_clarification", "requires_escalation"):
        return 0.6
    return 0.3  # out_of_scope / safe_failure


def build_response(state, **overrides) -> dict:
    """Assemble a schema-shaped response dict from the state (+ overrides)."""
    classification = overrides.get("classification",
                                   state.get("classification", "safe_failure"))

    # keep only the two fields the schema allows for each source, non-empty
    sources = []
    for s in overrides.get("sources", state.get("sources", [])):
        if s.get("source_id") and s.get("passage"):
            sources.append({"source_id": s["source_id"], "passage": s["passage"]})

    response = {
        "classification": classification,
        "answer": overrides.get("answer", state.get("answer", "")) or "(no answer)",
        "sources": sources,
        "confidence": overrides.get("confidence", _confidence(state, classification)),
        "requires_human": overrides.get(
            "requires_human",
            classification in ("requires_escalation", "safe_failure"),
        ),
        "reason": overrides.get("reason", state.get("triage_reason", "")) or "n/a",
        "clarification_question": overrides.get(
            "clarification_question", state.get("clarification_question")),
        "warnings": overrides.get("warnings", []),
    }
    return response


def validate(response: dict):
    """Return (ok, error_message)."""
    try:
        jsonschema.validate(response, _SCHEMA)
        return True, ""
    except jsonschema.ValidationError as e:
        return False, e.message
