"""
verify node — three checks:
  1. schema valid      (code)
  2. sources valid     (code)
  3. grounding PASS/FAIL (LLM)
"""

from ..models import generate
from ..utils import format_evidence
from ..schema import build_response, validate
from ..state import add_trace


def _grounded(answer, retrieved):
    evidence = format_evidence(retrieved)
    prompt = (f"Evidence:\n{evidence}\n\nAnswer:\n{answer}\n\n"
              "Is every factual claim in the Answer supported by the Evidence? "
              "Reply with one word: PASS or FAIL.")
    reply = generate([{"role": "user", "content": prompt}], max_new_tokens=5)
    return "PASS" in reply.upper()


def verify_node(state):
    notes = []
    response = build_response(state)

    ok_schema, err = validate(response)
    notes.append("schema:PASS" if ok_schema else f"schema:FAIL ({err})")

    retrieved_ids = {h["source_id"] for h in state.get("retrieved", [])}
    src_ids = [s.get("source_id") for s in state.get("sources", [])]
    ok_sources = bool(src_ids) and all(sid in retrieved_ids for sid in src_ids)
    notes.append("sources:PASS" if ok_sources else "sources:FAIL")

    ok_ground = _grounded(state.get("answer", ""), state.get("retrieved", []))
    notes.append("grounding:PASS" if ok_ground else "grounding:FAIL")

    return {
        "verified": ok_schema and ok_sources and ok_ground,
        "verify_notes": notes,
        "final_response": response,
        "trace": add_trace(state, "verify"),
    }
