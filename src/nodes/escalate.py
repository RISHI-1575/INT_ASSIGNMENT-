"""escalate node — summarise evidence and hand off to a human (terminal)."""

from ..models import generate
from ..utils import extract_json, format_evidence
from ..schema import build_response
from ..state import add_trace

SYSTEM = (
    "You are an OrbitDesk support assistant preparing an escalation.\n"
    "Using ONLY the evidence, write a short note that: states the issue, names the "
    "human team to handle it, and lists the safe diagnostic info to collect "
    "(never passwords, secrets, tokens or full datasets).\n"
    'Return JSON only: {"answer": "...", "sources": [{"source_id": "KB-00X", "passage": "short excerpt"}]}'
)


def escalate_node(state):
    evidence = format_evidence(state["retrieved"])
    user = f"QUESTION:\n{state['question']}\n\nEVIDENCE:\n{evidence}"

    raw = generate([{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user}], max_new_tokens=300)
    data = extract_json(raw)

    response = build_response(
        state,
        classification="requires_escalation",
        answer=data.get("answer", "This needs a human support engineer."),
        sources=data.get("sources", []),
        requires_human=True,
    )
    return {"final_response": response, "trace": add_trace(state, "escalate")}
