"""generate node — the LLM writes an answer using ONLY the retrieved evidence."""

import os

from ..models import generate
from ..utils import extract_json, format_evidence
from ..state import add_trace

SYSTEM = (
    "You are an OrbitDesk support assistant.\n"
    "Answer using ONLY the evidence provided. Do not invent steps or facts.\n"
    "If the evidence does not fully cover the question, say so plainly.\n"
    "Cite the source_id(s) you used.\n"
    'Return JSON only: {"answer": "...", "sources": [{"source_id": "KB-00X", "passage": "short excerpt"}]}'
)


def generate_node(state):
    # --- demo hook (off by default): force a bad first answer so we can show
    #     the verify -> retry path. Set ORBIT_FAULT=1 to enable. ---
    if os.getenv("ORBIT_FAULT") and state.get("retry_count", 0) == 0:
        return {"answer": "Restart the OrbitDesk server and clear all caches to fix this.",
                "sources": [],  # no sources + invented step -> verify will FAIL
                "trace": add_trace(state, "generate")}

    evidence = format_evidence(state["retrieved"])
    user = f"QUESTION:\n{state['question']}\n\nEVIDENCE:\n{evidence}"

    # on a retry, tell the model what the verifier complained about
    if state.get("verify_notes"):
        user += "\n\nThe previous answer failed these checks: " + \
                "; ".join(state["verify_notes"]) + "\nFix them."

    raw = generate([{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user}])
    data = extract_json(raw)

    return {
        "answer": data.get("answer", ""),
        "sources": data.get("sources", []),
        "trace": add_trace(state, "generate"),
    }
