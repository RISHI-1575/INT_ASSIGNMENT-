"""
run.py — command-line entry point.

Usage:
    python -m src.run "Can a Viewer create an API credential?"
"""

import sys
import json
import time

from .graph import build_graph


def answer_question(app, question):
    """Run the graph, printing each node as it executes. Returns final state."""
    initial = {"question": question, "retry_count": 0, "trace": []}
    state = dict(initial)

    print("=== EXECUTION LOG ===")
    for update in app.stream(initial, stream_mode="updates",
                             config={"recursion_limit": 25}):
        for node_name, delta in update.items():
            print(f"  [node] {node_name}")
            state.update(delta)
    return state


def main():
    question = " ".join(sys.argv[1:]).strip() or input("Question: ").strip()

    app = build_graph()
    t0 = time.perf_counter()
    state = answer_question(app, question)
    latency = time.perf_counter() - t0

    resp = state["final_response"]

    print("\n=== ANSWER ===")
    print(f"Classification : {resp['classification']}")
    print(f"Answer         : {resp['answer']}")
    if resp.get("clarification_question"):
        print(f"Clarify        : {resp['clarification_question']}")
    src = ", ".join(s["source_id"] for s in resp["sources"]) or "none"
    print(f"Sources        : {src}")
    print(f"Confidence     : {resp['confidence']} | requires_human: {resp['requires_human']}")
    print(f"Latency        : {latency:.2f}s | path: {' -> '.join(state['trace'])}")

    print("\n=== JSON ===")
    print(json.dumps(resp, indent=2))


if __name__ == "__main__":
    main()
