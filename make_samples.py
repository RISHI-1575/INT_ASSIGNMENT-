"""
make_samples.py — run the five required cases through the graph and save the
outputs to outputs/sample_outputs.json (reproducible evidence for submission).

Run:  python make_samples.py
"""

import os
import json

from src.graph import build_graph

ROOT = os.path.dirname(__file__)
QUESTIONS = {q["question_id"]: q["question"]
             for q in json.load(open(f"{ROOT}/data/sample_questions.json"))["questions"]}

app = build_graph()


def run(question):
    state = {"question": question, "retry_count": 0, "trace": []}
    for update in app.stream(state, stream_mode="updates",
                             config={"recursion_limit": 25}):
        for _, delta in update.items():
            state.update(delta)
    return state


# (label, question, inject_fault)
CASES = [
    ("case1_directly_answerable",      QUESTIONS["Q-002"], False),
    ("case2_two_documents",            QUESTIONS["Q-001"], False),
    ("case3_requires_clarification",   QUESTIONS["Q-003"], False),
    ("case4_out_of_scope",             QUESTIONS["Q-005"], False),
    ("case5_verify_fail_then_retry",   QUESTIONS["Q-002"], True),
]

results = []
for label, question, fault in CASES:
    if fault:
        os.environ["ORBIT_FAULT"] = "1"
    else:
        os.environ.pop("ORBIT_FAULT", None)

    state = run(question)
    results.append({
        "case": label,
        "question": question,
        "trace": state["trace"],
        "response": state["final_response"],
    })
os.environ.pop("ORBIT_FAULT", None)

os.makedirs(f"{ROOT}/outputs", exist_ok=True)
out_path = f"{ROOT}/outputs/sample_outputs.json"
json.dump(results, open(out_path, "w"), indent=2)

print(f"\nwrote {out_path}\n")
for r in results:
    print(f"{r['case']:32} -> {r['response']['classification']:24} "
          f"path: {' -> '.join(r['trace'])}")
