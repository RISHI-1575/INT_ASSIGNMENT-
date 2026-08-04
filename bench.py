"""
bench.py — measure model load time and per-question latency, and save a report.

Run OFFLINE to also prove no network is needed:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python bench.py
"""

import os
import json
import time
import statistics

from src import config
from src.models import get_embedder, get_llm
from src.graph import build_graph

ROOT = os.path.dirname(__file__)
QUESTIONS = json.load(open(f"{ROOT}/data/sample_questions.json"))["questions"]


def now():
    return time.perf_counter()


# 1) model load times (into memory)
t = now(); get_embedder(); embed_load = now() - t
t = now(); get_llm();      llm_load = now() - t

# 2) per-question latency
app = build_graph()
rows = []
for q in QUESTIONS:
    state = {"question": q["question"], "retry_count": 0, "trace": []}
    t = now()
    final = app.invoke(state, config={"recursion_limit": 25})
    rows.append({
        "id": q["question_id"],
        "classification": final["final_response"]["classification"],
        "latency_s": round(now() - t, 2),
        "path": " -> ".join(final["trace"]),
    })

# 3) report
report = {
    "device": config.DEVICE,
    "dtype": str(config.DTYPE),
    "embed_model": f"{config.EMBED_MODEL}@{config.EMBED_REVISION[:12]}",
    "llm_model": f"{config.LLM_MODEL}@{config.LLM_REVISION[:12]}",
    "load_time_s": {"embedder": round(embed_load, 2), "llm": round(llm_load, 2)},
    "avg_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 2),
    "per_question": rows,
}

os.makedirs(f"{ROOT}/outputs", exist_ok=True)
json.dump(report, open(f"{ROOT}/outputs/benchmarks.json", "w"), indent=2)
print(json.dumps(report, indent=2))
