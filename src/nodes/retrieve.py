"""retrieve node — find candidate passages (deterministic, no model reasoning)."""

from ..retrieval import search
from ..config import TOP_K
from ..state import add_trace


def retrieve_node(state):
    hits = search(state["question"], k=TOP_K)
    return {"retrieved": hits, "trace": add_trace(state, "retrieve")}
