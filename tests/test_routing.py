"""
test_routing.py — verify the graph's ROUTING logic without running the model.

These tests only exercise the deterministic routing functions and the retry
cap, so they are fast and never depend on the model's wording.
"""

from src.graph import (
    route_after_triage,
    route_after_verify,
    bump_retry_node,
    build_graph,
)
from src.schema import build_response, validate
from src.config import MAX_RETRIES


def test_triage_routes_to_each_bucket():
    for label in ["answerable", "requires_clarification",
                  "requires_escalation", "out_of_scope"]:
        assert route_after_triage({"classification": label}) == label


def test_verify_passes_when_verified():
    assert route_after_verify({"verified": True, "retry_count": 0}) == "done"


def test_verify_retries_then_gives_up():
    assert route_after_verify({"verified": False, "retry_count": 0}) == "retry"
    assert route_after_verify({"verified": False, "retry_count": MAX_RETRIES}) == "fail"


def test_retry_loop_terminates():
    """Simulate verify<->generate looping; it must stop after MAX_RETRIES."""
    state = {"verified": False, "retry_count": 0}
    hops = 0
    while route_after_verify(state) == "retry":
        state.update(bump_retry_node(state))
        hops += 1
        assert hops <= MAX_RETRIES + 1          # guard against a runaway loop
    assert route_after_verify(state) == "fail"
    assert hops == MAX_RETRIES


def test_bump_retry_increments():
    assert bump_retry_node({"retry_count": 0})["retry_count"] == 1


def test_graph_has_all_nodes():
    names = set(build_graph().get_graph().nodes)
    for node in ["retrieve", "triage", "generate", "verify", "bump_retry",
                 "clarify", "escalate", "safe_response", "safe_failure"]:
        assert node in names


def test_build_response_is_schema_valid():
    state = {
        "classification": "answerable",
        "answer": "A Viewer cannot create API credentials.",
        "sources": [{"source_id": "KB-002",
                     "passage": "A Viewer cannot create API credentials."}],
        "triage_reason": "covered by evidence",
        "retrieved": [{"source_id": "KB-002", "score": 0.6}],
    }
    ok, err = validate(build_response(state))
    assert ok, err
