"""
utils.py — tiny shared helpers used by the LLM nodes.
"""

import json


def extract_json(text: str) -> dict:
    """Grab the first {...} block from the model's reply and parse it."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return {}
    try:
        return json.loads(text[start:end + 1])
    except Exception:
        return {}


def format_evidence(passages: list[dict]) -> str:
    """Turn retrieved passages into a labelled block for the prompt."""
    blocks = []
    for p in passages:
        tag = f"[{p['source_id']}]"
        if p.get("superseded"):
            tag += " (SUPERSEDED — historical, NOT current guidance)"
        blocks.append(f"{tag} {p['text']}")
    return "\n\n".join(blocks)
