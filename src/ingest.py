"""
ingest.py — read the knowledge-base docs and resolved cases,
and turn them into small tagged passages we can search.

Each passage is a plain dict:
    {"source_id": "KB-004", "kind": "kb", "title": ..., "text": ..., "superseded": False}
"""

import os
import re
import json

# paths (data/ lives next to src/)
ROOT = os.path.dirname(os.path.dirname(__file__))
KB_DIR = os.path.join(ROOT, "data", "knowledge_base")
CASES_PATH = os.path.join(ROOT, "data", "resolved_cases.json")


def _frontmatter(md_text):
    """Pull document_id and title out of the --- ... --- header."""
    doc_id, title = None, None
    m = re.search(r"^---\n(.*?)\n---", md_text, re.S)
    if m:
        header = m.group(1)
        id_match = re.search(r"document_id:\s*(\S+)", header)
        title_match = re.search(r"title:\s*(.+)", header)
        doc_id = id_match.group(1) if id_match else None
        title = title_match.group(1).strip() if title_match else None
    return doc_id, title


def load_kb_passages():
    """One passage per '##' section in each KB doc."""
    passages = []
    for name in sorted(os.listdir(KB_DIR)):
        if not name.endswith(".md"):
            continue
        text = open(os.path.join(KB_DIR, name)).read()
        doc_id, title = _frontmatter(text)

        body = re.sub(r"^---\n.*?\n---\n", "", text, flags=re.S)   # drop header
        sections = re.split(r"\n(?=## )", body)                    # split on headings

        for section in sections:
            section = section.strip()
            if len(section) < 30:        # skip tiny leftovers
                continue
            passages.append({
                "source_id": doc_id,
                "kind": "kb",
                "title": title,
                "text": section,
                "superseded": False,
            })
    return passages


def load_case_passages():
    """One passage per resolved case."""
    passages = []
    cases = json.load(open(CASES_PATH))["cases"]
    for case in cases:
        parts = [case["title"]] + case.get("symptoms", []) + case.get("resolution", [])
        if case.get("important_limit"):
            parts.append(case["important_limit"])
        passages.append({
            "source_id": case["case_id"],
            "kind": "case",
            "title": case["title"],
            "text": ". ".join(parts),
            "superseded": case.get("status") == "superseded",
        })
    return passages


def load_all_passages():
    """KB passages + case passages, combined."""
    return load_kb_passages() + load_case_passages()


if __name__ == "__main__":
    passages = load_all_passages()
    print(f"[ingest] {len(passages)} passages "
          f"({len(load_kb_passages())} KB + {len(load_case_passages())} cases)")
    for p in passages[:3]:
        print(f"  {p['source_id']:9} | {p['title'][:40]}")
