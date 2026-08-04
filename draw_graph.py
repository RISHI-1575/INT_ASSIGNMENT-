"""
draw_graph.py — export the LangGraph diagram.

Saves:
  outputs/graph.png  (upload this; needs internet to render via mermaid.ink)
  outputs/graph.mmd  (Mermaid text; generated offline, always works)

Run:  python draw_graph.py
"""

import os
from src.graph import build_graph

ROOT = os.path.dirname(__file__)
os.makedirs(f"{ROOT}/outputs", exist_ok=True)

graph = build_graph().get_graph()

# Mermaid text (offline, human-readable)
mmd_path = f"{ROOT}/outputs/graph.mmd"
open(mmd_path, "w").write(graph.draw_mermaid())
print("wrote", mmd_path)

# PNG image (rendered online)
png_path = f"{ROOT}/outputs/graph.png"
open(png_path, "wb").write(graph.draw_mermaid_png())
print("wrote", png_path)
