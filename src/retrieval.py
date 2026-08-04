"""
retrieval.py — embed all passages once, then find the top matches for a question.

Search = cosine similarity.  Because we normalise every vector to length 1,
cosine similarity is just a dot product (one NumPy line).
"""

import numpy as np

from . import config, ingest
from .models import get_embedder

# in-memory "index": the passages and their vectors (built once)
_PASSAGES = None
_EMBEDDINGS = None


def build_index():
    """Embed every passage a single time and keep it in memory."""
    global _PASSAGES, _EMBEDDINGS
    if _PASSAGES is None:
        _PASSAGES = ingest.load_all_passages()
        texts = [p["text"] for p in _PASSAGES]
        _EMBEDDINGS = get_embedder().encode(texts, normalize_embeddings=True)
        print(f"[retrieval] indexed {len(_PASSAGES)} passages")
    return _PASSAGES, _EMBEDDINGS


def search(question, k=None):
    """Return the top-k passages (each with a similarity score)."""
    passages, embeddings = build_index()
    k = k or config.TOP_K

    q = get_embedder().encode(question, normalize_embeddings=True)
    scores = embeddings @ q                 # cosine, since vectors are unit length
    top = np.argsort(scores)[::-1][:k]      # indices of the k highest scores

    results = []
    for i in top:
        hit = dict(passages[i])
        hit["score"] = round(float(scores[i]), 3)
        results.append(hit)
    return results


if __name__ == "__main__":
    for question in [
        "Can a read-only Viewer create an API credential?",
        "My exports stopped after I changed the workspace timezone.",
        "How do I get a refund for my subscription?",
    ]:
        print(f"\nQ: {question}")
        for hit in search(question, k=3):
            print(f"   {hit['score']:.3f}  {hit['source_id']:9} {hit['title'][:40]}")
