"""
config.py — the single source of truth for models and constants.

Every other module imports its settings from here, so there is exactly one
place to change a model name, a device, or a graph knob.
"""

import torch

# ---------------------------------------------------------------------------
# Model identifiers (Hugging Face Hub) + pinned revisions (commit SHAs).
# Pinning the SHA makes the run reproducible and satisfies the assignment's
# "exact model names and revisions" requirement.
# ---------------------------------------------------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"
LLM_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"

# ---------------------------------------------------------------------------
# Device + precision (hardware-aware choice).
#   - MPS = Apple GPU (fast); CPU is the fallback.
#   - float16 = half precision -> ~2x less memory, fine for inference.
# ---------------------------------------------------------------------------
def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

DEVICE = get_device()
DTYPE = torch.float16

# ---------------------------------------------------------------------------
# Retrieval + graph constants.
# ---------------------------------------------------------------------------
TOP_K = 6           # candidate passages retrieval returns (favor recall)
MAX_RETRIES = 1     # verify -> generate retry cap (infinite-loop protection)

# ---------------------------------------------------------------------------
# Generation settings.
#   temperature 0 / greedy -> faithful and repeatable, not "creative".
# ---------------------------------------------------------------------------
MAX_NEW_TOKENS = 512
DO_SAMPLE = False
