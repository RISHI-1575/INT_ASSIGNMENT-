"""
models.py — load the local Hugging Face models ONCE and expose simple helpers.

Two model types:
  - embedder (MiniLM)  -> text into vectors, for retrieval
  - LLM (Qwen)         -> writes text, for triage / generation / grounding

The models are cached in module-level globals so they load a single time,
no matter how many graph nodes ask for them.
"""

import time
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

from . import config

# --- module-level caches (the "load once" mechanism) ----------------------
_EMBEDDER = None
_TOKENIZER = None
_LLM = None


# ==========================================================================
# Embedding model (retrieval)
# ==========================================================================
def get_embedder() -> SentenceTransformer:
    """Load the MiniLM embedder once and reuse it."""
    global _EMBEDDER
    if _EMBEDDER is None:
        t0 = time.perf_counter()
        _EMBEDDER = SentenceTransformer(
            config.EMBED_MODEL,
            device=config.DEVICE,
            revision=config.EMBED_REVISION,
        )
        dt = time.perf_counter() - t0
        print(f"[models] embedder loaded in {dt:.2f}s "
              f"({config.EMBED_MODEL} on {config.DEVICE})")
    return _EMBEDDER


# ==========================================================================
# Language model (triage / generation / grounding)
# ==========================================================================
def get_llm():
    """Load the Qwen tokenizer + model once and reuse them."""
    global _TOKENIZER, _LLM
    if _LLM is None:
        t0 = time.perf_counter()
        _TOKENIZER = AutoTokenizer.from_pretrained(
            config.LLM_MODEL, revision=config.LLM_REVISION
        )
        _LLM = AutoModelForCausalLM.from_pretrained(
            config.LLM_MODEL,
            revision=config.LLM_REVISION,
            dtype=config.DTYPE,
        ).to(config.DEVICE)
        _LLM.eval()  # inference mode (no training machinery)
        dt = time.perf_counter() - t0
        print(f"[models] LLM loaded in {dt:.2f}s "
              f"({config.LLM_MODEL} on {config.DEVICE}, {config.DTYPE})")
    return _TOKENIZER, _LLM


# ==========================================================================
# Reusable text generation — every LLM node calls this.
# ==========================================================================
@torch.no_grad()  # we are only doing inference, so skip gradient tracking
def generate(messages: list[dict], max_new_tokens: int | None = None) -> str:
    """
    messages: a chat list like [{"role": "system", "content": ...},
                                {"role": "user", "content": ...}]
    Returns only the newly generated text (prompt stripped off).
    """
    tokenizer, model = get_llm()

    # 1) format the chat into the model's expected prompt string
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    # 2) text -> token IDs, moved to the GPU
    inputs = tokenizer(prompt, return_tensors="pt").to(config.DEVICE)

    # 3) the model predicts new tokens
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens or config.MAX_NEW_TOKENS,
        do_sample=config.DO_SAMPLE,
        pad_token_id=tokenizer.eos_token_id,
    )
    # 4) keep only the tokens AFTER the prompt, then decode back to text
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ==========================================================================
# Tiny self-test:  python -m src.models
# ==========================================================================
if __name__ == "__main__":
    print(f"[models] device = {config.DEVICE}, dtype = {config.DTYPE}")

    embedder = get_embedder()
    vec = embedder.encode("Can a Viewer create an API credential?")
    print(f"[test] embedding vector length = {len(vec)}")

    reply = generate(
        [{"role": "user", "content": "Reply with exactly one word: ready"}],
        max_new_tokens=8,
    )
    print(f"[test] LLM reply = {reply!r}")
    print("[models] self-test complete ✓")
