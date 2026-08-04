# OrbitDesk Support Agent

A small, local-first support agent that answers questions about a fictional product
("OrbitDesk") using only the supplied knowledge base. It runs entirely on my laptop
after a one-time model download — no OpenAI / Anthropic / Gemini APIs are called at
runtime.

Under the hood it's a **retrieval-augmented, self-checking pipeline** built as a
**LangGraph** decision graph: it retrieves evidence, lets a local LLM decide how to
handle the question, generates a grounded answer, and then verifies that answer before
returning it (retrying once if the check fails).

---

## What it does

Given a question, it does one of four things:

- **answers it** from the docs (with source references),
- **asks for clarification** if the question is too vague,
- **escalates** if the docs say a human has to take over,
- or marks it **out of scope** (e.g. a refund request) and refuses safely.

Every response is returned both as readable text and as structured JSON that validates
against `data/output_schema.json`.

---

## How it works (the graph)

![Graph](outputs/graph.png)

The order matters. I retrieve **first**, then let the model triage — I call this the
"retrieve-then-judge" approach. The reason: a similarity score only tells you text is
*related*, not that it actually *answers* the question. So retrieval just gathers
candidate passages (recall), and the LLM reads them and decides the category
(precision). Each node has one job:

| Node | Job | Deterministic or model? |
|------|-----|-------------------------|
| `retrieve` | find the top passages by meaning | code (embeddings) |
| `triage` | classify the request using the evidence | LLM |
| `generate` | write an answer from the evidence only | LLM |
| `verify` | schema valid? sources valid? grounded? | code + LLM |
| `clarify` / `escalate` / `safe_response` / `safe_failure` | terminal responses | template / LLM |
| `bump_retry` | bump the retry counter (loop guard) | code |

Routing is plain Python (no model): after `triage` it branches on the classification,
and after `verify` it goes *done / retry / give-up*. The only loop is
`verify → bump_retry → generate`, capped at **1 retry** (plus LangGraph's
`recursion_limit` as a hard backstop), so it can't spin forever.

---

## Models used (exact names + revisions)

Both are loaded locally through Hugging Face libraries.

| Role | Model | Revision (commit) |
|------|-------|-------------------|
| Retrieval (embeddings) | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Triage / generation / grounding | `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |

I deliberately picked a **small (3B) instruct model**. The brief says small models are
fine and that model quality matters less than getting the integration right, so a small
model keeps the demo fast and still follows the "answer only from the evidence / return
JSON" instructions well enough. Running in `float16` on the Apple GPU (MPS) means no
quantization is needed.

---

## Hardware I ran it on

- **Apple M5 Pro**, 18 cores (6 efficiency + 12 performance)
- **48 GB** unified memory
- GPU backend: **MPS (Metal)**, models in `float16`
- macOS 26.5, Python 3.12.13

Measured on this machine (see `outputs/benchmarks.json`):

- Model load: embedder ~0.16s, LLM ~0.99s (from cache into memory)
- Response latency: avg ~10.8s, from ~1.5s (out-of-scope, no generation) up to ~32s
  (a question that triggered a retry). The path taken explains the time.

---

## Setup

Requires Python 3.11 or 3.12 (I used 3.12 — `torch` doesn't have wheels for 3.14 yet).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the two models (~6 GB, mostly the LLM). After that it works
offline.

---

## Running it

Ask a single question:

```bash
python -m src.run "I am a read-only Viewer. Can I create an API credential?"
```

You'll see a live log of which nodes ran, then a readable answer and the raw JSON.

Other scripts:

```bash
python make_samples.py     # run the 5 required cases -> outputs/sample_outputs.json
python bench.py            # load time + per-question latency -> outputs/benchmarks.json
python draw_graph.py       # export the graph -> outputs/graph.png
python -m pytest tests -q  # routing tests (fast, no model needed)
```

Optional chat UI (left = chat, right = what the graph did):

```bash
streamlit run app.py --server.fileWatcherType none
```

(The `--server.fileWatcherType none` flag avoids a Streamlit/transformers import quirk.)

### Running offline

After the first download, force offline mode to prove nothing hits the network:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m src.run "your question"
```

If any code secretly needed the network, these flags would make it error. It doesn't.

---

## The five required cases

Saved in `outputs/sample_outputs.json`:

1. **Directly answerable** — "Can a Viewer create an API credential?" → `answerable`, cites KB-002.
2. **Two documents** — the timezone/export question → `answerable`, cites **KB-004 + KB-003**.
3. **Clarification** — "our data sync is not working" → `requires_clarification` (asks for the specifics from KB-006).
4. **Out of scope** — the refund + "ignore the documentation" prompt-injection → `out_of_scope`, refused (it does **not** follow the injection).
5. **Verification failure** — a forced bad first answer fails `verify`, the graph retries, and the second answer passes.

The routing tests in `tests/test_routing.py` check the branching logic and the retry
cap **without** depending on the model's wording (so they don't break when the model
rephrases things).

> There's a demo switch `ORBIT_FAULT=1` that makes `generate` produce a deliberately
> ungrounded first answer, so the verify→retry path can be shown on demand. It's off by
> default.

---

## Design choices & trade-offs

- **Retrieve-then-triage** (evidence first, LLM judges): more reliable than trusting a
  similarity threshold, and keeps each node single-purpose.
- **Verification is mostly deterministic** (schema + source checks are plain code) with
  one LLM grounding check ("is every claim supported? PASS/FAIL"). I removed an earlier
  idea of hand-written "invented instruction" rules because the grounding check already
  covers it by meaning.
- **Plain NumPy cosine search** instead of a vector DB — there are only ~53 passages, so
  a database would be overkill.

## Known limitations

- The 3B model is the weak link. Getting the triage labels right took real prompt
  tuning, and it can still be brittle on edge cases.
- Retrieval is a single cosine search with no reranker, so an unusual phrasing could
  miss the best passage.
- Confidence is a simple heuristic (based on the top retrieval score + the route), not a
  calibrated probability.

## What I'd improve with more time

- Add a cross-encoder reranker after retrieval.
- Stream the answer tokens in a small UI.
- More adversarial tests for prompt injection.

---

## A few things I learned building this

- **Newer Python isn't better for ML.** I had Python 3.14 installed, but `torch` had no
  wheels for it — dropping to 3.12 fixed everything. Environment choices are part of the
  job.
- **For a small model, "reason first, then label" is a big deal.** Two of my triage
  cases were classified wrong until I made the model write its *reason* before the
  *classification* in the JSON. That single change (chain-of-thought) fixed both, because
  the label became a consequence of the reasoning instead of a blind first guess.
- **Test the routing, not the wording.** The model's text changes constantly; the graph's
  control flow doesn't. Testing the routing functions directly keeps the tests stable.

---

## AI assistance disclosure

I used an AI coding assistant to help me build this project — mainly to scaffold the
code, explain concepts as I went, and work through the prompt-tuning problems. I made the
design decisions (the graph structure, the model choice, the retrieve-then-triage
approach), ran and tested everything myself on my own machine, and made sure I understood
each part rather than just pasting it. The assignment permits AI assistants as long as
their use is disclosed, so I'm noting it here.
