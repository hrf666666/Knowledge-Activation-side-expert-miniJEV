# Architecture — pipeline, data flow, artifact schemas

## The pipeline at a glance

```
                        ┌────────────────────────── offline (no serving) ──────────────────────────┐
                        │                                                                          │
  kb/<domain>/*.md ─┐   │  ┌────────────┐   ┌──────────────┐   ┌───────────────┐   ┌────────────┐  │
  .txt .jsonl .csv  ├──┴─►│  │ ingest     │──►│ distill QA   │──►│ train router  │──►│ draft+grade│  │
  .log .png…        │     │  │ chunk_text │   │ (teacher LLM)│   │ head (numpy)  │   │ expert     │  │
                    └────►│  │ 900/140    │   │ 1 pair/chunk │   │ softmax CE    │   │ cards, ship│  │
                        │  └────────────┘   └──────────────┘   └───────────────┘   └────────────┘  │
                        │   chunks[{text,source}]   qa.jsonl            router.npz      bundle.json │
                        └──────────────────────────────────────────────────────────────────────────┘
                                │                                        │            │
                                ▼ hot-load (also: KB cache under kb-cache/)│            ▼ watched dir
        ┌──────────────────────────────────────┐                ┌───────────┴───────────────┐
        │ KBRegistry  (serve/knowledge.py)     │                │ ExpertHub (chat gateway)  │
        │  name → KnowledgeBase(chunks,        │  autodiscover  │  router head fires? ─► card
        │             matrix, embedder)        │───────────────►│  retrieval on that KB ────┼──► llama-server
        │  snapshot(): in-flight requests keep │  hot mount     │  (compose cards, merge KBs)│    (chat)
        │  their KB; swaps are one assignment  │                └───────────────────────────┘
        └──────────────────────────────────────┘

  mini-JEV side (edge decisions, no LLM at inference):
      teacher /decide labels ──► fit U,V (dim×64 bilinear, numpy) ──► mini-jevs/<domain>/{head.npz,bundle.json}
                                                                     ──► /decide in 25–30 ms
```

## Stage-by-stage data flow

1. **ingest** (`serve/knowledge.py: ingest`) — walks a directory (or reads one file) for
   `.txt/.md/.jsonl/.csv/.log` plus images. Plain text goes through `chunk_text`
   (paragraph-preserving chunks of ~900 chars, 140 requested / 120 effective overlap).
   `.jsonl` lines with a `text`/`content` field become one chunk each (other fields ride
   along as metadata). Images become caption chunks: sidecar `<stem>.txt` → `captions.jsonl`
   → a `vl:` captioner → `"[图片] <name>"` placeholder. Output: `chunks = [{"text",
   "source", …meta}]`.
2. **embed** — `LexicalEmbedder` (default; hashed ASCII words + CJK 2/3-grams, dim 2048,
   blake2b → deterministic) or `LlamaEmbedder` (`--kb-embedder llama:http://host:port`).
   Rows are L2-normalized; retrieval is a dot product on a row-normalized matrix.
3. **KB build/cache** — `KnowledgeBase.build` hashes the source (path+size+mtime) into a
   fingerprint and reattaches from `kb-cache/<name>/` when it matches; otherwise it embeds
   and atomically writes `chunks.jsonl + embeddings.npy + manifest.json`.
4. **registry & hot operations** (`KBRegistry`) — `load/unload/reload/swap` build the new
   state outside the lock, then publish it in one assignment. `snapshot()` hands request
   handlers an immutable tuple, so a swap never breaks or mixes an in-flight answer.
5. **distill** (`tools/expert_factory.py: distill`) — the teacher LLM turns each chunk into
   one QA pair (rejection: question ≥6, answer ≥4 chars). Output `qa.jsonl`, split
   train/test 80/20 with a fixed seed.
6. **router head** (`train_router`) — full-batch gradient descent on softmax cross-entropy
   (L2-regularized, numpy only) over the embedder's question vectors. Classes: this
   domain + sibling experts' train questions, else 12 synthesized off-domain questions.
   The abstain threshold is calibrated on the train set (routing-wrong scores 0).
7. **cards** — two persona drafts are graded on held-out QA by exact-fact match (`fact_hit`)
   with top-k retrieval; the better card ships, and the no-card retrieval baseline is
   reported alongside so the card has to earn its place.
8. **expert hub** (`chat_kb_gateway.ExpertHub`) — watches `--expert-dir`, loads bundles
   (card + router row + its KB), and at chat time multi-selects: every active expert whose
   own classifier fires above its calibrated threshold joins; cards compose into one
   persona, retrieval merges across their KBs by score.
9. **mini-JEV** (`tools/mini_jev.py`) — `score(option | state, question) =
   (U·e_query)·(V·e_option)` where `e_query` embeds question+state+retrieved KB chunks and
   `e_option` embeds a per-team anchor text. U, V (d×64) and a temperature are fitted with
   numpy against teacher-labeled cases; inference is one embedding forward.

## How the gateway consumes the artifacts

An expert bundle becomes serving state in three reads (`ExpertHub.load`, then `scan()` for
any directory you did not mount explicitly):

1. `bundle.json` → `name`, `card` (the system persona injected when this expert answers),
   `anchor` (used for zero-shot routing of head-less bundles), `threshold` (abstain cutoff).
2. `router.npz` → `W`/`b`/`classes` are kept per expert. At chat time the hub embeds the
   last user message once, computes `softmax(Wᵀq + b)` per active expert, and multi-selects:
   every expert whose own class wins with `p ≥ threshold` joins the answer. A bundle with
   `bundle.json` but no `router.npz` is **cold-start**: it is still listed and mountable,
   and scores zero-shot against its anchor (bilinear via the activation head when one is
   trained, plain cosine otherwise, cutoff 0.62).
3. `bundle.source` → the registry loads that KB under the expert's name, so the expert's
   retrieval set travels with it (a repo-relative source resolves under the gateway's
   `--kb-dir`; an existing absolute path is honored as-is).

Live behaviour: `GET /v1/experts` rescans `--expert-dir` when its mtime changed — new
bundles mount **and** activate themselves; `POST /v1/experts` mounts by name or explicit
`bundle_dir`; `POST /v1/experts/swap`, `DELETE /v1/experts/<name>` rearrange; routing
decisions of the last 50 questions are visible at `/v1/experts/route-log`.

The mini-JEV side plugs into the same story: `tools/mini_jev.py --build-activation` trains
one head over an experts directory (options = the experts themselves) and writes it to
`<out>/_activation/`; the hub picks that up on its next scan and uses it as the primary
multi-select router, with per-expert binary heads still renormalizing against their own
off-domain classes.

## Artifact schemas

### `experts/<name>/bundle.json` (expert_factory)

| field | meaning |
|---|---|
| `name` | expert name (= directory name, = router's positive class) |
| `source` | the KB source this expert was trained from (repo-relative resolves under the gateway's `--kb-dir`) |
| `anchor` | one-line responsibility summary, used for zero-shot routing |
| `card` | the shipped system persona (fronts the model when the expert is selected) |
| `card_style` | which draft won (`policy` / `guide`) |
| `threshold` | calibrated confidence cutoff for the router's positive class |
| `built_at` | unix timestamp |
| `metrics` | the same JSON as `metrics.json` (inlined for self-containment) |

### `experts/<name>/router.npz`

| key | shape | meaning |
|---|---|---|
| `W` | `(embedder_dim, n_classes)` | softmax router weights (dim = 2048 for lexical) |
| `b` | `(n_classes,)` | bias |
| `classes` | `(n_classes,)` object array | class names, `[name, …, "off-domain"]`; the gateway only answers for the class equal to the expert's own name |

### `experts/<name>/qa.jsonl`

One distilled pair per line: `{"question", "answer", "source", "chunk", "split": "train"|"test"}`
(`chunk` = index of the source chunk; the negatives are not stored here).

### `experts/<name>/metrics.json`

`{"chunks", "qa_total", "heldout", "router": {"classes", "train_acc", "heldout_acc",
"threshold", "iters"}, "cards": {"policy": s, "guide": s}, "retrieval_only_baseline",
"shipped_card", "build_seconds"}` — every number is computed from the run itself.

### `mini-jevs/<domain>/bundle.json` (mini_jev.py / multimodal_jev.py)

`{"domain", "anchors": {option: anchor text}, "options": [option…], "kb", "rank"
(64; 32 for mm), "temperature", "cases", "case_split", "agreement": {"train", "holdout"},
"code_version", "built_at", "build_seconds"}`; the multimodal variant adds `clip_dir`,
`query_dim` (1536 = 512 image + 1024 text) and a holdout fraction.

### `mini-jevs/<domain>/head.npz`

| key | shape | meaning |
|---|---|---|
| `U` | `(query_dim, rank)` | query-side projection |
| `V` | `(option_dim, rank)` | option-side projection |
| `T` | scalar | fitted temperature |
| `opt_emb` | `(n_options, option_dim)` | L2-normalized anchor embeddings |
| `options` | `(n_options,)` object array | option texts, in training order |

Serving: `logits = ((q @ U) @ (opt_emb @ V).T) / T` → softmax → label + distribution
(`tools/mini_jev.py --serve`, `tools/multimodal_jev.py --serve`).

### KB cache `kb-cache/<name>/` (git-ignored, rebuilds automatically)

`chunks.jsonl` (the ingested chunks), `embeddings.npy` (`(n_chunks, dim)` float32,
row-normalized), optional `images.npy` (CLIP side matrix, aligned to chunk order), and
`manifest.json` (`{"name", "source", "fingerprint", "embedder", "dim", "chunks", "clip",
"built_at"}` — the fingerprint gates reuse).

## Consistency guarantees worth knowing

- **No half-built state is ever visible.** Every mutation prepares a fresh object, then
  swaps one reference under a short lock; readers work on snapshots.
- **A KB is searched with the embedder that built it** (the manifest records the embedder
  name and dim; a mismatch falls through to a rebuild).
- **Determinism**: the lexical embedder hashes with blake2b (not Python's salted `hash`),
  training uses fixed seeds — the offline tests rely on both.
