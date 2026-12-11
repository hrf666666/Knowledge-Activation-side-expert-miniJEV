# iluvatar-experts-gen

**[中文](README.zh-CN.md) · English**

Turn a folder of documents into **pluggable domain experts** for a running LLM service —
then hot-swap knowledge bases, hot-mount experts, and serve millisecond decisions without
restarting anything. Pure numpy drives the whole zero-dependency path; models enter only
where you invite them.

## The method, on one page

```
  kb/<domain>/            ┌───────────── expert factory (tools/expert_factory.py, ~1 min) ─────────────┐
  plain documents   ──►   │ chunk ─► distill QA pairs (teacher LLM) ─► train router head (pure numpy)  │
  (.md/.txt/…)            │        ─► draft + grade two expert cards, ship the better one              │
                          └───────────────────────────────────────────────────────────────────────────┘
                                             │  experts/<domain>/  bundle.json + router.npz + qa.jsonl
                                             ▼  (hot-mounted at runtime, no restart)
  user chat ─► chat gateway ─► per-expert router head fires? ─► expert card fronts the model
               (tools/        ─► retrieve top-k chunks from the expert's KB ─► inject ─► llama-server
                chat_kb_gateway.py)

  mini-JEV (edge decisions, no LLM in the loop):
      teacher labels (JEV gateway /decide) ─► fit  score(option) = (U·e_query) · (V·e_option)
      U, V: dim × 64 bilinear head over a FROZEN encoder, fitted with numpy (tools/mini_jev.py)
      serves the same /decide shape at ~25–30 ms — and the gateway uses one as its expert-picker
```

An **expert bundle** = a responsibility *card* (the system persona), a trained *router head*
(should this expert answer?), and the knowledge base it fronts. Bundles are files; plugging
one in is a file landing in a watched directory. Swapping knowledge bases is one POST while
requests are in flight — in-flight calls keep the snapshot they started with.

## Three onboarding routes

Pick by what you have. Each route is self-contained.

| route | you need | you get | entry point |
|---|---|---|---|
| **Zero-dependency** | `pip install numpy` | gateway + KB hot-swap + retrieval + expert hot-mount + tests, all offline (built-in `LexicalEmbedder`, deterministic, no model) | `bash examples/demo_lexical.sh` |
| **Standard** | any llama-server-compatible **chat** and **embedding** endpoints (llama.cpp, vLLM, …) | `expert_factory` turns a document folder into a trained expert bundle in about a minute | [docs/getting-started.md](docs/getting-started.md) |
| **Accelerator** | the above plus GPUs (an Iluvatar CoreX pod or any CUDA box) and torch/transformers | mini-JEV teacher pipeline, multimodal mini-JEV (Chinese-CLIP), MoE profiling/surgery, LoRA hot-load | `scripts/setup-iluvatar.sh` → `scripts/start-expert-services.sh`, [docs/iluvatar-ops.md](docs/iluvatar-ops.md) |

The zero-dependency route runs the **real** serving code: the gateway, the KB registry and
the expert hub do not know or care that the embedder is lexical.

## Quickstart

```bash
# 0) one dependency, from the repo root
pip install numpy

# 1) start the gateway on the built-in lexical embedder (no model needed)
python3 tools/chat_kb_gateway.py --upstream http://127.0.0.1:9 \
    --port 8960 --kb-dir kb --kb ecom-support --expert-dir experts

# 2) list what is loaded
curl -s localhost:8960/v1/kbs | python3 -m json.tool

# 3) hot-load another KB and make it the active one (no restart)
curl -s localhost:8960/v1/kbs -X POST -H 'Content-Type: application/json' \
     -d '{"name": "banking", "source": "banking"}'
curl -s localhost:8960/v1/kbs/swap -X POST -H 'Content-Type: application/json' \
     -d '{"active": ["banking"]}'

# 4) retrieval, standalone
curl -s localhost:8960/v1/kbs/banking/search -X POST -H 'Content-Type: application/json' \
     -d '{"query": "信用卡挂失", "top_k": 2}'

# 5) build a real expert (needs a chat endpoint at :8902 and an embedding endpoint at :8910;
#    with the lexical embedder instead, drop --kb-embedder — see docs/getting-started.md)
python3 tools/expert_factory.py build ecom-support --source kb/ecom-support \
    --llm http://127.0.0.1:8902 --kb-embedder llama:http://127.0.0.1:8910 --out experts

# 6) the gateway hot-discovers it — or mount it explicitly
curl -s localhost:8960/v1/experts | python3 -m json.tool
curl -s localhost:8960/v1/experts/swap -X POST -H 'Content-Type: application/json' \
     -d '{"active": ["ecom-support"]}'
```

Chat works exactly like llama-server's `/v1/chat/completions` (the gateway injects retrieved
context and forwards everything else, streaming included) — step 4's chat call needs a real
upstream model; everything above it does not.

## API overview

| endpoint | verb | what it does |
|---|---|---|
| `/v1/kbs` | GET | list loaded KBs + the active set |
| `/v1/kbs` | POST | load a KB: `{"name", "source", "chunk_size"?, "overlap"?}` |
| `/v1/kbs/<name>` | DELETE | unload a KB |
| `/v1/kbs/swap` | POST | switch the active set: `{"active": ["name", …]}` (empty = unplug all) |
| `/v1/kbs/<name>/reload` | POST | rebuild a KB from its source |
| `/v1/kbs/<name>/search` | POST | standalone retrieval: `{"query", "top_k"?, "image"?}` |
| `/v1/experts` | GET | list experts (autodiscovers `--expert-dir` live) |
| `/v1/experts` | POST | mount a bundle: `{"name"}` or `{"bundle_dir"}` |
| `/v1/experts/<name>` | DELETE | unmount an expert |
| `/v1/experts/swap` | POST | switch active experts |
| `/decide` | POST | decision gateways (`tools/jev_decide.py`, `tools/mini_jev.py`, `tools/multimodal_jev.py`): `{"kind":"choice","state","question","options"}` → label + distribution |
| anything else | * | forwarded untouched to the upstream model server (`/v1/chat/completions`, `/health`, …) |

Request-scoped overrides: `"kb": "name" | ["a","b"] | "auto" | false` and `"kb_top_k": 1..32`
on chat/decide requests; `"expert": "name" | false` on chat requests.

## What ships in this repo (and what does not)

Committed, ready to use:

- **7 knowledge bases** under `kb/` (ecom-support, banking, cloud-ops, manufacturing,
  civil-law, criminal-law, facility-cooling). The ecom-support KB also carries 8 ticket
  images with caption sidecars, used by the CLIP image-index demo.
- **2 example expert bundles** under `experts/` — `civil-law` and `criminal-law`, each with
  `bundle.json`, `router.npz`, `qa.jsonl`, `metrics.json`. **These are small demo bundles
  (five distilled QA pairs each); for every other domain, build your own with
  `tools/expert_factory.py`** — that is the intended workflow, and it needs no labels.
- **3 mini-JEV bundles** under `mini-jevs/` (ecom-support, cloud-ops, ecom-support-mm),
  each a frozen-encoder + bilinear head, servable via `tools/mini_jev.py --serve` /
  `tools/multimodal_jev.py --serve` with your own embedding/CLIP endpoints.
- The law decision-head artifacts and training data under `lora/` (weights themselves are
  not committed), the CoreX toolchain shim under `iluvatar/`, the card-health probe under
  `bin/`, and the ops runbook `docs/iluvatar-ops.md`.

Not committed: model weights (GGUF/HF), KB caches, server logs — `.gitignore` keeps them
out; regenerate or point the tools at your own.

## Repo layout

```
serve/knowledge.py          hot-pluggable KB engine (ingest, embedders, registry, snapshots)
serve/clip_server.py        Chinese-CLIP image encoder side service (optional, torch)
tools/chat_kb_gateway.py    the chat gateway: KB + expert hot-plug in front of llama-server
tools/jev_decide.py         JEV-35B decision gateway (/decide) with hot KB grounding
tools/expert_factory.py     document folder -> trained expert bundle (~1 min)
tools/mini_jev.py           mini-JEV factory + serving (frozen encoder, rank-64 bilinear head)
tools/multimodal_jev.py     image+text mini-JEV (Chinese-CLIP + text encoder)
tools/jev_distill.py        distill a small base LLM into a decision expert (no backprop)
tools/e1_quality.py         quality gates for generated training cases
tools/mm_build_dataset.py   seeded static dataset builder for the multimodal mini-JEV
tools/mm_ticket_images.py   deterministic synthetic ticket-image renderer
tools/moe_profile.py        MoE router-gate profiler (offline, CPU)
tools/moe_surgery.py        offline GGUF surgery: prefix cuts, expert pruning, renumbering
tools/law_decisions.py      law decision-case generator (rejection sampling)
examples/demo_lexical.sh    zero-dependency end-to-end smoke demo
tests/test_smoke.py         offline pytest suite (retrieval, chunking, routing, quality gates)
kb/                         example knowledge bases
experts/                    example expert bundles (civil-law, criminal-law)
mini-jevs/, mm-data/        example mini-JEV bundles and their multimodal datasets
lora/                       law decision-head JSONs + training/eval data
scripts/                    setup + full-stack launcher
iluvatar/, bin/             CoreX toolchain shim and card-health probe
docs/                       getting-started, architecture, hardware runbook
```

## Docs

- [docs/getting-started.md](docs/getting-started.md) — from zero to your first expert, including
  how to bring up llama-server-compatible chat/embedding endpoints.
- [docs/architecture.md](docs/architecture.md) — pipeline data flow and every artifact's schema.
- [docs/iluvatar-ops.md](docs/iluvatar-ops.md) — hardware runbook learned on Iluvatar BI-V150 pods
  (card health, CoreX quirks, build commands).

## License

Apache-2.0 — see [LICENSE](LICENSE).
