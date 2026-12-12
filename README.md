# iluvatar-experts-gen

**[中文](README.zh-CN.md) · English**

A **production toolbox**: point it at your own documents and it manufactures hot-pluggable
domain experts and millisecond decision heads for a running LLM service — knowledge bases
that swap without restarts, experts that mount by landing in a directory, decisions served
from a frozen encoder. Bring numpy and your own model endpoints; the tools do the rest.

## The method, on one page

```
  kb/<domain>/            ┌───────────── expert factory (tools/expert_factory.py, ~1 min) ────────────┐
  your documents    ──►   │ chunk ─► distill QA pairs (your chat endpoint) ─► train router head       │
  (.md/.txt/…)            │        (pure numpy) ─► draft + grade two expert cards, ship the better    │
                          └───────────────────────────────────────────────────────────────────────────┘
                                             │  experts/<domain>/  bundle.json + router.npz + qa.jsonl
                                             ▼  (hot-mounted at runtime, no restart)
  user chat ─► chat gateway ─► per-expert router head fires? ─► expert card fronts the model
               (tools/        ─► retrieve top-k chunks from the expert's KB ─► inject ─► llama-server
                chat_kb_gateway.py)

  mini-JEV (edge decisions, no LLM in the loop):
      teacher labels (a /decide gateway) ─► fit  score(option) = (U·e_query) · (V·e_option)
      U, V: dim × 64 bilinear head over a FROZEN encoder, fitted with numpy (tools/mini_jev.py)
      serves the same /decide shape at ~25–30 ms — and the gateway uses one as its expert-picker
```

An **expert bundle** = a responsibility *card* (the system persona), a trained *router head*
(should this expert answer?), and the knowledge base it fronts. Bundles are files; plugging
one in is a file landing in a watched directory. Swapping knowledge bases is one POST while
requests are in flight — in-flight calls keep the snapshot they started with.

## What you need

- **numpy** — the only package the toolbox itself requires (`pip install numpy`).
- **Your own llama-server-compatible endpoints** — the tools talk plain HTTP:
  `/v1/chat/completions` for teacher/writer roles, `/v1/embeddings` for semantic
  embeddings. llama.cpp's `llama-server`, vLLM, or any OpenAI-shaped server works; exact
  commands in [docs/getting-started.md](docs/getting-started.md).
- **Optional, accelerator route only**: torch + transformers (+ peft for LoRA training
  elsewhere), a CUDA box or an Iluvatar CoreX pod.

Per-tool endpoint requirements are in each tool's `--help`.

## The routes

| route | you provide | entry point |
|---|---|---|
| **Produce real experts** | a chat endpoint + an embedding endpoint + a folder of documents | `tools/expert_factory.py build` → hot-mount under `/v1/experts` |
| **Accelerator** | GPUs (Iluvatar CoreX pod or any CUDA box) + torch/transformers | mini-JEV teacher pipeline (`tools/mini_jev.py`), multimodal mini-JEV (`tools/multimodal_jev.py`), MoE profiling/surgery, LoRA hot-load — `scripts/setup-iluvatar.sh` → `scripts/start-expert-services.sh`, runbook in [docs/iluvatar-ops.md](docs/iluvatar-ops.md) |
| Gateway mechanics only (code fact, no model involved) | nothing but numpy | `bash examples/demo_lexical.sh` — the serving layer (KB hot-load/swap/search) runs on the built-in deterministic `LexicalEmbedder` |

The demo exercises the **real** serving code; production quality retrieval comes from
pointing the same gateway at a real embedding endpoint (`--kb-embedder llama:http://…`).

## Quickstart

```bash
# 0) one dependency, from the repo root
pip install numpy

# 1) start the gateway (retrieval/hot-swap work immediately, no model needed)
python3 tools/chat_kb_gateway.py --upstream http://127.0.0.1:9 \
    --port 8960 --kb-dir kb --kb ecom-support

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

# 5) produce an expert from your documents — YOUR chat (:8902) and embedding (:8910)
#    endpoints; with the lexical embedder instead, drop --kb-embedder
python3 tools/expert_factory.py build my-domain --source kb/ecom-support \
    --llm http://127.0.0.1:8902 --kb-embedder llama:http://127.0.0.1:8910 --out experts

# 6) restart-free mounting: point a gateway at the output dir (or POST it live)
python3 tools/chat_kb_gateway.py --upstream http://127.0.0.1:8902 --port 8961 \
    --kb-dir kb --expert-dir experts
curl -s localhost:8961/v1/experts | python3 -m json.tool
curl -s localhost:8961/v1/experts/swap -X POST -H 'Content-Type: application/json' \
     -d '{"active": ["my-domain"]}'
```

Chat works exactly like llama-server's `/v1/chat/completions` — the gateway injects
retrieved context (and the selected expert's card) and forwards everything else, streaming
included.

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

## What ships in this repo

This repo ships **tools and example inputs — no pre-built artifacts**. Everything you serve
is something you produce with these tools from your own documents.

- `kb/` — **seven example document directories** (ecom-support, banking, cloud-ops,
  manufacturing, civil-law, criminal-law, facility-cooling): input examples so the factory
  has something to chew on in your first minute. Replace them with your own documents.
- `tools/`, `serve/` — the production tools (factory, gateways, mini-JEV, multimodal, MoE).
- `tests/` — the offline quality gate for the toolbox code itself (`pytest`).
- `scripts/`, `iluvatar/`, `bin/` — stack launcher, CoreX toolchain shim, card-health probe.
- `docs/` — getting-started, architecture (+ every artifact's schema), hardware runbook.

Output locations are yours: `experts/` (the factory's default `--out`) and `mini-jevs/`
(mini-JEV bundles) are created by your runs, `kb-cache/` is the rebuildable KB cache —
all git-ignored or disposable.

## Repo layout

```
serve/knowledge.py          hot-pluggable KB engine (ingest, embedders, registry, snapshots)
serve/clip_server.py        Chinese-CLIP image encoder side service (optional, torch)
tools/chat_kb_gateway.py    the chat gateway: KB + expert hot-plug in front of llama-server
tools/jev_decide.py         JEV decision gateway (/decide) with hot KB grounding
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
examples/demo_lexical.sh    minimal gateway demo: hot KB load/swap/search
tests/test_smoke.py         offline pytest suite (retrieval, chunking, routing, hot-mount)
kb/                         example input documents (7 domains)
scripts/                    setup + full-stack launcher
iluvatar/, bin/             CoreX toolchain shim and card-health probe
docs/                       getting-started, architecture, hardware runbook
```

## Docs

- [docs/getting-started.md](docs/getting-started.md) — from your own document folder to a
  serving expert, including how to bring up llama-server-compatible chat/embedding endpoints.
- [docs/architecture.md](docs/architecture.md) — pipeline data flow, every artifact's schema,
  and how the gateway consumes the artifacts.
- [docs/iluvatar-ops.md](docs/iluvatar-ops.md) — hardware runbook learned on Iluvatar BI-V150
  pods (card health, CoreX quirks, build commands).

## License

Apache-2.0 — see [LICENSE](LICENSE).
