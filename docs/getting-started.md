# Getting started — from your own document folder to a serving expert

This is a production toolbox: everything below assumes you bring numpy and your own
llama-server-compatible model endpoints. Two things are worth doing first, both offline:

```bash
git clone <this repo> && cd iluvatar-experts-gen
pip install numpy
python3 -m pytest tests/ -q          # sanity: the toolbox's own offline suite should pass
```

---

## 0. Bring up your chat and embedding endpoints

<details>
<summary><b>llama.cpp page: a chat endpoint on :8902 and an embedding endpoint on :8910</b></summary>

Build [llama.cpp](https://github.com/ggml-org/llama.cpp) once, then run two servers —
one with a chat model, one with an embedding model, exactly the official way:

```bash
git clone https://github.com/ggml-org/llama.cpp
cmake -B llama.cpp/build -S llama.cpp -DGGML_NATIVE=ON
cmake --build llama.cpp/build --target llama-server -j

BIN=llama.cpp/build/bin
# chat endpoint: any instruct GGUF you have
$BIN/llama-server -m /path/to/chat-model.gguf -c 8192 --port 8902 --host 127.0.0.1
# embedding endpoint: an embedding GGUF (e.g. a bge-m3 GGUF), started with --embedding
$BIN/llama-server -m /path/to/embedding-model.gguf --embedding --pooling mean \
    -c 8192 --port 8910 --host 127.0.0.1
```

Or skip this page entirely: any OpenAI-shaped server (vLLM, LM Studio, an API gateway)
works, as long as `/v1/chat/completions` and `/v1/embeddings` answer. Pass their URLs with
`--llm` / `--kb-embedder llama:http://host:port` wherever a tool asks.
</details>

Endpoint requirements per tool (also in each `--help`):

| tool | chat | embeddings | other |
|---|---|---|---|
| `expert_factory.py build` | ✔ (teacher) | ✔ (`--kb-embedder`; or `lexical`) | — |
| `chat_kb_gateway.py` | upstream (chat forwarding) | ✔ when `--kb-embedder llama:` (or `lexical`) | optional `--clip` for images |
| `mini_jev.py --build` | ✔ writer + a `/decide` teacher | ✔ (`--embedder`) | — |
| `multimodal_jev.py` | — | ✔ | Chinese-CLIP dir + torch/transformers |
| `jev_decide.py` | a llama-server serving the decision model | ✔ for KB grounding | the model's `decision_head.json` |

## 1. Start from a document folder

Point the factory at any folder of `.md/.txt/.jsonl/.csv` (or a single file). If you have
nothing at hand, borrow one of the seven example directories in `kb/` — they exist so your
first run has input.

```bash
python3 tools/expert_factory.py build my-domain --source kb/ecom-support \
    --llm http://127.0.0.1:8902 --kb-embedder llama:http://127.0.0.1:8910 --out experts
```

What happens (about a minute, watched in the terminal): the folder is ingested into ~900
character chunks → your chat endpoint distills one question/answer pair per chunk (no
human labels) → a softmax router head is trained in numpy over question embeddings, with
off-domain negatives so the expert can abstain → two candidate expert cards are drafted
and graded against held-out QA by exact-fact match; the winner ships.

The output is a bundle directory `experts/my-domain/`:

```
bundle.json   card + threshold + metrics (the hot-plug unit)
router.npz    W, b, class names — "should this expert answer?"
qa.jsonl      the distilled training pairs (train/test split marked)
metrics.json  router accuracy, card grades, timings — computed from the run itself
```

Schemas: [architecture.md](architecture.md). Nothing here is pre-built; every bundle you
serve is one you produced from your own documents.

## 2. Serve it hot

Start the gateway pointed at your document root and the expert output directory:

```bash
python3 tools/chat_kb_gateway.py --upstream http://127.0.0.1:8902 --port 8960 \
    --host 127.0.0.1 --kb-dir kb --kb ecom-support \
    --kb-embedder llama:http://127.0.0.1:8910 --expert-dir experts
```

- `--expert-dir experts` turns on live autodiscovery: a bundle directory that appears there
  is mounted and activated on the spot — no restart of the gateway or of llama-server.
- Chat exactly like llama-server, streaming included; retrieval and the expert's card are
  injected automatically:

```bash
curl -s localhost:8960/v1/chat/completions -H 'Content-Type: application/json' -d \
  '{"messages": [{"role": "user", "content": "退货的运费谁出？"}], "max_tokens": 200}'
curl -s localhost:8960/v1/experts | python3 -m json.tool
curl -s localhost:8960/v1/experts/swap -X POST -H 'Content-Type: application/json' \
     -d '{"active": ["my-domain"]}'
```

The gateway's own mechanics — hot KB load/swap/search — do not need any model endpoint
(the built-in `LexicalEmbedder` runs them on numpy alone); `bash examples/demo_lexical.sh`
shows exactly that, and production retrieval quality comes from `--kb-embedder llama:…`.

## 3. Millisecond decisions: mini-JEV (accelerator)

With GPUs and torch/transformers, train a decision head instead of routing through an LLM:
a frozen encoder + a rank-64 bilinear matching head fitted in numpy against a teacher's
rejection-sampled labels; it serves `/decide` at 25–30 ms.

```bash
# teacher = a /decide gateway (e.g. tools/jev_decide.py --serve), writer = your chat endpoint
python3 tools/mini_jev.py --build my-domain --kb-dir kb \
    --teacher http://127.0.0.1:5500 --writer http://127.0.0.1:8902 \
    --embedder llama:http://127.0.0.1:8910 --out mini-jevs
# serve it — same /decide API shape, one embedding forward per decision
python3 tools/mini_jev.py --domain my-domain --kb-dir kb \
    --embedder llama:http://127.0.0.1:8910 --out mini-jevs --serve 5504
```

Sub-routes, each a single tool:

- **Expert-picker head** (`tools/mini_jev.py --build-activation`): one mini-JEV whose
  options are the expert domains themselves — the gateway's fast "which expert(s) to load".
- **Multimodal mini-JEV** (`tools/multimodal_jev.py`): image+text → team routing with
  Chinese-CLIP + a text encoder; dataset from `tools/mm_build_dataset.py`, renders from
  `tools/mm_ticket_images.py`.
- **CLIP service** (`serve/clip_server.py`): image embeddings for KB image indexing and
  gateway `--clip clip:http://127.0.0.1:8915` requests.
- **Decision gateway** (`tools/jev_decide.py`): serves a full-size decision model's
  `/decide` with the same hot-KB grounding.
- **MoE tools** (`tools/moe_profile.py`, `tools/moe_surgery.py`): profile which routed
  experts a domain uses; cut/prune GGUF MoE checkpoints offline.
- **LoRA hot-load**: adapters mount at runtime through llama-server's `/lora-adapters`.

On an Iluvatar CoreX pod, `bash scripts/setup-iluvatar.sh` then
`LLAMA_BIN=… bash scripts/start-expert-services.sh` brings the whole stack up with card
health probing and CPU fallback; hardware specifics live in [iluvatar-ops.md](iluvatar-ops.md).

## Where things land

| what | where |
|---|---|
| your expert bundles | `experts/` (the factory's default `--out`) |
| your mini-JEV bundles | `mini-jevs/` (default `--out` of `mini_jev.py`) |
| knowledge bases you ingest | any folder, read through the gateway's `--kb-dir` (sources must stay inside it) |
| KB build caches | `kb-cache/` (git-ignored; safe to delete) |
| server logs (start script) | `/tmp/iluvatar-experts/` |

None of these are pre-populated — the repo ships tools and `kb/` example inputs only.

## Troubleshooting

- **Gateway 400 "unknown knowledge base"** — a request named a KB that is not loaded; load
  it via `POST /v1/kbs` or swap it in.
- **Embedder mismatch** — a KB is searched with the embedder that built it; if you built
  with `lexical`, keep `--kb-embedder lexical` (the default) on the gateway.
- **expert_factory "only N usable pairs"** — the source folder is too small; add documents.
- **Expert not discovered** — the bundle needs `bundle.json` (+ `router.npz` to be
  routable) directly under `--expert-dir/<name>/`; check the gateway's stderr for
  `[expert-auto] skipped …` lines.
- **Card/node health on CoreX** — `torch.cuda.is_available()` lies on wedged cards; see
  [iluvatar-ops.md](iluvatar-ops.md) §1 and use `bin/ivcard-probe`.
