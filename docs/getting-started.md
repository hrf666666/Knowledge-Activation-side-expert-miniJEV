# Getting started — from zero to your first expert

Three routes, in increasing order of what you need. Steps 1–2 (the zero-dependency route)
work on any machine with Python 3 and numpy; nothing downloads, nothing calls out.

```bash
git clone <this repo> && cd iluvatar-experts-gen
pip install numpy
python3 -m pytest tests/ -q          # sanity: the offline suite should pass
```

---

## Route A — zero-dependency: hot KBs and experts, no model

The gateway's default embedder (`lexical`) hashes word/character n-grams into a fixed
matrix — deterministic, no model, no GPU. Start it and use every hot operation:

```bash
python3 tools/chat_kb_gateway.py --upstream http://127.0.0.1:9 \
    --port 8960 --kb-dir kb --kb ecom-support --expert-dir experts
```

- `--upstream` is only contacted for chat requests and unknown paths; this demo never chats,
  so a dead upstream is fine.
- `--kb-dir kb --kb ecom-support` loads and activates one KB at start.
- `--expert-dir experts` turns on live autodiscovery: any `bundle.json` that appears under
  the directory is mounted and activated on the spot.

Then, from another terminal:

```bash
curl -s localhost:8960/v1/kbs | python3 -m json.tool            # what is loaded / active
curl -s localhost:8960/v1/kbs -X POST -H 'Content-Type: application/json' \
     -d '{"name": "banking", "source": "banking"}'              # hot-load another KB
curl -s localhost:8960/v1/kbs/swap -X POST -H 'Content-Type: application/json' \
     -d '{"active": ["banking"]}'                               # hot-swap the active set
curl -s localhost:8960/v1/kbs/banking/search -X POST -H 'Content-Type: application/json' \
     -d '{"query": "银行卡被冻结了怎么办", "top_k": 3}'          # standalone retrieval
curl -s localhost:8960/v1/experts | python3 -m json.tool        # experts hot-mounted from experts/
```

`bash examples/demo_lexical.sh` runs all of the above by itself and cleans up after.

## Route B — standard: build a real expert (~1 min)

You need two llama-server-compatible HTTP endpoints (any server that speaks OpenAI's
`/v1/chat/completions` and `/v1/embeddings`):

<details>
<summary><b>How to start a llama-server chat endpoint (:8902) and an embedding endpoint (:8910)</b></summary>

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

Or skip this page entirely: any OpenAI-compatible server (vLLM, LM Studio, an API gateway)
works, as long as `/v1/chat/completions` and `/v1/embeddings` answer. Pass their URLs with
`--llm` / `--kb-embedder llama:http://host:port`.
</details>

Build an expert from a document folder (here: the shipped ecom-support KB):

```bash
python3 tools/expert_factory.py build ecom-support --source kb/ecom-support \
    --llm http://127.0.0.1:8902 --kb-embedder llama:http://127.0.0.1:8910 --out experts
```

The factory: ingests the folder → asks the chat model to distill one QA pair per chunk →
trains a softmax router head over question embeddings (numpy, with off-domain negatives
from sibling experts) → drafts two expert cards, grades them on held-out QA and ships the
winner into `experts/ecom-support/` (`bundle.json`, `router.npz`, `qa.jsonl`,
`metrics.json`). With a running gateway from Route A (`--expert-dir experts`), the new
bundle is serving within one directory scan — no restart.

Talk to it like llama-server (retrieval + the expert's card happen automatically):

```bash
curl -s localhost:8960/v1/chat/completions -H 'Content-Type: application/json' -d \
  '{"messages": [{"role": "user", "content": "退货的运费谁出？"}], "max_tokens": 200}'
```

## Route C — accelerator: mini-JEV, multimodal, LoRA

For GPUs (an Iluvatar CoreX pod or any CUDA box), with torch/transformers installed:

```bash
# one-time toolchain setup on a CoreX pod (ivcc shim + card health probe); harmless elsewhere
bash scripts/setup-iluvatar.sh

# bring up the whole stack: embedder + chat model + gateways, GPU with CPU fallback
LLAMA_BIN=/path/to/llama.cpp/build/bin bash scripts/start-expert-services.sh
```

Sub-routes (each is a single tool; all write bundles under the repo):

- **mini-JEV** (`tools/mini_jev.py`): a frozen encoder + a rank-64 bilinear matching head
  fitted in numpy against a teacher's rejection-sampled labels; serves `/decide` at
  25–30 ms. `python3 tools/mini_jev.py --build DOMAIN --kb-dir kb --teacher … --writer … --embedder …`,
  then `--domain DOMAIN --serve 5504`. The shipped examples in `mini-jevs/` serve directly.
- **Expert-picker head** (`tools/mini_jev.py --build-activation`): one mini-JEV whose
  options are the expert domains themselves — the gateway's fast "which expert(s) to load".
- **Multimodal mini-JEV** (`tools/multimodal_jev.py`): image+text → team routing with
  Chinese-CLIP + a text encoder (`--clip models/chinese-clip`, `pillow` needed). Dataset
  builder: `tools/mm_build_dataset.py`; renderer: `tools/mm_ticket_images.py`.
- **CLIP service** (`serve/clip_server.py`): image embeddings for KB image indexing and
  gateway `--clip clip:http://127.0.0.1:8915` requests.
- **Decision gateway** (`tools/jev_decide.py`): serves a full-size decision model's
  `/decide` with the same hot-KB grounding; `lora/jev35b_*.json` show the head format.
- **MoE tools** (`tools/moe_profile.py`, `tools/moe_surgery.py`): profile which routed
  experts a domain actually uses; cut/prune GGUF MoE checkpoints offline.
- **LoRA hot-load**: adapters mount at runtime through llama-server's `/lora-adapters`;
  no process restarts. Hardware specifics live in [iluvatar-ops.md](iluvatar-ops.md).

## Where things land

| what | where |
|---|---|
| knowledge bases you ingest | any folder; the gateway reads it through `--kb-dir` (sources must stay inside it) |
| expert bundles | `experts/` (default `--out` of the factory; the gateway watches it) |
| mini-JEV bundles | `mini-jevs/` |
| KB build caches | `kb-cache/` (git-ignored; safe to delete) |
| server logs (start script) | `/tmp/iluvatar-experts/` |

## Troubleshooting

- **Gateway 400 "unknown knowledge base"** — a request named a KB that is not loaded; load
  it via `POST /v1/kbs` or swap it in.
- **Embedder mismatch** — a KB is searched with the embedder that built it; if you built
  with `lexical`, keep `--kb-embedder lexical` (default) on the gateway.
- **expert_factory "only N usable pairs"** — the source folder is too small; add documents.
- **Card/Node health on CoreX** — `torch.cuda.is_available()` lies on wedged cards; see
  [iluvatar-ops.md](iluvatar-ops.md) §1 and use `bin/ivcard-probe`.
