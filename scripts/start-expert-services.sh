#!/usr/bin/env bash
# start-expert-services.sh — bring up the full serving stack: embedder + chat model
# (+ optional JEV model and CLIP encoder), then the gateways on top of them.
#
# Everything is driven by environment variables with sensible defaults; the script
# only assumes a llama.cpp llama-server binary and GGUF models you provide. All
# services run in the background; logs go to $LOG_DIR. Re-running is idempotent:
# a service whose /health already answers is left alone.
#
# Variables (all optional unless noted):
#   LLAMA_BIN       directory containing llama-server (or it must be on PATH)
#   REPO_ROOT       this repository (default: the script's parent directory)
#   MODELS_DIR      GGUF models root                     (default: $REPO_ROOT/models)
#   EMB_MODEL       embedding GGUF                      (default: $MODELS_DIR/bge-m3/bge-m3-Q5_K_M.gguf)
#   CHAT_MODEL      chat GGUF                           (default: $MODELS_DIR/chat/chat-Q4_K_M.gguf)
#   JEV_MODEL       decision GGUF; skipped if missing   (default: $MODELS_DIR/JEV-35B-Q4_K_M.gguf)
#   CLIP_DIR        Chinese-CLIP dir for serve/clip_server.py (default: $REPO_ROOT/models/chinese-clip;
#                   needs python torch/transformers — skipped when the dir is missing)
#   KB_DIR          knowledge-base root                 (default: $REPO_ROOT/kb)
#   EXPERTS_DIR     expert bundles for hot autodiscovery (default: $REPO_ROOT/experts)
#   DEFAULT_KB      knowledge base active at start      (default: ecom-support)
#   EMB_PORT / CHAT_PORT / JEV_PORT / CLIP_PORT / CHAT_GW_PORT / DECIDE_GW_PORT
#                   ports                               (defaults: 8910 / 8902 / 8970 / 8915 / 5000 / 5500)
#   GATEWAY_HOST    bind address for the two gateways   (default: 127.0.0.1)
#   FORCE_CPU       1 = never touch a GPU               (default: 0)
#   SKIP_GPU_CHECK  1 = trust the cards, skip the probe (default: 0)
#   LOG_DIR         where server logs go                (default: /tmp/iluvatar-experts)
#
# GPU handling: before starting anything, each configured card is probed with
# bin/ivcard-probe (a real context creation; a wedged card hangs instead of failing).
# A card that does not PASS within 40s makes the whole stack fall back to CPU
# (CUDA_VISIBLE_DEVICES=99, an invalid device on CoreX — an EMPTY value would mean
# "all devices" there). API surface and ports are identical in both modes.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS_DIR="${MODELS_DIR:-$REPO_ROOT/models}"
KB_DIR="${KB_DIR:-$REPO_ROOT/kb}"
EXPERTS_DIR="${EXPERTS_DIR:-$REPO_ROOT/experts}"
DEFAULT_KB="${DEFAULT_KB:-ecom-support}"
EMB_MODEL="${EMB_MODEL:-$MODELS_DIR/bge-m3/bge-m3-Q5_K_M.gguf}"
CHAT_MODEL="${CHAT_MODEL:-$MODELS_DIR/chat/chat-Q4_K_M.gguf}"
JEV_MODEL="${JEV_MODEL:-$MODELS_DIR/JEV-35B-Q4_K_M.gguf}"
CLIP_DIR="${CLIP_DIR:-$MODELS_DIR/chinese-clip}"
EMB_PORT="${EMB_PORT:-8910}";  CHAT_PORT="${CHAT_PORT:-8902}"
JEV_PORT="${JEV_PORT:-8970}";  CLIP_PORT="${CLIP_PORT:-8915}"
CHAT_GW_PORT="${CHAT_GW_PORT:-5000}"; DECIDE_GW_PORT="${DECIDE_GW_PORT:-5500}"
GATEWAY_HOST="${GATEWAY_HOST:-127.0.0.1}"
LOG_DIR="${LOG_DIR:-/tmp/iluvatar-experts}"; mkdir -p "$LOG_DIR"

# ---- locate llama-server -----------------------------------------------------
if [ -n "${LLAMA_BIN:-}" ]; then SERVER="$LLAMA_BIN/llama-server"
elif command -v llama-server >/dev/null 2>&1; then SERVER="$(command -v llama-server)"
else echo "error: llama-server not found — set LLAMA_BIN=<llama.cpp build>/bin"; exit 1; fi

ready() { for _ in $(seq 1 240); do curl -sf -m 2 "http://127.0.0.1:$1/health" >/dev/null && return 0; sleep 5; done; return 1; }
start() { # start "<ENV assignments>" <logfile> <llama-server args...>
  local envs=$1 log=$2; shift 2
  eval "env $envs setsid nohup \"$SERVER\" $* >> $log 2>&1 < /dev/null &"
}

# ---- card health (probe = real context creation; ixsmi cannot see a wedged card) ----
PROBE="$REPO_ROOT/bin/ivcard-probe"
gpu_ok() {  # gpu_ok <card id>: PASS within 40s = usable; a hang means the card is wedged
  [ "${FORCE_CPU:-0}" = 1 ] && return 1
  [ "${SKIP_GPU_CHECK:-0}" = 1 ] && return 0
  [ -x "$PROBE" ] || return 0                    # no probe binary (non-CoreX box): assume OK
  CUDA_VISIBLE_DEVICES=$1 timeout 40 "$PROBE" 2>/dev/null | tail -1 | grep -q 'PASS$'
}
N_GL=$([ "${FORCE_CPU:-0}" = 1 ] && echo 0 || echo 99)
if gpu_ok 0 && gpu_ok 1; then
  EMB_DEV="CUDA_VISIBLE_DEVICES=0"; CHAT_DEV="CUDA_VISIBLE_DEVICES=1"; CLIP_DEV="CUDA_VISIBLE_DEVICES=1"; N_GL=99
  echo "[gpu] cards 0/1 healthy — embedder + CLIP on 0/1, chat model on 1"
else
  EMB_DEV="CUDA_VISIBLE_DEVICES=99"; CHAT_DEV="CUDA_VISIBLE_DEVICES=99"; CLIP_DEV="CUDA_VISIBLE_DEVICES=99"; N_GL=0
  echo "[cpu] GPU unavailable or wedged — running everything on CPU (same ports, same API, slower)"
fi

# ---- 1) embedder  :EMB_PORT --------------------------------------------------
if [ ! -f "$EMB_MODEL" ]; then echo "[skip] embedder: $EMB_MODEL missing"; else
  if ! curl -sf -m 2 "http://127.0.0.1:$EMB_PORT/health" >/dev/null; then
    start "$EMB_DEV" "$LOG_DIR/embedder.log" -m "$EMB_MODEL" \
      --embedding --pooling mean -c 8192 -ub 8192 -t 16 --port "$EMB_PORT" --host 127.0.0.1
  fi
  ready "$EMB_PORT" && echo "[ok] embedder :$EMB_PORT" || { echo "[fail] embedder:"; tail -3 "$LOG_DIR/embedder.log"; }
fi

# ---- 2) chat model :CHAT_PORT ------------------------------------------------
if [ ! -f "$CHAT_MODEL" ]; then echo "[skip] chat model: $CHAT_MODEL missing"; else
  if ! curl -sf -m 2 "http://127.0.0.1:$CHAT_PORT/health" >/dev/null; then
    start "$CHAT_DEV" "$LOG_DIR/chat.log" -m "$CHAT_MODEL" \
      -ngl "$N_GL" -t 64 -c 8192 --port "$CHAT_PORT" --host 127.0.0.1
  fi
  ready "$CHAT_PORT" && echo "[ok] chat model :$CHAT_PORT" || { echo "[fail] chat model:"; tail -3 "$LOG_DIR/chat.log"; }
fi

# ---- 3) JEV decision model :JEV_PORT (optional) ------------------------------
if [ ! -f "$JEV_MODEL" ]; then echo "[skip] JEV model: $JEV_MODEL missing (decision gateway disabled)"; JEV_OK=no
else
  if ! curl -sf -m 2 "http://127.0.0.1:$JEV_PORT/health" >/dev/null; then
    start "$EMB_DEV" "$LOG_DIR/jev.log" -m "$JEV_MODEL" \
      -ngl "$N_GL" -t 64 -c 4096 --port "$JEV_PORT" --host 127.0.0.1
  fi
  ready "$JEV_PORT" && { echo "[ok] JEV model :$JEV_PORT"; JEV_OK=yes; } || { echo "[fail] JEV model:"; tail -3 "$LOG_DIR/jev.log"; JEV_OK=no; }
fi

# ---- 3.5) CLIP image encoder :CLIP_PORT (optional, needs torch/transformers) --
if [ ! -d "$CLIP_DIR" ]; then
  echo "[skip] clip encoder: $CLIP_DIR missing (KB image indexing stays off)"
else
  if ! curl -sf -m 2 "http://127.0.0.1:$CLIP_PORT/health" >/dev/null; then
    (cd "$REPO_ROOT" && eval "env $CLIP_DEV setsid nohup python3 serve/clip_server.py \
      --clip \"$CLIP_DIR\" --port \"$CLIP_PORT\" >> $LOG_DIR/clip.log 2>&1 < /dev/null &")
    for _ in $(seq 1 60); do curl -sf -m 2 "http://127.0.0.1:$CLIP_PORT/health" >/dev/null && break; sleep 2; done
  fi
  curl -sf -m 2 "http://127.0.0.1:$CLIP_PORT/health" >/dev/null \
    && echo "[ok] clip encoder :$CLIP_PORT" \
    || echo "[skip] clip encoder did not come up (torch/transformers needed)"
fi

# ---- 4) gateways -------------------------------------------------------------
if ! curl -sf -m 2 "http://127.0.0.1:$CHAT_GW_PORT/v1/kbs" >/dev/null 2>&1; then
  (cd "$REPO_ROOT" && setsid nohup python3 tools/chat_kb_gateway.py \
    --upstream "http://127.0.0.1:$CHAT_PORT" --port "$CHAT_GW_PORT" --host "$GATEWAY_HOST" \
    --kb-dir "$KB_DIR" --kb "$DEFAULT_KB" --expert-dir "$EXPERTS_DIR" \
    --kb-embedder "llama:http://127.0.0.1:$EMB_PORT" \
    >> "$LOG_DIR/chat-gateway.log" 2>&1 < /dev/null &)
  sleep 2; echo "[ok] chat gateway :$CHAT_GW_PORT (default kb: $DEFAULT_KB, experts hot from $EXPERTS_DIR)"
fi
if [ "${JEV_OK:-no}" = yes ] && ! curl -sf -m 2 "http://127.0.0.1:$DECIDE_GW_PORT/kb/list" >/dev/null 2>&1; then
  (cd "$REPO_ROOT" && setsid nohup python3 tools/jev_decide.py \
    --model-dir "$MODELS_DIR/JEV-35B" --port "$JEV_PORT" --serve "$DECIDE_GW_PORT" \
    --kb-dir "$KB_DIR" --kb "$DEFAULT_KB" --kb-embedder "llama:http://127.0.0.1:$EMB_PORT" \
    >> "$LOG_DIR/jev-gateway.log" 2>&1 < /dev/null &)
  sleep 2; echo "[ok] decision gateway :$DECIDE_GW_PORT"
fi

echo "[kbs] $(curl -s "http://127.0.0.1:$CHAT_GW_PORT/v1/kbs" || echo '(gateway not answering yet)')"
echo "[next] chat:    curl http://127.0.0.1:$CHAT_GW_PORT/v1/chat/completions ..."
echo "[next] experts: curl http://127.0.0.1:$CHAT_GW_PORT/v1/experts"
