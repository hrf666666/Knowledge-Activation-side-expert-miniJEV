#!/usr/bin/env bash
# demo_lexical.sh — zero-dependency smoke demo of the hot-pluggable expert stack.
#
# No model, no GPU, no download: the gateway runs with the built-in LexicalEmbedder,
# so KB load/swap/search and expert hot-mounting all work on a fresh clone with only
# numpy installed. (Chat needs a real upstream model — out of scope here; the gateway
# is pointed at an unreachable upstream and only KB/expert endpoints are exercised.)
#
#   bash examples/demo_lexical.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"                                            # bundle sources are repo-relative
PYTHON="${PYTHON:-python3}"                           # must be a python3 with numpy
PORT="${DEMO_PORT:-8961}"
GW="http://127.0.0.1:$PORT"
LOG="$(mktemp /tmp/iluvatar-demo-gateway.XXXXXX.log)"
GW_PID=""

cleanup() {
  if [ -n "$GW_PID" ]; then
    echo "== 6/6 清理: 停掉网关 (pid $GW_PID, 日志 $LOG) =="
    kill "$GW_PID" 2>/dev/null || true
    wait "$GW_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "== 1/6 启动网关(lexical 嵌入: 零模型零 GPU; 上游指向不存在的端口, 本 demo 不聊天) =="
"$PYTHON" tools/chat_kb_gateway.py \
  --upstream "http://127.0.0.1:9" --port "$PORT" --host 127.0.0.1 \
  --kb-dir "$ROOT/kb" --kb ecom-support --expert-dir "$ROOT/experts" > "$LOG" 2>&1 &
GW_PID=$!
for _ in $(seq 1 60); do curl -sf "$GW/v1/kbs" >/dev/null 2>&1 && break; sleep 0.5; done
curl -sf "$GW/v1/kbs" >/dev/null || { echo "gateway did not come up; log tail:"; tail -5 "$LOG"; exit 1; }
echo "   gateway pid $GW_PID on $GW"

echo "== 2/6 GET /v1/kbs — 已加载的知识库与当前激活集 =="
curl -s "$GW/v1/kbs" | python3 -m json.tool

echo "== 3/6 热加载 banking 并热切换激活集 POST /v1/kbs + /v1/kbs/swap (不停服) =="
curl -s "$GW/v1/kbs" -X POST -H 'Content-Type: application/json' \
  -d '{"name": "banking", "source": "banking"}' | python3 -c 'import json,sys; d=json.load(sys.stdin); print("   loaded:", d["name"], "chunks:", d["chunks"])'
curl -s "$GW/v1/kbs/swap" -X POST -H 'Content-Type: application/json' \
  -d '{"active": ["banking"]}' | python3 -c 'import json,sys; print("   active now:", json.load(sys.stdin)["active"])'

echo "== 4/6 一次检索 POST /v1/kbs/banking/search (lexical 余弦 Top-2) =="
curl -s "$GW/v1/kbs/banking/search" -X POST -H 'Content-Type: application/json' \
  -d '{"query": "银行卡被冻结了怎么办", "top_k": 2}' \
  | "$PYTHON" -c "import json,sys
for h in json.load(sys.stdin)['hits']:
    print('   [%.3f] %s: %s...' % (h['score'], h['source'], h['text'][:40]))"

echo "== 5/6 GET /v1/experts — expert_factory 产物目录热发现并自动挂载 =="
curl -s "$GW/v1/experts" | python3 -m json.tool

echo "   (done — the EXIT trap below stops the gateway and removes the log)"
