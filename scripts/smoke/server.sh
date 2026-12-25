#!/usr/bin/env bash
# llama-server, world 2 on localhost: rank 1 (CPU worker) + rank 0 (GPU master)
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-.}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
LW=${LW:-16,8}
NGL=${NGL:--ngl 16}
PORT=${PORT:-8082}
EXPECT=${EXPECT:-'Paris'}
LOGW=${LOGW:-/tmp/smoke-server-rank1.log}
LOGM=${LOGM:-/tmp/smoke-server-rank0.log}

pkill -f 'llama-server' 2>/dev/null || true
sleep 1

"$BIN/llama-server" -m "$MODEL" -c 256 --world 2 --rank 1 \
    --host 127.0.0.1 --port "$((PORT + 1))" -t 2 -lw "$LW" > "$LOGW" 2>&1 &
worker=$!
sleep 4

"$BIN/llama-server" -m "$MODEL" -c 256 --world 2 --rank 0 \
    --host 127.0.0.1 --port "$PORT" $NGL -lw "$LW" > "$LOGM" 2>&1 &
master=$!
trap 'pkill -9 -x llama-server 2>/dev/null || true' EXIT

ok=''
for _ in $(seq 1 30); do
    curl -s --max-time 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && { ok=1; break; }
    sleep 2
done
[ -n "$ok" ] || { echo "server: FAIL - not healthy (see $LOGM)"; tail -20 "$LOGM"; exit 1; }

out=$(curl -s --max-time 120 "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' \
    -d '{"prompt":"The capital of France is","n_predict":8,"temperature":0}')
echo "$out" | grep -qF "$EXPECT" || { echo "server: FAIL /completion -> $out"; exit 1; }

out=$(curl -s --max-time 120 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":8,"temperature":0}')
echo "$out" | grep -qF "$EXPECT" || { echo "server: FAIL /v1/chat/completions -> $out"; exit 1; }

echo "server: OK"
