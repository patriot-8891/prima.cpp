#!/usr/bin/env bash
# llama-server on the hybrid qwen35 model (world 1, synthetic fixture):
#   - two parallel slots (-np 2) decoding concurrently
#   - prompt-cache reuse: the same prompt twice must return identical output
#   - /slots endpoint
#   - SIGTERM teardown -> exit 0
#   ./scripts/smoke/qwen35-server.sh [path/to/model.gguf]
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-.}
MODEL=${1:-${MODEL:-scripts/smoke/fixtures/test-qwen35.gguf}}
PORT=${PORT:-8770}
LOG=${LOG:-/tmp/smoke-qwen35-server.log}
rc=0

if [ ! -f "$MODEL" ]; then
    python3 scripts/gen_synthetic_gguf.py qwen35 "$MODEL" || exit 1
fi

pkill -9 -x llama-server 2>/dev/null || true
sleep 1

"$BIN/llama-server" -m "$MODEL" -c 512 -np 2 --host 127.0.0.1 --port "$PORT" \
    -t 2 </dev/null > "$LOG" 2>&1 &
srv=$!

ok=''
for _ in $(seq 1 45); do
    curl -s --max-time 3 "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && { ok=1; break; }
    kill -0 $srv 2>/dev/null || { echo "qwen35-server: FAIL - server died (see $LOG)"; tail -20 "$LOG"; exit 1; }
    sleep 1
done
[ -n "$ok" ] || { echo "qwen35-server: FAIL - not healthy (see $LOG)"; tail -20 "$LOG"; pkill -9 -x llama-server 2>/dev/null; exit 1; }

get_completion() { # <prompt> -> content
    curl -s --max-time 180 "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' \
        -d "{\"prompt\":\"$1\",\"n_predict\":8,\"temperature\":0}" \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["content"])'
}

echo "=== two concurrent requests (2 slots) ==="
get_completion 'Hello' > /tmp/q35s-a.out 2>&1 &
pa=$!
get_completion 'The capital of France is' > /tmp/q35s-b.out 2>&1 &
pb=$!
wait $pa; ra=$?
wait $pb; rb=$?
a=$(cat /tmp/q35s-a.out 2>/dev/null | head -1)
b=$(cat /tmp/q35s-b.out 2>/dev/null | head -1)
if [ $ra -ne 0 ] || [ $rb -ne 0 ] || [ -z "$a" ] || [ -z "$b" ]; then
    echo "qwen35-server: FAIL concurrent completions (rc $ra/$rb, [$a] / [$b])"; rc=1
else
    echo "qwen35-server: concurrent slots OK ([$a] / [$b])"
fi

echo "=== prompt-cache reuse (same prompt twice) ==="
c1=$(get_completion 'Repeat after me')
c2=$(get_completion 'Repeat after me')
if [ -z "$c1" ] || [ "$c1" != "$c2" ]; then
    echo "qwen35-server: FAIL cache reuse ([$c1] != [$c2])"; rc=1
else
    echo "qwen35-server: cache reuse OK"
fi

echo "=== /slots ==="
slots=$(curl -s --max-time 10 "http://127.0.0.1:$PORT/slots")
echo "$slots" | grep -q '"id"' || { echo "qwen35-server: FAIL /slots -> $slots"; rc=1; }
[ $rc -eq 0 ] && echo "qwen35-server: /slots OK"

echo "=== SIGTERM teardown ==="
kill -TERM $srv 2>/dev/null; wait $srv 2>/dev/null; code=$?
if [ $code -ne 0 ]; then
    echo "qwen35-server: FAIL SIGTERM exit $code (see $LOG)"; tail -10 "$LOG"; rc=1
else
    echo "qwen35-server: SIGTERM exit 0 OK"
fi
pkill -9 -x llama-server 2>/dev/null || true

if [ $rc -eq 0 ]; then echo "qwen35-server: OK"; fi
exit $rc
