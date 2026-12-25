#!/usr/bin/env bash
# world 2, manual -lw, both ranks on this machine:
#   rank 1 = CPU (no -ngl), rank 0 = the GPU/master
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-.}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
LW=${LW:-16,8}
NGL=${NGL:--ngl 16}
EXPECT=${EXPECT:-'The capital of France is Paris. It is the largest city in'}
LOG1=${LOG1:-/tmp/smoke-world2-rank1.log}
LOG0=${LOG0:-/tmp/smoke-world2-rank0.log}

"$BIN/llama-cli" -m "$MODEL" -c 256 --world 2 --rank 1 \
    --master 127.0.0.1 --next 127.0.0.1 -lw "$LW" -t 2 </dev/null > "$LOG1" 2>&1 &
worker=$!
sleep 4

set +e
timeout 180 "$BIN/llama-cli" -m "$MODEL" -c 256 -n 8 --temp 0 \
    -p 'The capital of France is' --world 2 --rank 0 \
    --master 127.0.0.1 --next 127.0.0.1 -lw "$LW" $NGL </dev/null > "$LOG0" 2>&1
rc=$?
set -e

sleep 2
kill "$worker" 2>/dev/null || true
wait "$worker" 2>/dev/null || true

[ "$rc" -eq 0 ] || { echo "world2-local: master exited $rc (see $LOG0)"; exit 1; }
grep -qF "$EXPECT" "$LOG0" || { echo "world2-local: FAIL (see $LOG0)"; tail -20 "$LOG0"; exit 1; }
echo "world2-local: OK"
