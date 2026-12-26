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
# thread budget: worker + master together must stay <= 12 cores (fork
# policy); validation default: 2 + 6 = 8
C=${C:-256}
N=${N:-8}
PROMPT=${PROMPT:-'The capital of France is'}
T1=${T1:-2}
T0=${T0:-6}
LOAD_WAIT=${LOAD_WAIT:-4}   # HDD models: bump so the worker can bind its ports

"$BIN/llama-cli" -m "$MODEL" -c "$C" --world 2 --rank 1 \
    --master 127.0.0.1 --next 127.0.0.1 -lw "$LW" -t "$T1" </dev/null > "$LOG1" 2>&1 &
worker=$!
sleep "$LOAD_WAIT"

set +e
timeout ${TIMEOUT:-180} "$BIN/llama-cli" -m "$MODEL" -c "$C" -n "$N" --temp 0 \
    -p "$PROMPT" --world 2 --rank 0 \
    --master 127.0.0.1 --next 127.0.0.1 -lw "$LW" $NGL -t "$T0" </dev/null > "$LOG0" 2>&1
rc=$?
set -e

sleep 2
kill "$worker" 2>/dev/null || true
wait "$worker" 2>/dev/null || true

[ "$rc" -eq 0 ] || { echo "world2-local: master exited $rc (see $LOG0)"; exit 1; }
grep -qF "$EXPECT" "$LOG0" || { echo "world2-local: FAIL (see $LOG0)"; tail -20 "$LOG0"; exit 1; }
echo "world2-local: OK"
