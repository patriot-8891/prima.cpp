#!/usr/bin/env bash
# tiny-model smoke: the same code paths as world1/world2-local/server, but on a
# synthetic 2-layer GGUF (../test-qwen2.gguf, ~230 KB, loads in ~60 ms).
#   ./scripts/smoke/tiny.sh [path/to/model.gguf]
# Generate the model with:  python3 scripts/gen_synthetic_gguf.py qwen2 <out.gguf>
# No output assertion (random weights -> garbage text); checks exit codes only:
#   - world 1 decode
#   - world 2 local (worker must exit on its own after the master is done)
#   - llama-server SIGINT teardown (regression: segfault on exit, was exit 139)
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-.}
MODEL=${1:-${MODEL:-../test-qwen2.gguf}}
LOGW=${LOGW:-/tmp/smoke-tiny-w.log}
LOGS=${LOGS:-/tmp/smoke-tiny-server.log}
rc=0

if [ ! -f "$MODEL" ]; then
    echo "tiny: model not found: $MODEL (generate with scripts/gen_synthetic_gguf.py)"
    exit 1
fi

echo "=== tiny world1 ==="
"$BIN/llama-cli" -m "$MODEL" -c 64 -n 4 --temp 0 -p 'Hi' --world 1 \
    </dev/null > "$LOGW" 2>&1 || { echo "tiny world1: FAIL (see $LOGW)"; tail -5 "$LOGW"; rc=1; } || true
[ "$rc" -eq 0 ] && echo "tiny world1: OK"

echo "=== tiny world2-local (-lw 1,1) ==="
"$BIN/llama-cli" -m "$MODEL" -c 64 --world 2 --rank 1 \
    --master 127.0.0.1 --next 127.0.0.1 -lw '1,1' -t 2 </dev/null > "$LOGW" 2>&1 &
worker=$!
sleep 2
timeout 60 "$BIN/llama-cli" -m "$MODEL" -c 64 -n 4 --temp 0 -p 'Hi' --world 2 --rank 0 \
    --master 127.0.0.1 --next 127.0.0.1 -lw '1,1' </dev/null > "${LOGW}.0" 2>&1
mrc=$?
# STOP delivery has up to a 5 s poll granularity on the worker side
worker_alive=no
for i in 1 2 3 4 5 6 7 8; do
    sleep 1
    if ! kill -0 "$worker" 2>/dev/null; then
        worker_alive=exited
        break
    fi
done
[ "$worker_alive" = exited ] || worker_alive=yes
kill "$worker" 2>/dev/null; wait "$worker" 2>/dev/null
if [ "$mrc" -ne 0 ]; then
    echo "tiny world2: master exited $mrc (see ${LOGW}.0)"; tail -5 "${LOGW}.0"; rc=1
elif [ "$worker_alive" = yes ]; then
    echo "tiny world2: FAIL - worker did not exit after the master finished"
    rc=1
else
    echo "tiny world2-local: OK"
fi

echo "=== tiny server SIGINT ==="
"$BIN/llama-server" -m "$MODEL" -c 64 --port 18092 > "$LOGS" 2>&1 &
spid=$!
sleep 2
kill -INT "$spid" 2>/dev/null
set +e
wait "$spid" 2>/dev/null
src=$?
set -e
if [ "$src" -ne 0 ]; then
    echo "tiny server: SIGINT exit $src (expected 0; 139 = teardown segfault) (see $LOGS)"
    tail -5 "$LOGS"
    rc=1
else
    echo "tiny server SIGINT: OK"
fi

exit "$rc"
