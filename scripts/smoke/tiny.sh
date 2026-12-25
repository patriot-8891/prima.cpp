#!/usr/bin/env bash
# tiny-model smoke: the same code paths as world1/world2-local/server, but on a
# synthetic 2-layer GGUF (scripts/smoke/fixtures/test-qwen2.gguf, ~230 KB,
# loads in ~60 ms). The model is generated on the fly if missing.
#   ./scripts/smoke/tiny.sh [path/to/model.gguf]
#   python3 scripts/gen_synthetic_gguf.py qwen2 scripts/smoke/fixtures/test-qwen2.gguf
# No output assertion (random weights -> garbage text); checks exit codes only:
#   - world 1 decode
#   - world 2 local (worker must exit on its own after the master is done)
#   - llama-server SIGINT teardown (regression: segfault on exit, was exit 139)
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-.}
MODEL=${1:-${MODEL:-scripts/smoke/fixtures/test-qwen2.gguf}}
LOGW=${LOGW:-/tmp/smoke-tiny-w.log}
LOGS=${LOGS:-/tmp/smoke-tiny-server.log}
rc=0

if [ ! -f "$MODEL" ]; then
    echo "tiny: model not found: $MODEL - generating"
    mkdir -p "$(dirname "$MODEL")"
    if ! python3 scripts/gen_synthetic_gguf.py qwen2 "$MODEL"; then
        echo "tiny: failed to generate the synthetic model (need python3 + numpy)"
        exit 1
    fi
fi

# wait for a marker line in a log file; args: file, pattern, timeout_s, label
wait_for() {
    local file=$1 pattern=$2 timeout=$3 label=$4 i
    for ((i = 0; i < timeout * 10; ++i)); do
        grep -q "$pattern" "$file" 2>/dev/null && return 0
        sleep 0.1
    done
    echo "tiny $label: timed out after ${timeout}s waiting for '$pattern' (see $file)"
    tail -5 "$file"
    return 1
}

echo "=== tiny public API contract ==="
"$BIN/tests/test-public-api" "$MODEL" </dev/null > "${LOGW}.api" 2>&1 \
    || { echo "tiny public-api: FAIL (see ${LOGW}.api)"; tail -5 "${LOGW}.api"; rc=1; }
[ "$rc" -eq 0 ] && echo "tiny public-api: OK"

echo "=== tiny world1 ==="
"$BIN/llama-cli" -m "$MODEL" -c 64 -n 4 --temp 0 -p 'Hi' --world 1 \
    </dev/null > "$LOGW" 2>&1 || { echo "tiny world1: FAIL (see $LOGW)"; tail -5 "$LOGW"; rc=1; } || true
[ "$rc" -eq 0 ] && echo "tiny world1: OK"

echo "=== tiny world2-local (-lw 1,1) ==="
"$BIN/llama-cli" -m "$MODEL" -c 64 --world 2 --rank 1 \
    --master 127.0.0.1 --next 127.0.0.1 -lw '1,1' -t 2 </dev/null > "$LOGW" 2>&1 &
worker=$!
# the worker prints the GGUF meta early (before it blocks in the layer-setup
# exchange); that is the signal that its process is up. The full setup only
# completes once the master below connects to it.
wait_for "$LOGW" "llm_load_print_meta" 30 world2-worker || { kill "$worker" 2>/dev/null; exit 1; }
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
wait_for "$LOGS" "server is listening" 30 server || { kill "$spid" 2>/dev/null; exit 1; }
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
