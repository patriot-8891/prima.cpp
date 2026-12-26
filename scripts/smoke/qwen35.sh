#!/usr/bin/env bash
# qwen35 smoke: synthetic hybrid model (3 gated delta net layers + 1 full
# attention layer, scripts/smoke/fixtures/test-qwen35.gguf, generated on the
# fly if missing via scripts/gen_synthetic_gguf.py qwen35). No output
# assertion (random weights -> garbage text); checks exit codes and that the
# distributed run (world 2, worker owns layers 0-1 = both GDN, master owns
# layers 2-3 incl. the attention layer) produces the same tokens as world 1.
#   ./scripts/smoke/qwen35.sh [path/to/model.gguf]
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-.}
MODEL=${1:-${MODEL:-scripts/smoke/fixtures/test-qwen35.gguf}}
LOG1=${LOG1:-/tmp/smoke-qwen35-w1.log}
LOG2=${LOG2:-/tmp/smoke-qwen35-w2.log}
LOG2W=${LOG2W:-/tmp/smoke-qwen35-w2-worker.log}
rc=0

if [ ! -f "$MODEL" ]; then
    python3 scripts/gen_synthetic_gguf.py qwen35 "$MODEL" || exit 1
fi

cleanup() {
    pkill -9 -x llama-cli 2>/dev/null || true
    sleep 1
}
cleanup

prompt='Hello'

echo "=== qwen35 world1 (CPU) ==="
"$BIN/llama-cli" -m "$MODEL" -c 256 -n 16 --temp 0 -ngl 0 -p "$prompt" --world 1 \
    </dev/null > "$LOG1" 2>&1 || { echo "qwen35 world1 CPU: FAIL (see $LOG1)"; tail -20 "$LOG1"; exit 1; }
grep -a -m1 '^Hello' "$LOG1" > "$LOG1.out" || { echo "qwen35 world1 CPU: no output (see $LOG1)"; exit 1; }
expect=$(cat "$LOG1.out")
echo "qwen35 world1 CPU: OK ($expect)"

# fixture variants exercise the loader's alternative branches; the fused one
# stores the same weights (separate rnd() calls concatenated) so its world1
# tokens must match the base fixture
variant_run() { # <gen-arch> <fixture-name> <mode: match|run>
    local vfixture="scripts/smoke/fixtures/$2.gguf"
    local vlog="$LOG1.$2"
    python3 scripts/gen_synthetic_gguf.py "$1" "$vfixture" || return 1
    "$BIN/llama-cli" -m "$vfixture" -c 256 -n 16 --temp 0 -ngl 0 -p "$prompt" --world 1 \
        </dev/null > "$vlog" 2>&1 || { echo "qwen35 $2 world1: FAIL (see $vlog)"; tail -20 "$vlog"; return 1; }
    grep -a -m1 '^Hello' "$vlog" > "$vlog.out" || { echo "qwen35 $2 world1: no output (see $vlog)"; return 1; }
    if [ "$3" == "match" ]; then
        if [ "$(cat "$vlog.out")" != "$expect" ]; then
            echo "qwen35 $2: OUTPUT MISMATCH: expected [$expect], got [$(cat "$vlog.out")]"; return 1
        fi
        echo "qwen35 $2: OK (tokens match base)"
    else
        echo "qwen35 $2: OK"
    fi
}

variant_run qwen35-fused   test-qwen35-fused   match   || rc=1
variant_run qwen35-mtpflags test-qwen35-mtpflags match   || rc=1
variant_run qwen35-interval test-qwen35-interval run    || rc=1
variant_run qwen35-tied    test-qwen35-tied    run     || rc=1


echo "=== qwen35 world2-local (-lw 2,2, GPU) ==="
"$BIN/llama-cli" -m "$MODEL" -c 256 --world 2 --rank 1 \
    --master 127.0.0.1 --next 127.0.0.1 -lw '2,2' -t 2 \
    --data-port 9500 --signal-port 10500 </dev/null > "$LOG2W" 2>&1 &
worker=$!
sleep 2
timeout 60 "$BIN/llama-cli" -m "$MODEL" -c 256 -n 16 --temp 0 -p "$prompt" --world 2 --rank 0 \
    --master 127.0.0.1 --next 127.0.0.1 -lw '2,2' -ngl 99 \
    --data-port 9500 --signal-port 10500 </dev/null > "$LOG2" 2>&1
mrc=$?
kill "$worker" 2>/dev/null; wait "$worker" 2>/dev/null
if [ "$mrc" -ne 0 ]; then
    echo "qwen35 world2: master exited $mrc (see $LOG2)"; tail -10 "$LOG2"; rc=1
else
    grep -a -m1 '^Hello' "$LOG2" > "$LOG2.out" || { echo "qwen35 world2: no output"; rc=1; }
    if [ -f "$LOG2.out" ] && [ "$(cat "$LOG2.out")" != "$expect" ]; then
        echo "qwen35 world2: OUTPUT MISMATCH: expected [$expect], got [$(cat "$LOG2.out")]"; rc=1
    elif [ "$rc" -eq 0 ]; then
        echo "qwen35 world2: OK (tokens match world1)"
    fi
fi

cleanup
exit "$rc"
