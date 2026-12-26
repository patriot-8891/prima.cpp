#!/usr/bin/env bash
# qwen35moe smoke: synthetic hybrid model (3 gated delta net layers + 1 full
# attention layer, MoE FFN with 4 routed experts / 2 used + a sigmoid-gated
# shared expert; scripts/smoke/fixtures/test-qwen35moe.gguf, generated on the
# fly if missing via scripts/gen_synthetic_gguf.py qwen35moe).
# Checks:
#   1. world1 CPU greedy tokens == the upstream llama.cpp reference build
#      (/usr/bin/llama-completion -no-cnv, if present) - this pins the MoE
#      routing / shared-expert math to upstream;
#   2. world2-local (-lw 2,2, GPU master + CPU worker) tokens == world1.
#   ./scripts/smoke/qwen35moe.sh [path/to/model.gguf]
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-.}
MODEL=${1:-${MODEL:-scripts/smoke/fixtures/test-qwen35moe.gguf}}
REF=${REF:-/usr/bin/llama-completion}
LOG1=${LOG1:-/tmp/smoke-qwen35moe-w1.log}
LOG2=${LOG2:-/tmp/smoke-qwen35moe-w2.log}
LOG2W=${LOG2W:-/tmp/smoke-qwen35moe-w2-worker.log}
rc=0

if [ ! -f "$MODEL" ]; then
    python3 scripts/gen_synthetic_gguf.py qwen35moe "$MODEL" || exit 1
fi

cleanup() {
    pkill -9 -x llama-cli 2>/dev/null || true
    sleep 1
}
cleanup

prompt='Hello'

echo "=== qwen35moe world1 (CPU) ==="
"$BIN/llama-cli" -m "$MODEL" -c 256 -n 16 --temp 0 -ngl 0 -p "$prompt" --world 1 \
    </dev/null > "$LOG1" 2>&1 || { echo "qwen35moe world1 CPU: FAIL (see $LOG1)"; tail -20 "$LOG1"; exit 1; }
grep -a -m1 '^Hello' "$LOG1" > "$LOG1.out" || { echo "qwen35moe world1 CPU: no output (see $LOG1)"; exit 1; }
expect=$(cat "$LOG1.out")
echo "qwen35moe world1 CPU: OK ($expect)"

if [ -x "$REF" ]; then
    timeout 120 "$REF" -m "$MODEL" -c 256 -n 16 --temp 0 -ngl 0 -p "$prompt" -no-cnv \
        </dev/null > "$LOG1.ref" 2>&1 || { echo "qwen35moe ref: FAIL (see $LOG1.ref)"; tail -5 "$LOG1.ref"; rc=1; }
    got=$(grep -a -m1 '^Hello' "$LOG1.ref" || true)
    if [ -n "$got" ] && [ "$got" != "$expect" ]; then
        echo "qwen35moe ref: MISMATCH: upstream [$got] != fork [$expect]"; rc=1
    elif [ -n "$got" ]; then
        echo "qwen35moe ref: OK (== upstream llama-completion)"
    fi
else
    echo "qwen35moe ref: SKIP ($REF not found)"
fi

# loader variants: fused qkvz/beta_alpha stores the same weights (concat of
# the base per-part draws) -> world1 tokens must match the base fixture;
# interval (8 layers, full_attention_interval only) and tied (no output) run
moe_variant() { # <gen-arch> <fixture> <mode: match|run>
    local vfixture="scripts/smoke/fixtures/$2.gguf"
    local vlog="$LOG1.$2"
    python3 scripts/gen_synthetic_gguf.py "$1" "$vfixture" || return 1
    "$BIN/llama-cli" -m "$vfixture" -c 256 -n 16 --temp 0 -ngl 0 -p "$prompt" --world 1 \
        </dev/null > "$vlog" 2>&1 || { echo "qwen35moe $2: FAIL (see $vlog)"; tail -20 "$vlog"; return 1; }
    grep -a -m1 '^Hello' "$vlog" > "$vlog.out" || { echo "qwen35moe $2: no output (see $vlog)"; return 1; }
    if [ "$3" == "match" ]; then
        if [ "$(cat "$vlog.out")" != "$expect" ]; then
            echo "qwen35moe $2: OUTPUT MISMATCH: expected [$expect], got [$(cat "$vlog.out")]"; return 1
        fi
        echo "qwen35moe $2: OK (tokens match base)"
    else
        echo "qwen35moe $2: OK"
    fi
}

moe_variant qwen35moe-fused    test-qwen35moe-fused    match || rc=1
moe_variant qwen35moe-interval test-qwen35moe-interval run   || rc=1
moe_variant qwen35moe-tied     test-qwen35moe-tied     run   || rc=1

echo "=== qwen35moe world2-local (-lw 2,2, GPU) ==="
"$BIN/llama-cli" -m "$MODEL" -c 256 --world 2 --rank 1 \
    --master 127.0.0.1 --next 127.0.0.1 -lw '2,2' -t 2 \
    --data-port 9510 --signal-port 10510 </dev/null > "$LOG2W" 2>&1 &
worker=$!
sleep 2
timeout 60 "$BIN/llama-cli" -m "$MODEL" -c 256 -n 16 --temp 0 -p "$prompt" --world 2 --rank 0 \
    --master 127.0.0.1 --next 127.0.0.1 -lw '2,2' -ngl 99 \
    --data-port 9510 --signal-port 10510 </dev/null > "$LOG2" 2>&1
mrc=$?
kill "$worker" 2>/dev/null; wait "$worker" 2>/dev/null
if [ "$mrc" -ne 0 ]; then
    echo "qwen35moe world2: master exited $mrc (see $LOG2)"; tail -10 "$LOG2"; rc=1
else
    grep -a -m1 '^Hello' "$LOG2" > "$LOG2.out" || { echo "qwen35moe world2: no output"; rc=1; }
    if [ -f "$LOG2.out" ] && [ "$(cat "$LOG2.out")" != "$expect" ]; then
        echo "qwen35moe world2: OUTPUT MISMATCH: expected [$expect], got [$(cat "$LOG2.out")]"; rc=1
    elif [ "$rc" -eq 0 ]; then
        echo "qwen35moe world2: OK (tokens match world1)"
    fi
fi

cleanup
exit "$rc"
