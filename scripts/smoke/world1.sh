#!/usr/bin/env bash
# world 1: single process, one device (GPU when Vulkan build + -ngl > 0)
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-.}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
NGL=${NGL:--ngl 8}                       # RX 550: -ngl 99 does not fit in VRAM
EXPECT=${EXPECT:-'The capital of France is Paris. It is the largest city in'}
LOG=${LOG:-/tmp/smoke-world1.log}

"$BIN/llama-cli" -m "$MODEL" -c 512 -n 16 --temp 0 \
    -p 'The capital of France is' --world 1 $NGL </dev/null > "$LOG" 2>&1

grep -qF "$EXPECT" "$LOG" || { echo "world1: FAIL (see $LOG)"; tail -20 "$LOG"; exit 1; }
echo "world1: OK"
