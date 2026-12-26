#!/usr/bin/env bash
# state save/load round-trip for the hybrid recurrent/attention model (qwen35):
# prompt is decoded, the seq/whole states are copied into fresh contexts and
# the greedy continuation must match the uninterrupted baseline.
#   ./scripts/smoke/qwen35-state.sh [path/to/model.gguf]
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL=${1:-${MODEL:-scripts/smoke/fixtures/test-qwen35.gguf}}
if [ ! -f "$MODEL" ]; then
    python3 scripts/gen_synthetic_gguf.py qwen35 "$MODEL" || exit 1
fi

make -s GGML_VULKAN=1 tests/test-state-hybrid -j8 > /dev/null

./tests/test-state-hybrid "$MODEL"

# the MoE hybrid must round-trip the same way (state code is arch-agnostic,
# but the layer modes / tensor shapes differ)
MOE=${MOE:-scripts/smoke/fixtures/test-qwen35moe.gguf}
if [ ! -f "$MOE" ]; then
    python3 scripts/gen_synthetic_gguf.py qwen35moe "$MOE" || exit 1
fi
./tests/test-state-hybrid "$MOE"
