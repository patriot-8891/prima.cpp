#!/usr/bin/env bash
# unit tests for the new ggml ops (softplus/fill/set_rows/rope_multi/gated_delta_net_ext)
set -euo pipefail
cd "$(dirname "$0")/../.."

make -s GGML_VULKAN=1 libggml.a -j8 > /dev/null

g++ -O2 -std=c++11 -fopenmp -I ggml/include tests/test-newops.cpp libggml.a -lm -lpthread -ldl -lvulkan -o /tmp/test-newops
/tmp/test-newops
