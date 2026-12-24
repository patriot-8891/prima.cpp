# TODO

Open follow-ups for the Vulkan fork (not blocking current validation).

## Performance / numerics

- [ ] **AVX2/AVX512 FMA + multi-threaded GLA** (`ggml_gated_linear_attn`).
  The fork's `ggml_compute_forward_gated_linear_attn_f32` (ggml/src/ggml.c)
  is a scalar single-threaded port (identical math to upstream's scalar
  fallback). Upstream v1.2.0 has a vectorized FMA + multi-threaded version
  in `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_gla_f32`).
  Porting it would speed up rwkv6qwen2/qrwkv on CPU and reduce the
  cross-version numeric noise (FMA = single rounding vs mul+add).
  Not a correctness issue: the fork's graph/math matches upstream.

## Validation / hardening

- [x] `examples/server/server.cpp`: the worker loop ignores the
  `llama_decode` return value — if the master dies without STOP
  (SIGKILL), the worker spins forever. **Fixed**: exit after 600
  consecutive failed empty-batch decodes (a single failure is a benign
  recv timeout while the master processes a long prompt);
  `llama_free_sockets` now polls with a 5 s timeout and returns
  "TIMEOUT" instead of blocking forever; `main.cpp`'s signal thread
  re-polls too. Verified: SIGINT → immediate STOP exit; `kill -9` →
  self-termination after the streak.
- [x] Real-model validation of rwkv6qwen2 (`recursal/QRWKV6-7B-Instruct`
  Q4_K_M): world-1 (`-ngl 8`), world-2 manual (`-lw "14,14"`, both ranks
  via `-ngl 8`), world-2 auto (profiler OK, layers actually split 14/14,
  end-to-end generation), server world-1 (`/completion` +
  `/v1/chat/completions`) and world-2 manual. PPL fork vs upstream:
  15.70 vs 15.13 (+3.7%, kernel noise amplified by the recurrent state);
  fork GPU == fork CPU bit-exact; greedy 2/3 prompts byte-identical.
- [ ] `llama-server`/`llama-cli` **segfault (exit 139) on SIGTERM/SIGINT
  shutdown** — pre-existing, fork-wide (all models and archs, world-1
  too, even with zero requests served). Requests themselves work fine;
  the crash is in teardown. Not investigated yet (needs Plan mode).
- [ ] `llama-simple` is broken fork-wide (pre-existing: `init_tokenizer`
  never called → GGML_ABORT). Fix or drop the binary.
- [x] AGENTS.md: document the cross-version numeric noise floor
  (quantized kernels differ between the fork's Nov-2024 ggml and
  upstream v1.2.0; recurrent state amplifies it: PPL +3.7%), the real
  rwkv6qwen2 test model, the `-ngl 8` limit on RX 550, and the
  `-no-cnv` requirement for upstream `llama-completion`.
