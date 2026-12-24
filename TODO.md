# TODO

Open follow-ups for the `research` branch (fork of
[OpenCPIL/prima.cpp](https://github.com/OpenCPIL/prima.cpp)). Agent
context/conventions live in `AGENTS.md`; user-facing fork summary in
`README.md` ("Fork notes").

## Known defects (FIXME)

- [ ] **`llama-server`/`llama-cli` segfault (exit 139) on SIGTERM/SIGINT
  shutdown** — pre-existing, fork-wide (all models/archs, world-1 too,
  even with zero requests served); requests themselves complete fine,
  the crash is in teardown. New evidence (2026-12-24, cross-machine):
  reproduced on srv1 with the **CPU-only portable build**, and on the
  worker it happens **after** `worker rank 1 exiting` — so it is not
  Vulkan- or host-specific. Suspects: destruction order of the ZMQ
  objects (`sock_context` vs sockets), the signal thread still polling
  after the main loop exits, `llama_free_sockets` teardown.
  Next step: GDB backtrace during teardown (`gdb --args ./llama-cli ...`,
  SIGINT, `continue`, `bt`).
- [ ] **Workers do not receive STOP on a *normal* (non-signal) master
  exit** — observed in llama-cli world-2/world-3 tests: master exited 0,
  workers kept polling (only their own timeout/watchdog ended them);
  the SIGINT path does deliver STOP (server test: worker exits within
  seconds). Recommendation: send STOP from the master's normal shutdown
  path (e.g. inside `llama_free_sockets` before tearing the sockets
  down), and add a regression check: master exits normally → worker
  exits without relying on an external timeout.
- [ ] **`llama-simple` is broken fork-wide** (pre-existing:
  `init_tokenizer` never called → GGML_ABORT). Fix or drop the binary.

## Performance / numerics

- [ ] **AVX2/AVX512 FMA + multi-threaded GLA** (`ggml_gated_linear_attn`).
  The fork's `ggml_compute_forward_gated_linear_attn_f32`
  (ggml/src/ggml.c) is a scalar single-threaded port (identical math to
  upstream's scalar fallback). Upstream v1.2.0 has a vectorized FMA +
  multi-threaded version in `ggml/src/ggml-cpu/ops.cpp`
  (`ggml_compute_forward_gla_f32`). Porting it would speed up
  rwkv6qwen2/qrwkv on CPU and reduce the cross-version numeric noise
  (FMA = single rounding vs mul+add). Not a correctness issue: the
  fork's graph/math matches upstream. Note: `PORTABLE=1` (x86-64-v2)
  builds must keep a runtime-safe fallback for SSE-only machines.

## Validation / hardening — open

- [ ] Cross-machine: strengthen the numeric evidence — currently one
  prompt × 8 greedy tokens (byte-identical across 4 configs); extend to
  3–5 prompts and/or a short PPL run (world-2 vs world-1) on qwen2.5-0.5b.
- [ ] Cross-machine **auto-scheduler** (profiler-driven `-lw`) is
  untested across machines — srv1's 2×1.04 GHz cores make profiling
  impractically slow; needs two comparable machines.
- [ ] Cross-machine with the **real 7B** (QRWKV6 5.3 GB) — srv1 has
  7.4 GiB RAM (borderline) and very slow cores; optional, only worth it
  with a stronger second node.
- [ ] Vulkan on **Intel iGPU** (ANV/hasvk, srv1) — untested; the portable
  srv1 build is CPU-only (no `vulkan-headers` on that box).

## Done (validated / fixed)

- [x] `examples/server/server.cpp` worker loop: exit after 600
  consecutive failed empty-batch decodes (SIGKILL-master case);
  `llama_free_sockets` polls with a 5 s timeout and returns "TIMEOUT"
  instead of a fake STOP; `main.cpp` signal thread re-polls. Verified:
  SIGINT → immediate STOP exit; `kill -9` → self-termination.
- [x] Real-model validation of rwkv6qwen2 (`recursal/QRWKV6-7B-Instruct`
  Q4_K_M): world-1 (`-ngl 8`), world-2 manual (`-lw "14,14"`), world-2
  auto (layers split 14/14, end-to-end), server world-1/world-2
  (`/completion` + `/v1/chat/completions`). PPL fork vs upstream:
  15.70 vs 15.13 (+3.7%, kernel noise amplified by the recurrent state);
  fork GPU == fork CPU bit-exact; greedy 2/3 prompts byte-identical.
- [x] **Cross-machine world-2/world-3** (host2 ↔ srv1.net.lan,
  2026-12-24): manual `-lw "16,8"` on real qwen2.5-0.5b with a
  heterogeneous split (16 layers host2-RX550-GPU + 8 layers
  srv1-Celeron-CPU) and world-3 `-lw "8,8,8"` (first run of the
  middle-rank `master_socket` path); greedy output byte-identical
  across world-1-GPU / world-1-CPU / world-2 / world-3;
  `llama-server` world-2 over the network: `/completion` +
  `/v1/chat/completions` OK, SIGINT master → worker STOP OK; srv1
  passive cooling stayed at ~71 °C.
- [x] `make PORTABLE=1` (x86-64-v2, SSE4.2 baseline) for pre-AVX2 hosts
  — the Makefile path has no per-ISA fat objects, so `-march` decides
  the ISA of the whole binary; portable binary verified to contain
  0 AVX instructions and runs on the Celeron N3000.
- [x] AGENTS.md: cross-version numeric noise floor, the real
  rwkv6qwen2 test model, the `-ngl 8` limit on RX 550, and the
  `-no-cnv` requirement for upstream `llama-completion`.
