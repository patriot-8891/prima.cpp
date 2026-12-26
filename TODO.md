# TODO

Open follow-ups for the `research` branch (fork of
[OpenCPIL/prima.cpp](https://github.com/OpenCPIL/prima.cpp)). Agent
context/conventions live in `AGENTS.md`; user-facing fork summary in
`README.md` ("Fork notes").

## Model support backlog

See `docs/model-support.md` for the full arch matrix and the per-arch
porting checklist. Short version:

- [x] **gemma3** — ported with world>1 support (hybrid SWA pattern 6,
  QK-norm, post-norms, optional final softcap). Validated: synthetic GGUF
  world1 == `/usr/bin/llama-completion` reference; real `gemma-3-270m-it`
  Q4_K_M world1 == reference ("The capital of France is Paris."), world2-local
  (9,9 / 1,17 / 17,1), Vulkan world1/world2 (rank0 GPU + rank1 CPU),
  auto-scheduler (no `-lw`), world2-cross OK.
- [x] **qwen35** — DONE (2026-12-26, branch `qwen35`): ggml ops
  (`softplus`, `fill`, `set_rows`, `ggml_rope_multi`, `gated_delta_net_ext`,
  scalar CPU, PORTABLE-safe), `qwen35` pre-tokenizer + `\p{M}` support, hybrid
  dual KV cache (`kv_self`+`kv_recur`), state save/load (incl. multi-seq),
  real `Qwen3.5-0.8B` Q4_0 validated: world1 CPU == upstream reference
  (5/5 greedy prompts, tokenizer 7/7), Vulkan world1 == CPU, world2-local
  12,12/16,8/23,1/14,10/20,4 + world3/world4 synthetic == world1, chunked
  prefill, auto-scheduler, profiler (Q4_0 bucket fix), world2-cross (12,12)
  and world3-cross (8,8,8) with the real model on srv1 (portable SSE worker,
  greedy == world1), server checks (`scripts/smoke/qwen35-server.sh`: `-np 2`
  concurrent slots, prompt-cache reuse, `/slots`, SIGTERM exit 0; on the real
  model the chat template renders and answers correctly). **Real `Qwen3.5-2B`
  Q4_K_M** (2026-12-26): NextN/MTP block-load tolerance (`n_layer_nextn`
  split off the trunk at hparams load, draft tensors not loaded - MTP
  *execution* stays P2), world1 greedy == upstream on 3/4 prompts (1 flip
  at near-equal logits), PPL identical (1.4469 ± 0.03586, all 10 chunks
  byte-for-byte), world2-local (12,12 / 23,1) == world1. **`Qwen3.5-4B`
  and `Qwen3.5-9B` UD-Q4_K_XL** (2026-12-26, from /mnt/SLAVE/GGUF HDD):
  MTP skip on load (1 of 33), 4B world1 greedy first-line == upstream
  (2/3; full 24-token text diverges after ~4 tokens at a near-tie),
  4B world2-local (16,16, CPU-CPU) == world1, 9B world1 greedy:
  "The capital of France is" full 24 tokens byte-identical, second prompt
  flips at ~token 10 (cross-version kernel noise floor - no PPL runs per
  the new resource limits, numeric parity evidence stays at 0.8B/2B).
  Remaining tail:
  MTP execution, mrope-sections graphs (P2),
  vectorized GDN.
- [x] **state-hybrid flake (qwen35)** — FIXED (2026-12-26). Root cause was not
  the hybrid code itself: `llama_sbatch::n_tokens` / `n_embd`
  (`src/llama-batch.h`) had no default member initializers, while the state
  restore paths (`src/llama-state.cpp:485` whole-cache seq restore, `:858`
  hybrid `read_kv_cache_recur`) call `sbatch.reserve_ubatch()` before the first
  `from_batch()` ever ran - i.e. they read uninitialized memory and feed it
  into `std::vector::resize`, which intermittently threw
  `vector::_M_default_append` (observed once in `all.sh`,
  /tmp/smoke-final2.log). Upstream initializes these fields. Fix: zero-init
  the three POD members (`n_tokens`, `n_embd`, `logits_all`) in the struct.
  Verified: `tests/test-state-hybrid` 50/50 passes (was flaky before), full
  `SRV1_SSH all.sh` green. Fork-wide: this also affects the non-hybrid
  recurrent seq restore path - the fix covers both.
- [x] **qwen35moe** — DONE (2026-12-26, branch `qwen35moe`): shares the qwen35
  ops/loader/graph (`build_qwen35_impl(is_moe)`, `llm_load_qwen35_tensors
  (…, is_moe)`); MoE FFN = softmax routing with renormalized top-k weights
  (`expert_weights_scale` honored) + sigmoid-gated shared expert. Validated:
  synthetic fixture greedy == upstream `/usr/bin/llama-completion`
  (`scripts/smoke/qwen35moe.sh`, incl. fused/interval/tied fixture variants,
  wired into `all.sh`), world2 splits
  2,2/3,1/1,3 + world3 1,1,2 == world1, test-state-hybrid round-trip,
  profile-tool clean, auto-scheduler. Real-model validation impossible (smallest
  Qwen3.5-MoE is 35B-A3B); NextN/MTP tensors are not loaded yet (P2).
- [ ] **graph reuse stage 3 - short-burst warming.** llama-bench tg32 still
  reads low because the first ~200 decodes pay page-in of the 504 MB weights
  (probe: 41-50 ms -> 26 ms as pages get hot). Upstream effectively hides this
  (its runs happen after other tests warm the same file). Options: touch the
  weight buffers during llama_load_model_from_file (cheap: sequential read of
  the mmap range), or expose --warmup in llama-bench-style tools.
  Also: the reuse cache is single-entry by design - every rebuild reuses the
  same buf_compute_meta, so an LRU-2 for interleaved server slots would need
  separate metadata buffers (upstream keeps one graph too).
  Quantified benefit of reuse (warm, real 0.8B, tg512): 27.79 -> 24.29
  ms/token (+12.6%); remaining gap to upstream (42.6 t/s) is ~12% - the
  repack item above.
- [ ] **gemma4** (P1) — ported from upstream llama.cpp v1.2.0
  (`src/models/gemma4.cpp`): Stage1 (2026-12-26) arch + per-layer SWA/head/rope
  dims + shared-KV (`n_layer_kv_from_start`, `kv_source_impl`, `has_kv`/
  `kv_source`) + PLE hparams + SPM-style `gemma4` BPE tokenizer (`unicode_regex_split`
  `byte_encode` flag) — tokenizer == `/usr/bin/llama-tokenize` byte-for-byte.
  Stage2 (2026-12-26) `llm_load_gemma4_tensors` + `build_gemma4` world-1
  (PLE rebuilt per owned sub-graph; shared-KV reads source cache via
  `llm_build_kqv(il_kv)`); KV alloc skips shared layers. Validated on real
  E2B (35/20 shared) + E4B (42/18): greedy == upstream reference, deterministic,
  coherent; no qwen35/gemma3/qwen2.5 regressions. **Remaining**: world>1
  (shared-KV cross-rank + PLE transport; pin source+consumer to same rank),
  `scripts/gen_synthetic_gguf.py` fixture, MoE variant + fused QKV (not in
  E2B/E4B), state save/load, profiler/auto-scheduler.
- [ ] Longer tail (glm4, olmo2, exaone4, smollm3, mamba2, rwkv7, deepseek
  family, …) — see docs.

## Known defects (FIXME)

- [x] **`llama-server` segfault/abort on SIGTERM/SIGINT shutdown (world-1,
  all models)** — FIXED (2026-12-25, two bugs, both in the teardown path):
  1. `~server_context` called `common_speculative_free(slot.spec)` without a
     null check (`slot.spec` stays `nullptr` without `--model-draft`) —
     segfault (exit 139). Fixed in `common/speculative.cpp` (early return)
     and `examples/server/server.cpp:688`.
  2. `server_slot::batch_spec` was an uninitialized POD; it is only
     `llama_batch_init`-ed when a draft model is present, but freed
     unconditionally in `~server_context` → glibc "free(): invalid pointer"
     (exit 134) whenever the heap was warm. Fixed with `= {}` zero-init
     (`examples/server/server.cpp:150`).
  Verified: `llama-server` SIGINT/SIGTERM → exit 0 (tiny + 0.5B Vulkan build);
  ASan CPU build clean apart from known leaks. `llama-cli` SIGINT was already
  fine (exit 130 by design).
- [x] **Workers do not receive STOP on a *normal* (non-signal) master
  exit** — FIXED (2026-12-25). The master did send STOP from
  `llama_free_sockets`, but with `zmq::send_flags::dontwait` immediately
  after an asynchronous `connect()` — the send was silently dropped
  (EAGAIN), nondeterministically. Now the sender socket sets
  `ZMQ_SNDTIMEO = 5000` and STOP is sent blocking (both the master's
  initial STOP and the worker's forwarding). Also fixed the data race on
  `char * stop_signal` (written by the signal thread, read by the main
  loop) in `examples/main/main.cpp` and `examples/server/server.cpp`:
  the char* is now owned by the signal thread and the main loops read a
  `std::atomic<bool> stop_received`. And the ZMQ objects
  (`sock_context`/`send_socket`/`recv_socket`/`signal_socket`/
  `master_socket`) leaked since `llama_init_sockets()` are now deleted
  in `~llama_context` (last-rank aliasing of `master_socket` handled).
  Regression check: `scripts/smoke/tiny.sh` world-2-local fails if the
  worker does not self-exit within ~8 s after the master finished
  (5 s poll granularity). Validated 3/3 runs.
- [x] **`llama-simple` and the other `llama_load_model_from_file`-only
  examples are broken fork-wide** (pre-existing: `init_tokenizer` never
  called → GGML_ABORT) — FIXED (2026-12-25) by restoring the upstream
  semantics of the split public API: `llama_load_model_from_file` is now
  a full loader (alloc + `llama_model_load` + `llm_load_tensors`, with
  the world-1 layer window filled in before tensor loading), and
  `llama_new_context_with_model` again sets up the backends. The split
  shells remain exported as new public helpers `llama_model_alloc` /
  `llama_context_alloc` (used by `llama_init_from_gpt_params_impl`, which
  needs profiling between alloc and backend setup) and by the hf/url
  downloaders. Also fixed for the direct-API path: world-1 defaults for
  `cparams.worker_rank/n_worker` (distributed decode send/recv skipped)
  and null-safe `master_ip/next_node_ip` from
  `llama_context_default_params()`. Verified: `llama-simple`,
  `llama-tokenize`, `llama-bench` on the tiny model exit 0; greedy smoke
  output unchanged. Note: `llm_load_tensors` requires a valid
  `n_layer_window` — direct-API users with `--world > 1` must fill it in
  (same contract as `llama_init_from_gpt_params_impl`).

## Performance / numerics

- [x] **qwen35 decode perf - corrected measurement (2026-12-26).** The
  "24.5 vs 42.9 t/s (-40%)" story was a measurement artifact. Direct per-token
  timing probe (/tmp/tg-probe, same code path as llama-bench): with a cold
  page cache the first ~200 tokens run at 41-50 ms and decay to ~26 ms once the
  504 MB of weights are hot - so short-burst numbers (tg32) mostly measure
  page-cache warming, and llama_perf's t_eval_us additionally under-counts
  because llama_decode is async. Warm steady-state, back-to-back runs:
    tg256: fork 26.1-26.9 ms/token (37-38 t/s) vs upstream 23.6 ms (42.4 t/s)
    pp512: fork 258 t/s vs upstream 241 t/s (fork ahead)
  Residual decode gap is ~11%, consistent with upstream's CPU repack / plan
  cache - not a qwen35 bug, not bandwidth-bound below that. No further qwen35
  perf work scheduled; remaining perf ideas (fork-wide, optional):
    - warm the weights during llama_load_model (touch pages) so short
      generations do not pay the page-in in their first ~100 tokens;
    - port the upstream ggml-cpu x86 repack for Q4_0/Q8_0 (measured ~11%).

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

- [x] Cross-machine: strengthen the numeric evidence — qwen35 done
  (2026-12-26): real 0.8B - 5 prompts + 128-token greedy byte-identical to
  the upstream reference, PPL identical (1.5685 ± 0.06123), world2-cross
  (12,12) and world3-cross (8,8,8) on srv1 byte-identical to world1.
  Still open for qwen2.5-0.5b (the original one-prompt × 8-token evidence).
- [ ] Cross-machine **auto-scheduler** (profiler-driven `-lw`) is
  untested across machines — srv1's 2×1.04 GHz cores make profiling
  impractically slow; needs two comparable machines.
- [ ] Cross-machine with the **real 7B** (QRWKV6 5.3 GB) — srv1 has
  7.4 GiB RAM (borderline) and very slow cores; optional, only worth it
  with a stronger second node.
- [ ] Vulkan on **Intel iGPU** (ANV/hasvk, srv1) — untested; the portable
  srv1 build is CPU-only (no `vulkan-headers` on that box).

## Refactoring (branch `refactor-split`, from `research`)

Motivation: `src/llama.cpp` is 25.4k lines and is the critical path of a
parallel build (one TU: ~58 s; `ggml.c`: ~17 s), and all architectures are
intermixed with the fork's distributed code.

- [x] **Stage 1a — `src/llama-dist.{h,cpp}`**: layer-window mapping
  (`this_layer_is_mine`, `map_layer_to_local_id`, `map_layer_to_subgf_id`),
  `topohelper_to_messages`, `struct sync_meta` / `struct input_tensors` and
  the ZMQ send/recv of meta + tensors moved out of `src/llama.cpp`
  (−351 lines, logic byte-identical); `struct llama_ubatch` →
  `src/llama-ubatch.h`. Validated: Vulkan build (no new warnings), world-1
  GPU, world-2 localhost (`-lw "16,8"`, GPU+CPU), cross-machine world-2
  (host2 GPU ↔ srv1 CPU) and world-3 (`-lw "8,8,8"`), `llama-server`
  world-2 `/health` + `/completion` + `/v1/chat/completions` — greedy
  output still `The capital of France is Paris. It is the largest city in`;
  `PORTABLE=1` still emits 0 AVX instructions.
- [x] **Stage 1a.1 — split the header, add fast checks**:
  `src/llama-dist.h` now declares **only** the layer-window mapping (no
  ZeroMQ, no `ggml.h`), the protocol (`sync_meta`, `input_tensors`,
  `llama_send/recv_*`, `topohelper_to_messages`) moved to
  `src/llama-dist-wire.h`, so future model TUs can include the mapping
  without dragging `zmq.hpp` in. New `tests/test-layer-window` (world 1/2/3,
  asymmetric `-lw "4,12,8"`, second window cycle, empty window, cross-rank
  `-1` cases; it also documents that the window is a ring walked from
  rank 1). Smoke set committed under `scripts/smoke/`
  (`world1/world2-local/world2-cross/world3-cross/server/all` + README).
  `src/CMakeLists.txt` was broken in the fork (dangling duplicated file
  list after `add_library`) — fixed, `network-utils.cpp` added, `libzmq`
  found via pkg-config and linked, `common/` added to the include path
  (needed because the public `include/llama.h` includes `profiler.h`);
  `cmake --build --target llama` now produces `libllama.so` with
  `llama_init_sockets` / `llama_send_meta` and a `libzmq.so.5` dependency —
  still **no end-to-end distributed run through CMake** (Makefile remains
  the tested path).
- [x] **Stage 1b**: moved the socket lifecycle (`llama_init_sockets`,
  `llama_gather/send_device_info`, `llama_bcast_*`, `llama_rebuild_topo`,
  `llama_recv_layer_setup`, `llama_forward_messages`, `llama_free_sockets`,
  `llama_update_context_with_rankworld`, plus the `map_rank_to_port` /
  `try_connect` helpers) verbatim into `src/llama-dist.cpp` (471 lines, now
  ~800). No new declarations were needed - they are already in the public
  `include/llama.h`. `src/llama.cpp` 22138 → 21666. `zmq_addon.hpp` stays in
  `src/llama.cpp` for now: the decode path and the public `llama_send/recv_*`
  API use the sockets too. Validated: Vulkan build (same 4 pre-existing
  warnings, 2 of them simply moved to `llama-dist.cpp`),
  `tests/test-layer-window`, smoke `world1` / `world2-local` / `server`
  (greedy output unchanged), CPU-only `cmake --build --target llama`.
- [ ] **Stage 2.0**: private type headers — the enabler for 1b and 2.
  Following upstream's seams (`llama-hparams.h`, `llama-cparams.h`,
  `llama-batch.h`, `llama-kv-cache.h`, `llama-model.h`, `llama-context.h`,
  `llama-graph.h`). Progress:
  - [x] `src/llama-batch.h` — `llama_sbatch_seq` + `llama_sbatch` verbatim
    (−338 lines from `src/llama.cpp`, now ~25.1k). Validated: Vulkan build
    (same 4 pre-existing warnings, no new ones), `tests/test-layer-window`,
    smoke `world1` / `world2-local` / `server` — greedy output unchanged.
  - [x] `src/llama-hparams.h` — `llama_hparams` + `LLAMA_MAX_LAYERS` +
    `is_float_close`; `src/llama-cparams.h` — `llama_cparams` (fork fields
    `n_world`/`rank`/`n_worker`/`n_layer_window[32]` included).
    `src/llama.cpp` 25095 → 24827.
  - [x] `src/llama-kv-cache.h` — `llama_kv_cell` + `llama_kv_cache`.
    `src/llama.cpp` 24827 → 24760.
  - [x] `src/llama-arch.{h,cpp}` — `llm_arch` / `llm_kv` / `llm_tensor`,
    `LLM_KV`, `LLM_TN`, `llm_arch_from_string`, the three name tables and
    `format()` (inline in the header). `src/llama.cpp` 24760 → 23237;
    new TU costs 2.1 s. Note: `llama.o` is still ~57 s — the removed parts
    were mostly static data, the remaining bulk is `llm_build_context`
    (Stage 2 is what actually shortens the critical path).
  - [x] `src/llama-mmap.h` + `src/llama-model.h` + `src/llama-adapter.h` +
    `src/llama-context.h` — the file/mmap/mlock layer, `e_model`,
    `llama_layer`, `llama_control_vector`, `llama_model`, the LoRA structs and
    `llama_context`, all verbatim. `format()` moved to `src/llama-impl.h`
    (as upstream) and the duplicate in `llama-vocab.cpp` was dropped; the
    POSIX/Win32 includes went to `llama-mmap.h`; `llama-context.h` only
    forward-declares `zmq::context_t` / `zmq::socket_t` (members are pointers)
    so `zmq.hpp` stays out of the future model TUs. `src/llama.cpp`
    23237 → 22138. Validated as before (4 pre-existing warnings, test,
    `world1` / `world2-local` / `server`); `llama.o` 56.8 → 54.5 s.
    These four headers are what unblocked Stage 1b above; `src/llama.cpp`
    is at 21666 lines now, `llama.o` at ~53.5 s.

  - [ ] `src/llama-model-loader.h` — `llama_model_loader` (needs the
    declare-in-header / define-in-`.cpp` split, unlike the verbatim moves).
  Each header: verbatim move → `make -j24 GGML_VULKAN=1` →
  `tests/test-layer-window` → `scripts/smoke/{world1,world2-local,server}.sh`.
  Stage 2.0 is done: every type the model / graph layers need now has a
  private header (`llama-graph.h` was the last one, see Stage 2).

- [ ] **Stage 2**: split `src/llama.cpp` along upstream's seams:
  - [x] `src/llama-graph.{h,cpp}` — the whole `llm_build` section
    (typedef + 3 enums + 13 build helpers + `struct llm_build_context`,
    7978 lines) moved out of `src/llama.cpp`. The 68 inline methods were
    rewritten mechanically into declarations (header) + out-of-line
    definitions (`llama-graph.cpp`); a verification pass compared all 6890
    definition lines with the original text (0 differences besides the
    `llm_build_context::` qualifier and the two `= true` defaults that stay in
    the header). `llama_model_max_nodes` is no longer `static`.
    `src/llama.cpp` 21666 → 13686; `llama.o` 53.5 → 49.8 s, `llama-graph.o`
    7.8 s. Validated: Vulkan build (same 4 warnings, 1 relocated),
    `tests/test-layer-window`, smoke `world1` / `world2-local` / `server`.
    Note: the graph split alone barely helps the critical path - `llama.cpp`
    is slow mostly because of what is still in it (loader + quantize +
    context), not because of `llm_build`; `zmq_addon.hpp` costs only ~0.8 s.
  - [x] `src/models/<arch>.cpp` — the 7 live builders (LLaMA, Qwen 1/2/3,
    Qwen 2/3 MoE, RWKV6-Qwen2) each got their own TU, upstream-style names,
    only including `llama-graph.h`. The 40 builders `llama_build_graph` never
    dispatches to went to `src/models/unsupported.cpp` (kept for future ports,
    off the critical path). Makefile: `$(wildcard src/models/*.cpp)` + a
    `src/models/%.o` pattern rule; `src/CMakeLists.txt`: the 8 files listed.
    `src/llama-graph.cpp` 7905 → 1363 lines. Timings: llama-graph.o 2.5 s,
    models/unsupported.o 6.2 s, models/llama.o 1.6 s - but `src/llama.o` is
    still 54 s, i.e. the builders were never the reason the main TU is slow.
    Validated: Vulkan build (no new warnings), `tests/test-layer-window`,
    smoke `world1` / `world2-local` / `server`.
  - [ ] `llama-model.cpp` + `llama-model-loader.{h,cpp}` (loader +
    `llm_load_tensors`), `llama-context.cpp` (decode/set_inputs/graph_compute),
    `llama-quant.cpp`. This is what actually moves `src/llama.o` off ~54 s -
    the remaining code is template-heavy (`<regex>`, `std::map`, `sstream`)
    rather than large. Target: `src/llama.o` 50 s → ~15 s.
- [ ] **Stage 3**: split `ggml/src/ggml.c` (core vs ops vs per-family
  kernels) and add per-ISA TUs + runtime CPUID dispatch — this is also what
  makes the AVX2 FMA GLA item above implementable and turns `PORTABLE=1`
  into "SSE4.2 baseline + runtime AVX2".
- [ ] **Stage 4**: Makefile hygiene — the fork's Makefile lists objects and
  dependencies by hand; add `-MMD -MP` + `-include $(OBJ:.o=.d)` (or
  pattern rules) so new TUs are picked up automatically; the full CMake
  build now passes on a clean CPU tree (all targets, fork-fixes), but is
  still untested for `GGML_VULKAN=ON` and for end-to-end distributed runs
  — decide whether to maintain it or to delete the `src/CMakeLists.txt`
  claim of support.
- [x] **Public header leak**: `include/llama.h` no longer includes
  `common/profiler.h` (fixed in `9ed0268`): it forward-declares the opaque
  profiler structs (`device_info`, `startup_args`, `model_flops`,
  `model_params`, `model_bytes`, `llama_model_loader`) for C and C++ alike,
  and `llama.h` is the only PUBLIC_HEADER. `gpu_props` is fully out of the
  public API (upstream keeps `llama.h` self-contained) — nothing left here;
  the C-compatibility work (`test-c` compiles and links) landed together
  with the fix.

- [ ] Do not mix this branch with the STOP/segfault fixes above; merge to
  `research` only after the smoke set in AGENTS.md passes. On
  `fix/tech-debt` the FULL set passed (2026-12-25): world1, world2-local,
  server, and — after fixing the scripted `--next` ring addresses —
  `world2-cross` / `world3-cross` on srv1 (both ranks same build, new wire
  format), plus `tests/test-layer-window` / `test-c` / `test-arg-parser` /
  `test-public-api` (Makefile and CMake).
- [ ] Teardown topology messages can reach the next test's freshly bound
  sockets (`GGML_ASSERT(msgs.size()==1)` in `llama-dist.cpp` when a dying
  rank still sends while a new run binds the ring ports); `all.sh` now
  SIGKILLs all llama processes between tests. A defensive drain of
  unexpected multi-part messages at socket init in `llama-dist.cpp` would
  make standalone scripts robust too. Also: worker ranks ignore SIGTERM
  while parked in a blocking ZMQ recv (server.sh's old `kill` trap failed
  silently) — needs a signal-thread check.

## Fork survey — sibling forks of OpenCPIL/prima.cpp (2026-12-24)

All 27 forks surveyed (GitHub API + atom feeds); only 5 contain real work.
Everything harvested carries an `Inspired-by:` trailer in the commit and a
"Fork credits" entry in README.md.

### Taken

| Fork | Their commit | What we took | Our fix |
|---|---|---|---|
| feiiiiii5 | `e722782f` | CMake build restore (quantize options, `params.n_draft`, ...) | `1b269b1`, `2a58a7a` |
| berkkarahan | `48c6a57f` | idea: KV-size estimates with `ggml_row_size` + recurrent dims | `5f4eafc`, `f2fa266` |
| berkkarahan | `0972754c` | idea: catch model-load exceptions instead of `std::terminate` | `98bebd1` |
| berkkarahan | `aaee8b4d` | idea: `parse_special` in `/tokenize` | `331df3a` |
| mugenchakoshi | `ff9b7090` | idea: Halda read-terms (experiment, not enabled blindly) | TODO below |

Notes from restoring the CMake build (all pre-existing, fixed on
`fork-fixes`): `common/log.cpp` ships inside `libllama` (binaries linking
only against llama failed on `gpt_log_*`), the CMake build pins
`CMAKE_CXX_STANDARD 11` to match the Makefile (gcc >= 16 defaults to
gnu++20, where `u8"..."` no longer converts to `std::string`), and
`tests/test-arg-parser` was updated to the fork's argument surface
(`--draft` is valid for SERVER; the duplicate `-r` on `--rank` is gone).
The full CMake build (`cmake --build <dir>` — every target, including
llava) now completes on a clean tree.

### Left for later

- [x] **A6 — CMake export deps** (feiiiiii5 `e722782f`): done in
  `d3f824b` — `llama-config.cmake.in` exports `LLAMA_WITH_ZMQ` and resolves
  ZeroMQ (PkgConfig target or `find_library` fallback) for consumers;
  `llama.pc.in` carries `Libs.private: -lzmq -lpthread`.
- [x] **API restore pinned by a test** — `tests/test-public-api` (commit
  `45f5e6c`) locks the upstream entry points (`llama_load_model_from_file` +
  `llama_new_context_with_model`) to the split shells
  (`llama_model_alloc`/`llama_context_alloc`): both paths must produce
  identical logits. It also documents two ordering rules: the model
  `n_layer_window` must be set after `llama_model_load` / before
  `llm_load_tensors`, and the context window before `llama_context_alloc`.
- [ ] **B4 — FIM infill robustness** (`examples/server/server.cpp:2124-2155`):
  partially fixed in `e96e547` (local copy of `input_suffix`, `LLAMA_TOKEN_NULL`
  guards, `space_token` derived from the vocab); the non-FIM model now runs the
  infill path cleanly. **Still open:** the positive FIM path is unverified —
  needs a model with a FIM tokenizer (prefix-middle-suffix tokens); re-test
  `space_token` derivation and token splicing on it.
- [ ] **C1 — Halda read-terms** (mugenchakoshi `ff9b7090`): RAM/VRAM read
  terms of the latency model are commented out in `common/common.cpp`
  (:920, :946, :963, :980). Enable **only after measuring** — it changes the
  auto layer placement; re-run `scripts/smoke/all.sh` + world-2 auto.
- [x] **FLOPs metrics precision** (berkkarahan `eea62f4d`): done in
  `4002a52` — `cpu_props`/`gpu_props` FLOPs fields and the
  `device_*_flops` functions are `double`; also fixed the `device_info`
  wire serialization tail (15 fields written/read without advancing the
  pointer). Wire format changed: world members must run the same build.
- [ ] **zhpierre7-gif `42fc7fa3`** — TS SDK + Qwen3 support + `--log-file`
  prefix (`prima_<prefix>_<ts>.log`). Feature, not a bugfix.
- [ ] **wansongcc `464ef294`** — `scripts/convert_token_timing.py` (JSONL
  token timings → EdgeVisor report). Standalone, not a bugfix.
- [ ] **berkkarahan — own line (153 commits)**: Qwen3.5 hybrid, T5, DEEPSEEK2,
  HiGHS, Vulkan KV-quant, `prima-manifest.h`, `tools/profile_tool.cpp`,
  chat-runtime. Patches do not apply (different files/types), but revisit as
  an idea source when porting architectures.
- [ ] **`7b6d492c`** (const-qualifier in `llama_set_inputs`) — not applicable:
  `recurrent_state` does not exist in this tree.
- [ ] **21 forks — plain upstream mirrors** (README/logo churn only),
  verified via atom feeds.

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
