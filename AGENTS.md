# AGENTS.md

Guidance for AI coding agents working on this fork of prima.cpp.

## Project

prima.cpp is a distributed implementation of llama.cpp (layer-window
pipelining across devices). This fork adds, on top of upstream:
- **experimental Vulkan GPU support** (AMD/Intel via RADV/ANV): backend
  registration, profiler metrics (FLOPs/VRAM bandwidth), auto-scheduling
  and distributed mode with Vulkan devices;
- **windowed (distributed) support for more architectures**: Qwen (v1),
  Qwen2MoE, Qwen3 / Qwen3MoE, RWKV6-Qwen2 (`rwkv6qwen2`, incl. the real
  QRWKV6-7B model);
- **profiler / auto-scheduler support for recurrent architectures**
  (flops model, KV-less memory accounting, memcpy-bench skip);
- **worker-loop robustness** (SIGKILL-master self-exit, STOP-timeout
  polling, signal-thread re-polling in `server.cpp`/`main.cpp`);
- **`make PORTABLE=1`** (x86-64-v2) builds for pre-AVX2 hosts;
- **cross-machine validation** (two physical machines, world-2/world-3
  manual mode, `llama-server` over the network).
Upstream: https://github.com/OpenCPIL/prima.cpp —
this is a personal fork; do **not** open PRs to upstream.

## Code layout

- Distributed code lives outside `src/llama.cpp` (branch `refactor-split`):
  - `src/llama-dist.h` — layer-window mapping only (`this_layer_is_mine`,
    `map_layer_to_local_id`, `map_layer_to_subgf_id`). It pulls in nothing but
    `llama.h` + `<cstdint>`, so any future `src/models/*.cpp` TU can use it
    without touching ZeroMQ.
  - `src/llama-dist-wire.h` — the wire protocol: `struct sync_meta`,
    `struct input_tensors`, `topohelper_to_messages`, `llama_send/recv_meta`,
    `llama_send/recv_tensors` (includes `zmq.hpp`).
  - `src/llama-dist.cpp` — the implementation of both of the above plus the
    **socket lifecycle** (`llama_init_sockets`, `llama_gather/send_device_info`,
    `llama_bcast_startup_args`, `llama_bcast_layer_setup`, `llama_rebuild_topo`,
    `llama_recv_layer_setup`, `llama_forward_messages`, `llama_free_sockets`,
    `llama_update_context_with_rankworld`, and the `map_rank_to_port` /
    `try_connect` helpers). These are declared in the public `include/llama.h`,
    so no extra header is needed for them; ~470 lines moved out of
    `src/llama.cpp` in Stage 1b.
  - `src/llama-ubatch.h` — `struct llama_ubatch`.
  - `src/llama-batch.h` — `struct llama_sbatch_seq` / `struct llama_sbatch`
    (sequence-length-aware batch splitting), header-only.
  - `src/llama-hparams.h` — `llama_hparams` (+ `LLAMA_MAX_LAYERS`, which lives
    here as in upstream, and `is_float_close`).
  - `src/llama-cparams.h` — `llama_cparams`, including the fork's
    `n_world` / `rank` / `n_worker` / `n_layer_window[32]` fields.
  - `src/llama-kv-cache.h` — `llama_kv_cell` + `llama_kv_cache` (ring buffer
    of KV cells, `k_l` / `v_l` per layer).
  - `src/llama-mmap.h` — the platform file/mmap/mlock layer (`no_init`,
    `llama_file`, `llama_mmap`, `llama_mlock` + the `llama_files` /
    `llama_mmaps` / `llama_mlocks` aliases) and the POSIX/Win32 includes they
    need. Header-only.
  - `src/llama-model.h` — `enum e_model`, `llama_layer`,
    `llama_control_vector`, `llama_model`. Header-only; `llama_lora_adapter`
    is only forward-declared here.
  - `src/llama-adapter.h` — `llama_lora_weight` + `llama_lora_adapter`
    (includes `llama-model.h`, because their inline ctor/dtor touch
    `model.lora_adapters`).
  - `src/llama-context.h` — `struct llama_context`, including the ZeroMQ
    members. Those are held by pointer, so the header only forward-declares
    `zmq::context_t` / `zmq::socket_t` and `zmq.hpp` stays out of every TU
    that includes it.
  - `src/llama-graph.{h,cpp}` — the `llm_build` layer: `llm_build_cb`, the
    `llm_ffn_* / llm_norm_type` enums, the shared build helpers
    (`llm_build_inp_embd`, `llm_build_kv_store`, `llm_build_lora_mm[_id]`,
    `llm_build_norm`, `llm_build_ffn`, `llm_build_moe_ffn`, `llm_build_kqv`,
    `llm_build_kv`, `llm_build_copy_mask_state`, `llm_build_mamba`,
    `llm_build_rwkv6_time_mix`, `llm_build_rwkv6_channel_mix`) and
    `struct llm_build_context`. Declarations live in the header, the bodies in
    the `.cpp` (the `build_*` methods are plain out-of-line definitions, which
    is what allows moving the per-architecture ones to `src/models/*.cpp`).
    `llama_model_max_nodes` lost its `static` and is declared in
    `llama-model.h` because both layers need it.
  - `src/models/*.cpp` — one TU per architecture, upstream-style (named after
    the arch: `llama.cpp`, `qwen.cpp`, `qwen2.cpp`, `qwen3.cpp`,
    `qwen2moe.cpp`, `qwen3moe.cpp`, `rwkv6qwen2.cpp`). Each only includes
    `llama-graph.h`. `src/models/unsupported.cpp` holds the 40 builders that
    `llama_build_graph` never dispatches to - kept so that porting an
    architecture from upstream is a file move plus one `case`. The Makefile
    picks the directory up with `$(wildcard src/models/*.cpp)` and a
    `src/models/%.o` pattern rule, so adding a file needs no Makefile edit.
  - `src/llama-arch.{h,cpp}` — `llm_arch`, `llm_kv`, `llm_tensor`, `LLM_KV`,
    `LLM_TN`, `llm_arch_from_string` and the three name tables
    (`LLM_ARCH_NAMES`, `LLM_KV_NAMES`, `LLM_TENSOR_NAMES` — the last one is
    ~1000 lines of static data).
  - `format()` lives in `src/llama-impl.h` (as upstream), so that the file and
    model headers can use it without pulling in `llama-arch.h`; the private
    duplicate in `llama-vocab.cpp` is gone.
  - `src/network-utils.{h,cpp}` — the fork's socket/device helpers.
- The layer window is a **ring that starts at rank 1**: ranks are walked in the
  order `1, 2, …, n_world-1, 0`, so `-lw "16,8"` gives layers **0..7 to rank 1**
  and layers 8..23 (the tail, incl. the output layer) to the master rank 0.
  `tests/test-layer-window` pins this down.
- The **socket lifecycle** is out of `src/llama.cpp` (Stage 1b, see
  `src/llama-dist.cpp` above). `src/llama.cpp` (~13.7k lines) still keeps the
  remaining ZeroMQ callers - one branch in `llama_decode_internal` and the
  `llama_send_kv_cache_*` API - so `#include "zmq_addon.hpp"` stays there for
  now (it is cheap: parsing it costs ~0.8 s, so it is not what makes
  `llama.o` slow).
- `struct llm_build_context` now lives in `src/llama-graph.{h,cpp}`; the
  `llama_model_loader` / `llm_load_tensors` (~2k lines, 51-case switch) and
  the quantize + save code are the remaining monoliths inside `src/llama.cpp`.
  Only 7 architectures are reachable from `llama_build_graph`
  (the rest die on a `GGML_ASSERT`), so ~80% of the builders is dead code.
  Plan: live builders → `src/models/{arch}.cpp`, dead ones →
  `src/models/unsupported.cpp` (off the critical path). A single
  `make src/llama.o` costs ~50 s on host2 (vs ~17 s for `ggml.c`), i.e. it is
  still the critical path of any parallel build; `src/llama-graph.cpp` costs
  ~8 s and `src/llama-dist.cpp` ~5 s.

## Branches & workflow

- `main` — read-only mirror of upstream; never commit to it
  (fast-forward from `upstream/main`).
- `research` — the fork's integration branch with the current validated
  progress (renamed from `vulkan` 2026-12-24: the branch now covers much
  more than Vulkan; run `git fetch --prune` to drop the stale
  `origin/vulkan` ref).
- Every new task gets a branch forked from the fork's own progress,
  **not** from `main`: `git checkout -b <topic> research` (e.g. `qwen3`,
  `gemma3`). Once validated, merge/fast-forward the topic branch
  back into `research`.
- Remote layout: `origin` = fork (git@github.com:patriot-8891/prima.cpp.git),
  `upstream` = OpenCPIL/prima.cpp (fetch only).
- Work happens in Plan/Act modes:
  - Plan mode — model `deepseek-v4.1-flash-1214`: explore, analyze,
    propose a plan; no edits or state changes.
  - Act mode — model `glm-5.3-flash`: implement the approved plan,
    build, test, commit.
  - **Act-mode stop rule:** Act works strictly within the approved plan.
    If anything goes off-script — a test/build fails in a way the plan
    did not anticipate, 2–3 attempts on the same problem without
    progress, or the approach/scope needs to change — **stop**:
    record the facts (what was tried, what was observed) and ask the
    user to switch back to **Plan** for a corrected plan. Do not
    improvise around an unapproved change of direction.
    A failed validation (crash, assert, logits mismatch) is off-script
    by definition: run at most 1–2 diagnostic commands to characterize
    the failure, then stop and report facts + hypothesis. Do not start
    analysis campaigns in Act mode (dump diffing, numpy simulations,
    new helper scripts) — those belong in Plan.

## Build

- Vulkan: `make GGML_VULKAN=1 -j$(nproc)`
  (needs `vulkan-headers`, `vulkan-loader` and `glslc` from `glslang`)
- CPU-only: `make -j$(nproc)`
- **Portable (no-AVX2 hosts)**: `make PORTABLE=1 -j$(nproc)` →
  `-march=x86-64-v2 -mtune=generic` (SSE4.2 baseline, e.g. Intel Celeron
  N3000). The Makefile path compiles *all* ggml-cpu sources with one
  global `-march` (no per-ISA fat objects / runtime dispatch), so
  native-built binaries **illegal-instruction** on pre-AVX2 CPUs.
  Verified: portable `llama-cli` has 0 AVX instructions, native has ~28k.
- **IMPORTANT:** toggling `GGML_VULKAN` requires `make clean` first —
  stale objects cause link errors (`undefined reference to ggml_backend_vk_*`).
- **CMake builds every target on a clean CPU tree** (restored on
  `fork-fixes`): `cmake -B build-cmake && cmake --build build-cmake`
  completes with all binaries including llava; `libllama.so` links
  `llama_init_sockets` / `llama_send_meta` with a real `libzmq.so.5`
  dependency (found via pkg-config). Fixes shipped there: `common/log.cpp`
  inside `libllama` (binaries linking only against llama resolve
  `gpt_log_*`), `CMAKE_CXX_STANDARD 11` pinned to match the Makefile
  (gcc >= 16 defaults to gnu++20, where `u8"..."` no longer converts to
  `std::string`). Still **never validated through CMake**: `--world > 1`
  runs and `GGML_VULKAN=ON` — use the Makefile for anything distributed.
- Binaries: `llama-cli`, `llama-server`, `profile-tool`.

## Resource limits (mandatory, 2026-12-26)

Added after two emergency restarts caused by background PPL runs eating the
host. These rules bind every Act/Build session:

- **CPU budget: max 12 threads across ALL concurrent processes.**
  `make -j12` max; `llama-* -t 12` absolute cap. Real-model validation runs
  use `-t 8`; world2-local: worker `-t 2` + master `-t 6` (<= 8);
  srv1 `-t 2` (passive cooling).
- **`llama-perplexity` is FORBIDDEN in Build** unless the user explicitly
  approves it in Plan. If approved: `-t 4` strictly, foreground, wrapped in
  `timeout`, short corpus, NEVER backgrounded (no setsid/nohup/`&`), no
  other heavy job running at the same time.
- Long model runs: foreground with `timeout`, short prompts (<= 24 tokens),
  one heavy process at a time; large models are read in place from
  `/mnt/SLAVE/GGUF` (HDD, mmap) — never copy them, never warm them manually.
- Before/after heavy runs: check for leftovers (`pgrep -x llama-cli`,
  `pgrep -x llama-perplexity`, …) and kill own stragglers; check `uptime`
  load before starting anything heavy.
- **Commit after every small step/stage** — an emergency restart must cost
  minutes of work, not a whole session.
- Real-model validation = greedy short prompts vs `/usr/bin/llama-completion
  -no-cnv`, world1 vs world2-local byte-identical, MTP-skip log check.
  Numeric PPL evidence is NOT part of the Build loop; greedy flips at
  near-equal logits are the documented cross-version noise floor.
- If something goes off-script — stop and report to Plan instead of
  launching heavy diagnostics.

## Validation before committing

1. `make -j12 GGML_VULKAN=1` (and a CPU-only pass) — 0 new warnings.
2. `make -j12 GGML_VULKAN=1 tests/test-layer-window && ./tests/test-layer-window`
   — pure mapping logic, no model/GPU needed, fails in seconds.
3. `./scripts/smoke/all.sh` — world 1, world 2 localhost (`-lw 16,8`),
   `llama-server` world 2. With a second machine reachable over ssh:
   `SRV1_SSH=root@172.16.29.5 ./scripts/smoke/all.sh` adds world-2/world-3
   cross-machine runs. See `scripts/smoke/README.md` for the env vars and for
   the fixed greedy prompt the scripts assert on.

## Test machines

- **host2** (dev box): 24 cores x86-64-v3 (AVX2/FMA), AMD RX 550
  (RADV POLARIS12), IP `172.16.29.3/25`.
- **srv1.net.lan**: Arch Linux, Intel Celeron N3000 — 2 cores,
  **SSE4.2 only (no AVX/FMA)**, 7.4 GiB RAM, IP `172.16.29.5/25`
  (same subnet, ~0.2 ms RTT). No `vulkan-headers`, no `cmake` — build
  `PORTABLE=1` on host2 and `scp` the binary (+ model) to `/root/prima`.
  **Passive cooling**: ~69–71 °C idle (high=90) — keep runs short
  (`-t 2`, small models, `timeout`, stop above ~85 °C).

## Test models

Prefer **GGUF Q4_K_M** quantizations (HF repo name `*-Q4_K_M.gguf`).
Keep model files outside the repo (e.g. `/home/evm/Downloads/prima.cpp/`);
`*.gguf` is gitignored. **Large models go to `/mnt/SLAVE/GGUF/` (HDD,
600 GB, slower R/W)** and are used in place via mmap — never copied to SSD.
Already there: `Qwen3.5-4B/9B-UD-Q4_K_XL` (qwen35, nextn=1), `gemma-4/`
(E2B/E4B-it + mtp-…-assistant drafts), `NVIDIA-Nemotron-3.5-Bolt-E4B`
(gemma4), `RusMind-Momentum-4.7` (gemma4), `Qwen3-4B-Instruct`,
`YandexGPT-5-Lite-8B` (llama), `Muse-Glimmer-1.5-30B` + `dflash-*` drafts.

- Default (llama / qwen2 arch): Qwen2.5-0.5B-Instruct Q4_K_M.
- For a new architecture, take the smallest available model in Q4_K_M
  (e.g. Qwen3-0.6B Q4_K_M, Gemma3-1B Q4_K_M).
- Real rwkv6qwen2 (validated): `QRWKV6-7B-Instruct.Q4_K_M.gguf`
  (recursal/QRWKV6-7B-Instruct via mradermacher, 5.3 GB,
  `/home/evm/Downloads/prima.cpp/`). Loads in world-1/2, coherent
  generation. **On the RX 550 use `-ngl 8`** — `-ngl 99` needs ~4.3 GB
  VRAM and fails (`unable to allocate buffer`); the fork does not
  spill to host memory.
- Synthetic rwkv6qwen2 for CI-ish checks: `scripts/gen_synthetic_gguf.py`
  (also `qwen2` etc.); see `scripts/smoke/tiny.sh` for the fast tier-1 set.
  Smoke scripts stay on the small models; the larger real models (qwen35
  2B/4B/9B, gemma4 E2B/E4B) are validation targets under the Resource
  limits section (short prompts, `-t 8`, foreground, timeout) — nothing
  bigger than ~6 GB.

## Key commands

- Single device:
  `./llama-cli -m model.gguf -c 512 -n 16 -p 'Hi' --world 1 -ngl 99`
- Distributed, auto-scheduling (profiling takes ~1–2 min):
  - rank 1: `./llama-cli -m model.gguf -c 1024 --world 2 --rank 1 --master 127.0.0.1 --next 127.0.0.1`
  - rank 0: `./llama-cli -m model.gguf -c 1024 -n 8 -p 'hi' --world 2 --rank 0 --master 127.0.0.1 --next 127.0.0.1`
- Distributed, manual (skips profiling): add `-lw "12,12"` on rank 0
  and `-ngl 12` on rank 1.
- Distributed, **multi-machine** (validated host2 ↔ srv1): ports are
  `data=9000+rank`, `signal=10000+rank`; every rank binds its own,
  `--next` = the *next* rank's IP (last rank wraps to the master),
  `--master` = master IP (used by middle ranks only); workers without
  `-ngl` stay CPU-only:
  - srv1 (rank 1, CPU): `./llama-cli -m model.gguf -c 256 --world 2
    --rank 1 --master 172.16.29.3 --next 172.16.29.3 -lw "16,8" -t 2`
  - host2 (rank 0, GPU): `./llama-cli -m model.gguf -c 256 -n 8 --temp 0
    -p '...' --world 2 --rank 0 --master 172.16.29.3 --next 172.16.29.5
    -lw "16,8" -ngl 16`
- **`-lw` requires `--world N`**: a single-process run with `-lw '1,1'`
  sets `n_world=1` while the window has 2 entries —
  `map_layer_to_local_id` then returned an index outside the per-rank
  KV cache (`k_l`) → segfault in the builder. **Guarded now** (commit
  "ignore -lw without --world"): `llama_init_from_gpt_params` zeroes
  the window when `n_world == 1` and logs a warning, and
  `llama_context_setup_backend` re-validates the window right before
  the KV cache init. A worker started **without** `-lw` still works in
  world-2 manual mode: it receives the master's window via
  `llama_recv_layer_setup` before context setup — but keep passing
  `-lw` on both ranks so both take the manual path deterministically.
- `--gpu-mem N` caps the VRAM budget; `-mg N` (`--main-gpu`) selects
  the Vulkan device (profiler and context honor it).
- Server smoke test: `./llama-server ... --world 2 --rank 0 ... --host 127.0.0.1 --port 8080`,
  then POST to `/completion`.
- Kill leftovers before re-running: a stale `llama-server`/`llama-cli`
  holds the IPC port (`Error binding/connecting recv socket: Address already in use`).

## Reference upstream (llama.cpp)

This repo has **no upstream history** (single `Initial import` commit) —
so keep a reference clone to consult instead of guessing:

- Path: `/home/evm/Downloads/prima.cpp/llama.cpp-upstream` (outside the repo).
- Created with: `git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git`
  (full history for `git log -S`; blobs fetched on demand).
- Checkout: tag `v1.2.0` (commit `7b923e60af`) — matches the reference
  binary `/usr/bin/llama-cli` (build 13368). This is *new* upstream,
  already refactored into `src/models/*.cpp` — the reference for
  **implementations of new models** (e.g. `src/models/qwen3.cpp`).
- The fork's code is a *pre-refactor* snapshot (single-file
  `src/llama.cpp`, ggml kernels still in `ggml/src/ggml.c` — before the
  ggml-cpu split). Closest matching upstream commit found:
  `d865d1478cd4e403f82d793c2afcd0f943412f05` (2024-11-01).
  To read old files: `git show <commit>:src/llama.cpp`; to diff:
  `git diff <commit> -- ggml/src/ggml.c`.
- Rule: when porting a new model or facing suspicious behavior,
  **compare against upstream source**, don't guess from memory.

## Gotchas (learned the hard way)

- **`include/llama.h` includes `common/profiler.h`** (and `profiler.h`
  includes `llama.h` back) — the public API is not self-contained: any TU
  that includes `llama.h` needs `-Icommon`, and `libllama` cannot be shipped
  without `common/` headers. This is fork-only (upstream `llama.h` has no
  such include) and it is what forced `../common` into
  `src/CMakeLists.txt`. See TODO.md "Public header leak".

- Syncing a second build tree (e.g. `portable-build/`) must copy **sources
  only** (`rsync -a --exclude='*.o' --exclude='*.d' src/ …`): objects
  copied out of the Vulkan tree link against `ggml_backend_vk_*` and the
  CPU-only link fails with `undefined reference`. Likewise, after running
  a plain `make` in the Vulkan tree, delete the objects it rebuilt
  (`rm -f src/*.o`) before `make GGML_VULKAN=1` — make compares
  timestamps, not flags.
- Launching a remote worker over ssh does not release the channel even
  with `ssh -n host 'setsid cmd </dev/null >log 2>&1 &'`: the local `ssh`
  keeps running after the output. Bound it (`timeout 8 ssh …`) or kill the
  local ssh once the worker is confirmed (`ssh -n host 'pgrep -x llama-cli'`);
  the remote worker survives. Never `pkill -f 'llama-cli -m …'` over ssh —
  the pattern matches the ssh command line itself and kills the session
  (use `pkill -x llama-cli` or exact PIDs).

- `gpu_props` (common/profiler.h) is serialized **manually** in
  profiler.cpp `serialize()`/`deserialize()`: when adding a field, update
  **both** functions **and** the `sizeof(float) * N` size formula, otherwise
  worker metrics silently arrive as zeros.
- Vulkan is the legacy single-file backend (`ggml/src/ggml-vulkan.cpp`),
  registered in the ggml registry via `ggml_backend_vk_reg()`.
  `ggml_backend_vk_reg()` must **not** create Vulkan devices
  (`ggml_vk_create_device` calls back into it → mutex deadlock).
- `GGML_OP_READ` is rejected by the Vulkan validator; the VRAM bandwidth
  benchmark uses `ggml_dup` and counts bytes ×2.
- `#elif defined(GGML_USE_VULKAN)` in common/common.cpp: if built with both
  CUDA and Vulkan, the CUDA profiling path wins and Vulkan benchmarks are skipped.
- VRAM reserve skip: `#if defined(GGML_USE_CUDA) || defined(GGML_USE_VULKAN)`
  in src/llama.cpp (keeps the rank-0 compute buffer at ~37 MiB instead of ~473 MiB).
- Profiling two ranks on **one** GPU distorts metrics (~0.1 GFLOPS) —
  localhost testing artifact, not a bug.
- `-ngl 0` means "auto" (not CPU-only); a CPU-only master is configured
  via manual `-lw` layer windows.
- `-fa` is a flag **without a value** (`-fa 1` is invalid; use `-fa` /
  `-fa off` depending on the binary's arg parser).
- Default `-c 32768` exceeds VRAM on small GPUs (e.g. 3.7 GB alloc
  failure on RX 550) — test with explicit `-c 512/1024/2048`.
- Background `make`: run via `nohup ... & disown` and **verify the
  binary's timestamp** before testing — stale `llama-cli`/`llama-eval-callback`
  binaries have produced invalid bisection results.
- `llama-eval-callback` in this fork prints `ggml_debug:` lines (upstream
  prints `common_debug_cb_eval:`); compare per-op tensors by op + dims,
  block sums if element order differs.
- **Synthetic rwkv6 models: `time_mix_lerp_fused` must be F32.** The
  generator (`scripts/gen_synthetic_gguf.py`) keeps it in F32 (mirroring the
  upstream rwkv conversion); an older `f16-rwkv6qwen2.gguf` with an F16
  lerp_fused aborts on CPU (`ggml_compute_forward_add` GGML_ABORT).
  Vulkan tolerates the F16+F32 mix, so GPU-only world-1 testing hides
  it — CPU/world-2 ranks catch it.
- **`compare_debug.py` and world-2 logs**: VIEW/RESHAPE nodes with
  `{0, 1, 1, 1}` have no array dump and are skipped; OCCUR MISMATCH on
  anonymous `(view)`/`(reshaped)` keys in world-2 comparisons are
  phantom name collisions (each rank sees half the graph, so
  occurrences halve vs world-1) — only named tensors and value DIFF
  lines are meaningful.
- **The fork's debug callback `sum =` covers only the DISPLAYED
  (truncated) values** (first 3 + last 3 per row), while upstream's
  `common_debug_cb_eval` sums the whole tensor. Never compare fork
  sums against upstream sums — compare printed values and greedy
  generation (`--temp 0`) instead. Upstream `llama-cli` applies a
  chat template; use upstream `llama-completion` for raw-completion
  comparison.
- **`llama-simple` is broken in the fork** for every architecture
  (pre-existing: `init_tokenizer` never called → GGML_ABORT). Use
  `llama-eval-callback`/`llama-cli` for validation.
- **Cross-version numeric noise floor.** The fork's graph and math for
  rwkv6qwen2 are identical to upstream v1.2.0 (verified by code diff,
  incl. the `last_norm_att → k_l` fix from PR #11445), but the ggml
  kernels differ (fork = Nov-2024 snapshot: scalar single-threaded GLA,
  older Q4_K dot kernels; upstream = AVX2/AVX512 FMA + multi-threaded).
  Consequences on the real 7B: per-op logits match to layers 0–1, first
  diff at `ffn_gate-2` (~0.017), `result_output` diff ~0.10. PPL over a
  512-token chunk: fork 15.70 vs upstream 15.13 (+3.7%) — the recurrent
  state accumulates kernel rounding differences, unlike feed-forward
  models. Greedy: 2 of 3 short prompts byte-identical, the third
  diverges at a near-tie (`. ` vs `, `) and stays coherent. **Strict
  numeric comparisons must stay within the fork** (world-1 vs world-2,
  GPU vs CPU — those agree bit-exactly on PPL); never compare logits
  against upstream beyond smoke-level.
- **`llama-completion` needs `-no-cnv`** for raw-completion comparisons:
  without it, upstream applies the GGUF's chat template (user/assistant
  wrapping) whenever the model ships a `chat_template`, silently changing
  the prompt (bit us with Qwen2.5/QRWKV GGUFs).
- **`llama-server` segfaults on SIGTERM/SIGINT shutdown (exit 139)** —
  pre-existing, fork-wide (all models, world-1 too), happens in teardown
  after requests are served. Not investigated yet; see TODO.md.
  Confirmed multi-machine too: the srv1 worker prints
  `worker rank 1 exiting` (STOP received over the network) and *then*
  core-dumps in teardown — i.e. it is not Vulkan- or host-specific.
  Note: on a **normal** (non-signal) master exit the workers do *not*
  get a STOP and keep polling until their own watchdog/timeout.
- **World-2 auto works for rwkv6qwen2** (was: profiler crash). Three
  fixes: `llama_model_n_flops` handles `LLM_ARCH_RWKV6QWEN2` and its
  `time_mix_*`/`channel_mix_*` tensor names; `device_mem_copy` skips
  the memcpy benchmark for recurrent models; `assign_layers_to_device`
  treats a missing KV cache (`n_embd_k/v_gqa == 0`) as zero KV memory
  instead of erroring out. On the real 7B the auto-scheduler splits
  layers across both ranks (14/14, window 14) and generation completes
  end-to-end; on the tiny synthetic model the localhost metrics distort
  and the worker exits as a weak device — a testing artifact, not a bug.
- **World-2 `llama-server` works** (was: master's decode blocked
  forever). `examples/server/server.cpp` now runs a worker loop on
  non-master ranks (`llama_decode` with an empty batch + the
  `llama_free_sockets` STOP thread, mirroring examples/main/main.cpp)
  and only the master rank binds the HTTP port. Worker-loop semantics:
  a **single** failed empty-batch decode is benign (recv timeout while
  the master processes a long prompt) — only a streak of 600 consecutive
  failures (~10 min) is treated as a dead master; `llama_free_sockets`
  polls with a 5 s timeout and returns "TIMEOUT" (never a fake "STOP"),
  and both `server.cpp` and `main.cpp` keep re-polling in their signal
  threads until a real "STOP" or loop exit. Verified on the real 7B:
  SIGINT master → worker exits immediately via STOP; `kill -9` master →
  worker self-terminates after the failure streak.
- **`Vcur` must stay 2D** `{n_embd_v_gqa, n_tokens}` when passed into
  `llm_build_kv_store`: the fork's (old-upstream-era) non-FA path does
  `ggml_transpose` + `ggml_cpy` into a 2D view, and a 3D `Vcur`
  `{head_dim, n_head_kv, n_tokens}` silently scrambles the V cache
  (`assert` is compiled out in release). Upstream PR #12828 reshapes
  `Vcur` because newer upstream kv-cache reshapes to 2D itself — the
  fork does not. FA path tolerates 3D `Vcur` (flat order identical),
  which is why FA-only testing hid this bug. `llm_build_kv_store` now
  reshapes defensively + `GGML_ASSERT`s.

## Conventions

- Commit style: short imperative subject, optional body; logical commits.
- When a fix or idea is harvested from a sibling fork of OpenCPIL/prima.cpp,
  carry an `Inspired-by:` trailer with the fork's commit URL, and keep the
  "Fork credits" table in README.md + the fork-survey section in TODO.md in
  sync with what was taken / left out.
- New work on `<topic>` branches forked from `research`; merge into
  `research` after validation.
- No PRs to upstream; Containerfiles live outside the repo (not versioned).
- Before committing: build both CPU-only and Vulkan, and run the validation
  checklist above (`tests/test-layer-window` + `scripts/smoke/all.sh`);
  world-2 auto-scheduling additionally by hand when the scheduler changed.

## Known limitations

- Tested on a single AMD Radeon RX 550 (RADV POLARIS12); multi-GPU
  clusters are untested. Multi-machine is **validated** (manual `-lw`
  only) host2 ↔ srv1: world-2 `-lw "16,8"` on real qwen2.5-0.5b
  (16 layers host2-GPU + 8 layers srv1-CPU, heterogeneous) and world-3
  `-lw "8,8,8"` (exercises the middle-rank `master_socket` path) —
  greedy output byte-identical across world-1-GPU, world-1-CPU,
  world-2 and world-3. `llama-server` world-2 over the network:
  `/completion` + `/v1/chat/completions` OK, SIGINT master → worker
  STOP OK. The auto-scheduler has **not** been run cross-machine
  (profiling on srv1's 2 slow cores is impractical).
- Vulkan device type is GPU (not GPU_FULL): no async compute/events,
  no pipeline parallel.
- Host buffer type is shared across devices (legacy limitation).
