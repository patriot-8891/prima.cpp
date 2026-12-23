# AGENTS.md

Guidance for AI coding agents working on this fork of prima.cpp.

## Project

prima.cpp is a distributed implementation of llama.cpp (layer-window
pipelining across devices). This fork adds **experimental Vulkan GPU
support** (AMD/Intel via RADV/ANV): profiler metrics, auto-scheduling,
distributed mode. Upstream: https://github.com/OpenCPIL/prima.cpp —
this is a personal fork; do **not** open PRs to upstream.

## Branches & workflow

- `main` — read-only mirror of upstream; never commit to it
  (fast-forward from `upstream/main`).
- `vulkan` — the fork's integration branch with the current validated progress.
- Every new task gets a branch forked from the fork's own progress,
  **not** from `main`: `git checkout -b <topic> vulkan` (e.g. `qwen3`,
  `gemma3`). Once validated, merge/fast-forward the topic branch
  back into `vulkan`.
- Remote layout: `origin` = fork (git@github.com:patriot-8891/prima.cpp.git),
  `upstream` = OpenCPIL/prima.cpp (fetch only).
- Work happens in Plan/Act modes:
  - Plan mode — model `deepseek-v4.1-flash-1214`: explore, analyze,
    propose a plan; no edits or state changes.
  - Act mode — model `glm-5.3-flash`: implement the approved plan,
    build, test, commit.

## Build

- Vulkan: `make GGML_VULKAN=1 -j$(nproc)`
  (needs `vulkan-headers`, `vulkan-loader` and `glslc` from `glslang`)
- CPU-only: `make -j$(nproc)`
- **IMPORTANT:** toggling `GGML_VULKAN` requires `make clean` first —
  stale objects cause link errors (`undefined reference to ggml_backend_vk_*`).
- Binaries: `llama-cli`, `llama-server`, `profile-tool`.

## Test models

Prefer **GGUF Q4_K_M** quantizations (HF repo name `*-Q4_K_M.gguf`).
Keep model files outside the repo (e.g. `/home/evm/Downloads/prima.cpp/`);
`*.gguf` is gitignored.

- Default (llama / qwen2 arch): Qwen2.5-0.5B-Instruct Q4_K_M.
- For a new architecture, take the smallest available model in Q4_K_M
  (e.g. Qwen3-0.6B Q4_K_M, Gemma3-1B Q4_K_M).
Do not test with larger models.

## Key commands

- Single device:
  `./llama-cli -m model.gguf -c 512 -n 16 -p 'Hi' --world 1 -ngl 99`
- Distributed, auto-scheduling (profiling takes ~1–2 min):
  - rank 1: `./llama-cli -m model.gguf -c 1024 --world 2 --rank 1 --master 127.0.0.1 --next 127.0.0.1`
  - rank 0: `./llama-cli -m model.gguf -c 1024 -n 8 -p 'hi' --world 2 --rank 0 --master 127.0.0.1 --next 127.0.0.1`
- Distributed, manual (skips profiling): add `-lw "12,12"` on rank 0
  and `-ngl 12` on rank 1.
- `--gpu-mem N` caps the VRAM budget; `-mg N` (`--main-gpu`) selects
  the Vulkan device (profiler and context honor it).
- Server smoke test: `./llama-server ... --world 2 --rank 0 ... --host 127.0.0.1 --port 8080`,
  then POST to `/completion`.
- Kill leftovers before re-running: a stale `llama-server`/`llama-cli`
  holds the IPC port (`Error binding/connecting recv socket: Address already in use`).

## Gotchas (learned the hard way)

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

## Conventions

- Commit style: short imperative subject, optional body; logical commits.
- New work on `<topic>` branches forked from `vulkan`; merge into
  `vulkan` after validation.
- No PRs to upstream; Containerfiles live outside the repo (not versioned).
- Before committing: build both CPU-only and Vulkan, and run
  world 1, world 2 auto, manual `-lw`, and a server smoke test.

## Known limitations

- Tested on a single AMD Radeon RX 550 (RADV POLARIS12); multi-GPU and
  multi-machine clusters are untested.
- Vulkan device type is GPU (not GPU_FULL): no async compute/events,
  no pipeline parallel.
- Host buffer type is shared across devices (legacy limitation).
