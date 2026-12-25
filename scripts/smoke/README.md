# smoke tests

End-to-end checks for distributed inference in this fork. They are plain bash,
no test runner, and they assert on a **fixed greedy prompt** so that results
stay comparable across the refactoring stages:

```
-p 'The capital of France is'  --temp 0  ->  "Paris. It is the largest city in"
```

The exact continuation above is the parity reference for the Qwen2.5-0.5B
`q4_k_m` model. Any change in the wire protocol or in the layer mapping must
keep it byte-identical.

## scripts

| script            | topology                                                                  |
|-------------------|---------------------------------------------------------------------------|
| `world1.sh`       | `--world 1`, single process, GPU (Vulkan)                                 |
| `world2-local.sh` | `--world 2 -lw 16,8`, rank 1 = CPU and rank 0 = GPU, both on localhost    |
| `world2-cross.sh` | `--world 2 -lw 16,8`, rank 1 on the remote host, rank 0 (master) here     |
| `world3-cross.sh` | `--world 3 -lw 8,8,8`, ranks 2/1 on two hosts, master rank 0 here        |
| `server.sh`       | `llama-server` in world 2: `/health`, `/completion`, `/v1/chat/completions` |
| `tiny.sh`         | fast tier-1 checks on a synthetic 2-layer GGUF (no output assertions, exit codes only) |
| `all.sh`          | runs the three local scripts, plus the cross-machine ones if `SRV1_SSH` is set |

## environment

| var          | default                  | meaning                                        |
|--------------|--------------------------|------------------------------------------------|
| `BIN`        | `.` (repo root)          | directory with `llama-cli` / `llama-server`     |
| `MODEL`      | `../qwen2.5-0.5b-...q4_k_m.gguf` | path to the model, relative to the repo root |
| `LW`         | `16,8` (`8,8,8` for world 3) | value of `-lw`                             |
| `NGL`        | `-ngl 8` / `-ngl 16`     | `-ngl` for the GPU rank (RX 550 cannot fit -ngl 99) |
| `SRV1_SSH`   | `root@172.16.29.5`       | ssh target for the worker rank                  |
| `SRV1_DIR`   | `/root/prima`            | binary + model location on the worker           |
| `MASTER_IP`  | `172.16.29.3`            | address of the master rank reachable from the worker |

## notes

* workers are started first and killed by the script at the end. a worker
  exiting with code `143` (SIGTERM) is expected - the fork has no clean STOP
  signal for workers yet (see TODO.md)
* the rank-1 CPU worker is what makes the cross-machine runs slow; do not
  "optimise" it away, the point of those scripts is the socket path
* **`world2-cross.sh` / `world3-cross.sh` have not been executed as scripts
  yet.** they encode the exact commands that were validated by hand on
  host2 ↔ srv1 (stage 1a), but the ssh quoting/timing in them is untested —
  run them once against a real second machine before trusting them in CI
* keep the prompt, the model and the sampling temperature unchanged - other
  values still make the test meaningful, but they no longer compare against
  the recorded output
* `tests/test-layer-window` covers the pure mapping functions without any
  model, device or socket: run it first, it fails in seconds
* `tiny.sh` is the fast per-commit tier: it runs the public loader API
  contract test (`tests/test-public-api`: upstream entry points vs the split
  shells must produce identical logits), world 1, world 2 local
  (`-lw '1,1'`) and a `llama-server` SIGINT teardown on a synthetic 2-layer
  model (`scripts/smoke/fixtures/test-qwen2.gguf`, ~230 KB, loads in ~60 ms).
  The fixture is generated on the fly with
  `scripts/gen_synthetic_gguf.py qwen2` if missing (needs python3 + numpy)
  and is git-ignored. Random weights → garbage text, so it asserts exit codes
  only; use the 0.5B scripts for greedy-output parity. The tiny model cannot
  drive the `-lw 16,8` / `-ngl 16` defaults (needs ≥ 24 layers)
