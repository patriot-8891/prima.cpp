# Model support matrix

Status of llama.cpp architectures in prima.cpp. Every ported arch MUST have
world>1 (distributed) support — that is the point of the fork.

Sources: upstream `llama.cpp-upstream/src/models/*.cpp` (v1.2.0), fork's
windowed pattern is `src/models/qwen3.cpp` / `rwkv6qwen2.cpp`.

Legend:
- **P0** — next to port; **P1** — popular, worth doing; **P2** — niche;
  **P3/skip** — multimodal/embedding/TTS, low value for the fork.
- *ggml ops* — new CPU ops the port needs (beyond what the fork has).
- *LOC* — upstream model-file lines (rough porting effort).

## Ported

| Arch | Fork status | World>1 | Notes |
|---|---|---|---|
| llama / refact / minicpm / granite(x) | ✅ | ✅ | |
| qwen / qwen2 / qwen2moe / qwen3 / qwen3moe | ✅ | ✅ | |
| rwkv6qwen2 | ✅ | ✅ | recurrent reference pattern |
| **gemma3** | ✅ | ✅ | hybrid SWA (pattern 6), QK-norm, post-norms, optional final softcap; `LLM_KV_ROPE_FREQ_BASE_SWA`, `LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN` (bool array or scalar). Validated: world1/world2-local (9,9 / 1,17 / 17,1) / world2-cross, Vulkan world1+world2, auto-scheduler (no `-lw`), == `/usr/bin/llama-completion` greedy output |
| **qwen35** | ✅ | ✅ | hybrid gated delta net + full attention (`attention.recurrent_layers` / `full_attention_interval=4`), fused Q+gate projector with QK-norm, neox rope (mrope sections P2), `qwen35` pre-tokenizer. Two KV caches: `kv_self` (attention layers) + `kv_recur` (conv/ssm state, F32, fixed cell per seq); state save/load + direct cache API (seq_cp/rm/keep/add, `tests/test-state-hybrid`, 11 checks, `scripts/smoke/qwen35-state.sh` / `qwen35-server.sh`); NextN/MTP draft blocks inside `block_count` are split off the trunk at load (`nextn_predict_layers`, tensors not loaded; MTP execution and mrope-sections are P2; GGUFs with `n_layer_all`-long recurrent_layers truncate to the trunk with a warning). Validated: synthetic fixtures (base / fused / interval / tied, `scripts/smoke/qwen35.sh`) world1 == world2-local, base fixture greedy == `/usr/bin/llama-completion`; **real `Qwen3.5-0.8B` Q4_0**: world1 CPU == `/usr/bin/llama-completion` (5/5 greedy prompts), world1 GPU (Vulkan `-ngl 99`) == CPU, world2-local splits (12,12 / 16,8 / 23,1 / 14,10 / 20,4) == world1, chunked prefill (-b 16), auto-scheduler (no `-lw`), real-model world2-cross (12,12) + world3-cross (8,8,8) on srv1 (portable SSE worker) == world1; numeric parity: PPL on a repeated-text corpus identical to `/usr/bin/llama-perplexity` (1.5685 ± 0.06123) and 128-token greedy byte-identical; **real `Qwen3.5-2B` Q4_K_M** (MTP-tolerant load): world1 greedy == upstream 3/4 prompts (1 near-tie flip), PPL identical (1.4469 ± 0.03586, 10/10 chunks), world2-local (12,12 / 23,1) == world1; **real 4B/9B UD-Q4_K_XL from HDD** (MTP skip 1/33): 4B world2-local (16,16) == world1, 9B greedy "capital of France" full 24 tokens == upstream (later-token near-tie flips = cross-version noise floor; no PPL runs on these sizes per resource limits) |
| **qwen35moe** | ✅ | ✅ | qwen35 hybrid + MoE FFN: routed experts (softmax, renormalized, `expert_weights_scale` honored) + sigmoid-gated shared expert; same dual KV caches / state save-load / profiler support. Validated: synthetic fixture greedy == `/usr/bin/llama-completion` reference (`scripts/smoke/qwen35moe.sh`, incl. fused/interval/tied variants), world2-local (2,2 / 3,1 / 1,3) + world3 (1,1,2) == world1, world2-cross (2,2, srv1 portable worker) byte-identical, `test-state-hybrid` round-trip, profile-tool clean, auto-scheduler (no `-lw`). Real Qwen3.5-MoE checkpoints start at 35B-A3B (no small variant) - not validated on real weights |

## Missing (134)

### P1
| Arch | LOC | New ggml ops | Test model | Notes |
|---|---|---|---|---|
| gemma4 | 692 | none (done) | **real gemma-4 E2B / E4B (HDD)** | Stage1+2 done (2026-12-26): arch/hparams + SPM-style BPE `gemma4` tokenizer (`tokenizer.ggml.model=gemma4`, U+2581 escape, raw UTF-8, `<0xHH>` byte fallback, add_bos) == `/usr/bin/llama-tokenize` byte-for-byte; per-layer head/rope dims (`n_embd_head_k_swa/v_swa`, `rope.dimension_count_swa`), shared-KV (`n_layer_kv_from_start` + `kv_source_impl`, source+consumer same SWA type), PLE (`per_layer_token_embd` Q5_K/Q6_K gathered from `inp_tokens`, projected per owned sub-graph). World-1 validated: E2B + E4B greedy == `/usr/bin/llama-completion` ("The capital of France is Paris.", "Water freezes at 0°C." exact), deterministic, coherent; no regressions on qwen35/gemma3/qwen2.5. **Pending**: world>1 (shared-KV cross-rank + PLE transport), `scripts/gen_synthetic_gguf.py` fixture, MoE variant (not in E2B/E4B - all dense), fused QKV, state save/load, profiler |
| gemma3n | — | altup/laurel ops | skip unless asked | audio/vision; heavy |
| glm4 / glm4moe | ~400/500 | none | THUDM/glm-4-9b | close to qwen2/qwen2moe |
| olmo2 | ~300 | none | allenai/OLMo-2-7B | plain dense, qk-norm |
| exaone4 | ~350 | none | LGAI EXAONE-4 | SWA hybrid |
| smollm3 | ~350 | none | HuggingFaceTB/SmolLM3 | NoPE + partial rope |
| mamba2 | ~400 | `ssm_*` v2 ops | synthetic | recurrent; reuse mamba dist pattern |
| rwkv7 | ~450 | `ggml_wkv7` set | synthetic | recurrent |
| granite_swa / granite_hybrid | ~400 | none | ibm-granite | SWA variants of granite |

### P2 — longer tail
deepseek (v3-family: deepseek, deepseek2ocr, deepseek32, deepseek4, deepseek41 — MLA + MoE, big), dots1/dots3note, hunyuan_dense/moe, ernie4_5(+moe), minimax_01/m2/m3, kimi_k3/k31/kimi_linear, lfmlf2/lfm2moe/lfm3, mistral3/4, nemotron_h(+moe), jamba, falcon_h1, llada(+moe), apertus, seed_oss, bailingmoe family, step35, spark2_5, hy_v3/v4(+flash), mimo2, plamo2/3, deci, arcee, xing4_0, k2_horizon, ergo, beam, clef family, maple, muse_glimmer/spark, grovemoe, inchling/inkling2, limite, hrn_text (hrm_text), jaís2, maincoder/maion_coder/mellum/flint/kokkoro/raon1_mini/vllm_decision2/zaya1/pangu_embed/nanbeige/ricursive/plm/kolibri1/laguna/smallthinker/openai_moe/nomic_bert_moe/eurobert/neo_bert/jina_bert_v3/modern_bert/tts-семейство (qwen3tts, zonos3, pockettts, talkie, moshi, tiny_voca, wavtokenizer_dec, kokoro), vision (clip, cogvlm, qwen2vl/3vl/3vlmoe, hunyuan_vl), embeddings (llama_embed, gemma_embedding/2), draft/spec (eagle3, dflash), others.

Most P2 text models are dense-and-simple once the windowed template is
familiar (~200–500 LOC each, no new ggml ops). Multimodal/TTS families are
P3/skip for this fork.

## Porting checklist (per arch)

1. `src/llama-arch.h/.cpp` — arch enum, name, KV keys, tensor-name table.
2. `src/llama-hparams.h` — new fields (+ `operator!=`), pattern setters.
3. `src/llama-model.h/.cpp` — `llm_load_hparams` branch, `llm_load_<arch>_tensors`
   (windowed: `this_layer_is_mine` / `map_layer_to_local_id`), flops counter.
4. `src/llama.cpp` — rope-type switch, profiler tensor switch (`llama_model_n_flops`:
   every new tensor name must be added there, otherwise the count stops at the
   first unknown tensor ("Uncaught tensor") and the auto-scheduler gets an
   incomplete flops estimate — bit us with gemma3's `post_attention_norm` /
   `post_ffw_norm`), world-1 loader switch; `src/llama-model.cpp` — world>1
   loader switch.
5. `src/llama-context.cpp` — assert list + graph dispatch (`result = llm.build_<arch>()`).
6. `src/llama-graph.h` — `build_<arch>` decl; `src/models/<arch>.cpp` — the
   windowed graph (subgraphs cut at layer-ownership boundaries; rank-0 embd +
   `llm_build_backend_embd` for others; recurrent states in `kv_self.k_l/v_l`
   via `llm_build_copy_mask_state`).
   ⚠ The last node of the rank-0 input sub-graph must stay named `inp_embd`
   and the last node of the output sub-graph `result_output` — the distributed
   scheduler dispatches on those names.
7. New ggml ops (if any): scalar-first CPU impl (PORTABLE=1 target: srv1
   Celeron N3000, SSE4.2), register in op name/desc/compute switches,
   `ggml_graph_compute` n_tasks, `ggml_op_can_inplace`; Vulkan is safe: its
   `supports_op` returns false for unknown ops → the sched falls back to CPU.
8. `scripts/gen_synthetic_gguf.py` — `gen_<arch>()`; validation ladder:
   `make GGML_VULKAN=1 -j8` → unit tests → synthetic world1-vs-reference
   (`/usr/bin/llama-completion`; llama-cli always runs in conversation mode
   and applies the chat template) + world2-local + `tiny.sh` → real small
   model world1/world2/world2-cross/server → `./scripts/smoke/all.sh`
   (+ SRV1_SSH cross-machine) → docs → commit → ff-merge to `research` → push.
   The smoke scripts' `EXPECT` is overridable via env for models whose greedy
   output differs from the qwen2.5-0.5b reference (e.g. gemma3:
   `EXPECT='The capital of France is Paris.'`).
