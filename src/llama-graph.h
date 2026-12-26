#pragma once

#include "llama-impl.h"

#include "llama-arch.h"
#include "llama-adapter.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-context.h"
#include "llama-dist.h"
#include "llama-hparams.h"
#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-ubatch.h"
#include "llama-vocab.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

//
// llm_build
//
// the graph-building context plus the shared tensor helpers used by the
// per-architecture build_* methods (src/models/*.cpp). extracted from
// llama.cpp: declarations live here, definitions live in llama-graph.cpp
// and in the model files
//

using llm_build_cb = std::function<void(struct ggml_tensor * cur, const char * name, int nl)>;

enum llm_ffn_op_type {
    LLM_FFN_SILU,
    LLM_FFN_GELU,
    LLM_FFN_RELU,
    LLM_FFN_RELU_SQR,
    LLM_FFN_SWIGLU,
};

enum llm_ffn_gate_type {
    LLM_FFN_SEQ,
    LLM_FFN_PAR, // ffn_gate is parallel to ffn_up
};

enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
};

//
// build helpers (defined in llama-graph.cpp)
//

struct ggml_tensor * llm_build_inp_embd(
        struct ggml_context * ctx,
       struct llama_context & lctx,
        const llama_hparams & hparams,
         const llama_ubatch & batch,
         struct ggml_tensor * tok_embd,
         const llm_build_cb & cb);

void llm_build_kv_store(
        struct ggml_context * ctx,
        const llama_hparams & hparams,
        const llama_cparams & cparams,
       const llama_kv_cache & kv,
         struct ggml_cgraph * graph,
         struct ggml_tensor * k_cur,
         struct ggml_tensor * v_cur,
                    int32_t   n_tokens,
                    int32_t   kv_head,
         const llm_build_cb & cb,
                    int       il,
         struct ggml_tensor * k_idxs = nullptr,
         struct ggml_tensor * v_idxs = nullptr);

struct ggml_tensor * llm_build_lora_mm(
        struct llama_context & lctx,
         struct ggml_context * ctx0,
          struct ggml_tensor * w,
          struct ggml_tensor * cur);

struct ggml_tensor * llm_build_lora_mm_id(
        struct llama_context & lctx,
         struct ggml_context * ctx0,
          struct ggml_tensor * w,   // struct ggml_tensor * as
          struct ggml_tensor * cur, // struct ggml_tensor * b
          struct ggml_tensor * ids);

struct ggml_tensor * llm_build_norm(
        struct ggml_context * ctx,
         struct ggml_tensor * cur,
        const llama_hparams & hparams,
         struct ggml_tensor * mw,
         struct ggml_tensor * mb,
              llm_norm_type   type,
         const llm_build_cb & cb,
                        int   il);

struct ggml_tensor * llm_build_ffn(
        struct ggml_context * ctx,
       struct llama_context & lctx,
         struct ggml_tensor * cur,
         struct ggml_tensor * up,
         struct ggml_tensor * up_b,
         struct ggml_tensor * up_s,
         struct ggml_tensor * gate,
         struct ggml_tensor * gate_b,
         struct ggml_tensor * gate_s,
         struct ggml_tensor * down,
         struct ggml_tensor * down_b,
         struct ggml_tensor * down_s,
         struct ggml_tensor * act_scales,
            llm_ffn_op_type   type_op,
          llm_ffn_gate_type   type_gate,
         const llm_build_cb & cb,
                        int   il);

struct ggml_tensor * llm_build_moe_ffn(
        struct ggml_context * ctx,
       struct llama_context & lctx,
         struct ggml_tensor * cur,
         struct ggml_tensor * gate_inp,
         struct ggml_tensor * up_exps,
         struct ggml_tensor * gate_exps,
         struct ggml_tensor * down_exps,
                    int64_t   n_expert,
                    int64_t   n_expert_used,
            llm_ffn_op_type   type_op,
                       bool   norm_w,
                       bool   scale_w,
                      float   w_scale,
         const llm_build_cb & cb,
                        int   il);

struct ggml_tensor * llm_build_kqv(
        struct ggml_context * ctx,
       struct llama_context & lctx,
       const llama_kv_cache & kv,
         struct ggml_cgraph * graph,
         struct ggml_tensor * wo,
         struct ggml_tensor * wo_b,
         struct ggml_tensor * q_cur,
         struct ggml_tensor * kq_mask,
                    int32_t   n_tokens,
                    int32_t   n_kv,
                    float     kq_scale,
         const llm_build_cb & cb,
                    int       il,
                    int       il_kv = -1);

// can this model+cache use the dynamic (index-input) KV store? also queried by
// llama_decode_internal to decide whether decode graphs can be replayed
bool llama_dyn_kv_store_supported(const llama_model & model, const llama_kv_cache & kv, int64_t * n_v_gqa_out = nullptr);

struct ggml_tensor * llm_build_kv(
        struct ggml_context * ctx,
       struct llama_context & lctx,
       const llama_kv_cache & kv,
         struct ggml_cgraph * graph,
         struct ggml_tensor * wo,
         struct ggml_tensor * wo_b,
         struct ggml_tensor * k_cur,
         struct ggml_tensor * v_cur,
         struct ggml_tensor * q_cur,
         struct ggml_tensor * kq_mask,
                    int32_t   n_tokens,
                    int32_t   kv_head,
                    int32_t   n_kv,
                    float     kq_scale,
         const llm_build_cb & cb,
                    int       il,
         struct ggml_tensor * k_idxs = nullptr,
         struct ggml_tensor * v_idxs = nullptr,
                    int       il_kv = -1);

struct ggml_tensor * llm_build_copy_mask_state(
        struct ggml_context * ctx,
         struct ggml_cgraph * graph,
         struct ggml_tensor * s,
         struct ggml_tensor * state_copy,
         struct ggml_tensor * state_mask,
                    int32_t   n_state,
                    int32_t   kv_size,
                    int32_t   kv_head,
                    int32_t   n_kv,
                    int32_t   n_seqs);

struct ggml_tensor * llm_build_mamba(
        struct ggml_context * ctx,
       struct llama_context & lctx,
         const llama_ubatch & batch,
         struct ggml_cgraph * graph,
         struct ggml_tensor * cur,
         struct ggml_tensor * state_copy,
         struct ggml_tensor * state_mask,
                    int32_t   kv_head,
                    int32_t   n_kv,
         const llm_build_cb & cb,
                    int       il);

struct ggml_tensor * llm_build_rwkv6_time_mix(
        struct llama_context & lctx,
        struct ggml_context * ctx,
        const struct llama_layer * layer,
        struct ggml_tensor * cur,
        struct ggml_tensor * x_prev,
        struct ggml_tensor ** wkv_state);

struct ggml_tensor * llm_build_rwkv6_channel_mix(
        struct llama_context & lctx,
        struct ggml_context * ctx,
        const struct llama_layer * layer,
        struct ggml_tensor * cur,
        struct ggml_tensor * x_prev);

struct llm_build_context {
    const llama_model    & model;
          llama_context  & lctx;
    const llama_hparams  & hparams;
    const llama_cparams  & cparams;
    const llama_ubatch   & batch;
    const llama_kv_cache & kv_self;

    const int64_t n_embd;
    const int64_t n_layer;
    const int64_t n_rot;
    const int64_t n_ctx;       // user-specified context size (can be different from n_ctx_train)
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_embd_head_k;
    const int64_t n_embd_k_gqa;
    const int64_t n_embd_head_v;
    const int64_t n_embd_v_gqa;
    const int64_t n_expert;
    const int64_t n_expert_used;

    const float freq_base;
    const float freq_scale;
    const float ext_factor;
    const float attn_factor;
    const float beta_fast;
    const float beta_slow;
    const float norm_eps;
    const float norm_rms_eps;

    const int32_t n_tokens;
    const int32_t n_kv;     // size of KV cache to consider (n_kv <= kv_self.size)
    const int32_t n_outputs;
    const int32_t n_outputs_enc;
    const int32_t kv_head;  // index of where we store new KV data in the cache
    const int32_t n_ctx_orig;

    // hybrid recurrent/attention models (qwen35): head/cell index and count of
    // the recurrent-state cache (kv_recur); equals kv_self for other models
    const llama_kv_cache & kv_recur;
    const int32_t n_kv_recr;
    const int32_t kv_head_recr;

    const bool flash_attn;

    const enum llama_pooling_type pooling_type;
    const enum llama_rope_type    rope_type;

    const llm_build_cb & cb;

    std::vector<uint8_t> & buf_compute_meta;

    struct ggml_context * ctx0 = nullptr;

    // TODO: consider making the entire interface noexcept
    llm_build_context(
        llama_context  & lctx,
    const llama_ubatch & batch,
    const llm_build_cb & cb,
                  bool   worst_case);

    void init();

    void free();

    struct ggml_cgraph * build_k_shift();

    struct ggml_cgraph * build_defrag(const std::vector<uint32_t> & ids);

    struct ggml_tensor * build_inp_pos();

    struct ggml_tensor * llm_build_backend_embd(
        struct ggml_context * ctx,
           struct llama_context & lctx,
            const llama_hparams & hparams,
            const llama_ubatch  & batch,
            const llm_build_cb  & cb);

    struct ggml_tensor * llm_build_out_embd(
        struct ggml_context * ctx,
           struct llama_context & lctx,
            const llama_hparams & hparams,
            const llm_build_cb  & cb);

    struct ggml_tensor * build_rope_factors(int il);

    struct ggml_tensor * build_inp_out_ids();

    struct ggml_tensor * build_inp_KQ_mask(bool causal = true);

    struct ggml_tensor * build_inp_KQ_mask_swa(bool causal = true);

    struct ggml_tensor * build_inp_mean();

    struct ggml_tensor * build_inp_cls();

    struct ggml_tensor * build_inp_s_copy();

    struct ggml_tensor * build_inp_s_mask();

    // dynamic KV store index inputs (graph reuse); only built when the model
    // opts in (currently the hybrid qwen35/qwen35moe attention layers)
    struct ggml_tensor * build_inp_k_idxs();

    struct ggml_tensor * build_inp_v_idxs();

    // F32/F16 cache + uniform per-layer V width + supported arch
    bool use_dyn_kv_store() const;

    int64_t dyn_v_gqa_max() const;

    struct ggml_cgraph * append_pooling(struct ggml_cgraph * gf);

    struct ggml_tensor * llm_build_pos_bucket(bool causal);

    struct ggml_tensor * llm_build_pos_bias(struct ggml_tensor * pos_bucket, struct ggml_tensor * attn_rel_b);

    struct ggml_tensor * llm_build_inp_embd_enc();

    struct ggml_tensor * llm_build_inp_KQ_mask_cross();

    std::vector<ggml_cgraph *> build_llama();

    struct ggml_cgraph * build_baichuan();

    struct ggml_cgraph * build_xverse();

    struct ggml_cgraph * build_falcon();

    struct ggml_cgraph * build_grok();

    struct ggml_cgraph * build_dbrx();

    struct ggml_cgraph * build_starcoder();

    struct ggml_cgraph * build_refact();

    struct ggml_cgraph * build_bert();

    struct ggml_cgraph * build_bloom();

    struct ggml_cgraph * build_mpt();

    struct ggml_cgraph * build_stablelm();

    // Qwen v1: windowed variant modeled on build_qwen2(), with fused qkv.
    std::vector<ggml_cgraph *> build_qwen();

    // Qwen3 (dense): windowed variant modeled on build_qwen2() with QK-norm
    // and no attention biases. Based on upstream llama.cpp PR #12828.
    std::vector<ggml_cgraph *> build_qwen3();

    std::vector<ggml_cgraph *> build_qwen2();

    // Qwen3MoE: windowed variant of build_qwen3() with an MoE feed-forward.
    std::vector<ggml_cgraph *> build_qwen3moe();

    // Qwen2MoE: windowed variant of build_qwen2() with an MoE feed-forward
    // (routed experts + sigmoid-gated shared expert).
    std::vector<ggml_cgraph *> build_qwen2moe();

    // Gemma3: windowed variant modeled on build_qwen3() with QK-norm,
    // post-norms, GELU FFN and hybrid local/global (SWA) attention.
    std::vector<ggml_cgraph *> build_gemma3();
    std::vector<ggml_cgraph *> build_gemma4();

    struct ggml_cgraph * build_phi2();

    struct ggml_cgraph * build_phi3();


    struct ggml_cgraph * build_plamo();

    struct ggml_cgraph * build_gpt2();

    struct ggml_cgraph * build_codeshell();

    struct ggml_cgraph * build_orion();

    struct ggml_cgraph * build_internlm2();

    // ref: https://arxiv.org/abs/2203.03466
    //      https://github.com/ggerganov/llama.cpp/issues/5276#issuecomment-1925774738
    // based on the original build_llama() function
    struct ggml_cgraph * build_minicpm();

    struct ggml_cgraph * build_minicpm3();

    struct ggml_cgraph * build_gemma();

    struct ggml_cgraph * build_gemma2();


    struct ggml_cgraph * build_starcoder2();

    struct ggml_cgraph * build_mamba();

    struct ggml_cgraph * build_command_r();

    // ref: https://allenai.org/olmo
    // based on the original build_llama() function, changes:
    //   * non-parametric layer norm
    //   * clamp qkv
    //   * removed bias
    //   * removed MoE
    struct ggml_cgraph * build_olmo();

    // based on the build_qwen2moe() function, changes:
    //   * removed shared experts
    //   * removed bias
    //   * added q, k norm
    struct ggml_cgraph * build_olmoe();

    struct ggml_cgraph * build_openelm();

    struct ggml_cgraph * build_gptneox();

    struct ggml_cgraph * build_arctic();

    struct ggml_cgraph * build_deepseek2();

    struct ggml_cgraph * build_bitnet();

    struct ggml_cgraph * build_t5_encoder();

    struct ggml_cgraph * build_t5_decoder();

    struct ggml_cgraph * build_jais();

    struct ggml_cgraph * build_chatglm();

    struct ggml_cgraph * build_nemotron();

    struct ggml_cgraph * build_exaone();

    ggml_cgraph * build_rwkv6();

        // RWKV6-Qwen2: windowed variant modeled on build_rwkv6(), with RMS norms,
    // a single token shift, a gated-linear-attention time-mix and a swiglu FFN.
    std::vector<ggml_cgraph *> build_rwkv6qwen2();

    std::vector<ggml_cgraph *> build_qwen35();
    std::vector<ggml_cgraph *> build_qwen35moe();
    std::vector<ggml_cgraph *> build_qwen35_impl(bool is_moe);

    // ref: https://github.com/facebookresearch/chameleon
    // based on the original build_llama() function, changes:
    //   * qk-norm
    //   * swin-norm
    //   * removed bias
    //   * removed MoE
    struct ggml_cgraph * build_chameleon();
};

