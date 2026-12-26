#pragma once

#include "llama.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <type_traits>

// bump if necessary
#define LLAMA_MAX_LAYERS  512

// bump if necessary
#define LLAMA_MAX_EXPERTS 160  // DeepSeekV2

// used by llama_hparams::operator!=
inline bool is_float_close(float a, float b, float abs_tol) {
    // Check for non-negative tolerance
    if (abs_tol < 0.0) {
        throw std::invalid_argument("Tolerance must be non-negative");
    }

    // Exact equality check
    if (a == b) {
        return true;
    }

    // Check for infinities
    if (std::isinf(a) || std::isinf(b)) {
        return false;
    }

    // Regular comparison using the provided absolute tolerance
    return std::fabs(b - a) <= abs_tol;
}

struct llama_hparams {
    bool vocab_only;
    bool rope_finetuned;
    bool use_par_res;
    bool swin_norm;

    uint32_t n_vocab;
    uint32_t n_ctx_train; // context size the model was trained on
    uint32_t n_embd;
    uint32_t n_layer;
    uint32_t n_rot;
    uint32_t n_swa = 0; // sliding window attention (SWA)
    // per-layer SWA flag (for hybrid local/global attention patterns, e.g. gemma3)
    std::array<uint32_t, LLAMA_MAX_LAYERS> is_swa_impl = {};
    // different head size / rope dim for the full-attention vs SWA layers
    // (gemma4: n_embd_head_*_swa != 0 enables per-layer head dims)
    uint32_t n_embd_head_k_swa = 0;
    uint32_t n_embd_head_v_swa = 0;
    uint32_t n_rot_swa = 0;
    // gemma4 shared-KV layers: the first n_layer_kv_from_start layers own a KV
    // cache; the rest read the cache of layer kv_source_impl[il] (== il for own)
    int32_t  n_layer_kv_from_start = -1;
    std::array<uint32_t, LLAMA_MAX_LAYERS> kv_source_impl = {};
    // per-layer input embedding dim (gemma4 PLE); 0 = no PLE
    uint32_t n_embd_per_layer = 0;
    uint32_t n_embd_head_k; // dimension of keys (d_k). d_q is assumed to be the same, but there are n_head q heads, and only n_head_kv k-v heads
    uint32_t n_embd_head_v; // dimension of values (d_v) aka n_embd_head
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_vocab_type = 0; // for BERT-style token types
    uint32_t n_rel_attn_bkts = 0;

    std::array<uint32_t, LLAMA_MAX_LAYERS> n_head_arr;
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_head_kv_arr;
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_ff_arr;

    uint32_t n_layer_dense_lead = 0;
    uint32_t n_lora_q = 0;
    uint32_t n_lora_kv = 0;
    uint32_t n_ff_exp = 0;
    uint32_t n_ff_shexp = 0;
    uint32_t n_expert_shared = 0;
    float    expert_weights_scale = 0.0;

    float f_norm_eps;
    float f_norm_rms_eps;

    float f_attn_logit_softcapping = 50.0f;
    float f_final_logit_softcapping = 30.0f;

    // for RWKV
    uint32_t rescale_every_n_layers = 0;
    uint32_t time_mix_extra_dim = 0;
    uint32_t time_decay_extra_dim = 0;
    uint32_t wkv_head_size = 0;
    uint32_t token_shift_count = 1;

    float    rope_attn_factor = 1.0f;
    float    rope_freq_base_train;
    float    rope_freq_base_train_swa  = 10000.0f; // SWA layers may use a different rope base (gemma3)
    float    rope_freq_scale_train;
    uint32_t n_ctx_orig_yarn;
    float    rope_yarn_log_mul;

    // for State Space Models
    uint32_t ssm_d_conv  = 0;
    uint32_t ssm_d_inner = 0;
    uint32_t ssm_d_state = 0;
    uint32_t ssm_dt_rank = 0;
    uint32_t ssm_n_group = 0;
    bool ssm_dt_b_c_rms = false;

    // hybrid recurrent/attention layer mix (qwen35): bit per layer, 256 layers max
    uint64_t recr_mask[4] = {0, 0, 0, 0};

    // NextN/MTP draft layers reported inside block_count (qwen35 series); the
    // fork loads and executes only the trunk (n_layer - n_layer_nextn)
    uint32_t n_layer_nextn = 0;

    // mrope sections (t, h, w, e); all-zero means plain rope
    uint32_t rope_sections[4] = {0, 0, 0, 0};

    bool is_recr(uint32_t il) const { return (recr_mask[il >> 6] >> (il & 63)) & 1ull; }
    void set_recr(uint32_t il, bool v) {
        if (v) recr_mask[il >> 6] |=  (1ull << (il & 63));
        else   recr_mask[il >> 6] &= ~(1ull << (il & 63));
    }

    float f_clamp_kqv      = 0.0f;
    float f_max_alibi_bias = 0.0f;
    float f_logit_scale    = 0.0f;

    // Additional scale factors (Granite/Granite MoE)
    float f_residual_scale  = 0.0f;
    float f_embedding_scale = 0.0f;
    float f_attention_scale = 0.0f;

    bool causal_attn   = true;
    bool use_alibi     = false;
    bool attn_soft_cap = false;

    // needed by encoder-decoder models (e.g. T5, FLAN-T5)
    // ref: https://github.com/ggerganov/llama.cpp/pull/8141
    llama_token dec_start_token_id = LLAMA_TOKEN_NULL;

    enum llama_pooling_type      pooling_type            = LLAMA_POOLING_TYPE_NONE;
    enum llama_rope_type         rope_type               = LLAMA_ROPE_TYPE_NONE;
    enum llama_rope_scaling_type rope_scaling_type_train = LLAMA_ROPE_SCALING_TYPE_NONE;

    bool operator!=(const llama_hparams & other) const {
        if (this->vocab_only    != other.vocab_only)    return true;
        if (this->n_vocab       != other.n_vocab)       return true;
        if (this->n_ctx_train   != other.n_ctx_train)   return true;
        if (this->n_embd        != other.n_embd)        return true;
        if (this->n_layer       != other.n_layer)       return true;
        if (this->n_rot         != other.n_rot)         return true;
        if (this->n_swa         != other.n_swa)         return true;
        if (this->is_swa_impl   != other.is_swa_impl)   return true;
        if (this->n_embd_head_k_swa     != other.n_embd_head_k_swa)     return true;
        if (this->n_embd_head_v_swa     != other.n_embd_head_v_swa)     return true;
        if (this->n_rot_swa             != other.n_rot_swa)             return true;
        if (this->n_layer_kv_from_start != other.n_layer_kv_from_start) return true;
        if (this->kv_source_impl        != other.kv_source_impl)        return true;
        if (this->n_embd_per_layer      != other.n_embd_per_layer)      return true;
        if (this->n_embd_head_k != other.n_embd_head_k) return true;
        if (this->n_embd_head_v != other.n_embd_head_v) return true;
        if (this->n_expert      != other.n_expert)      return true;
        if (this->n_expert_used != other.n_expert_used) return true;

        if (this->n_head_arr    != other.n_head_arr)    return true;
        if (this->n_head_kv_arr != other.n_head_kv_arr) return true;
        if (this->n_ff_arr      != other.n_ff_arr)      return true;

        if (this->n_rel_attn_bkts    != other.n_rel_attn_bkts)    return true;
        if (this->n_layer_dense_lead != other.n_layer_dense_lead) return true;
        if (this->n_lora_q           != other.n_lora_q)           return true;
        if (this->n_lora_kv          != other.n_lora_kv)          return true;
        if (this->n_ff_exp           != other.n_ff_exp)           return true;
        if (this->n_ff_shexp         != other.n_ff_shexp)         return true;
        if (this->n_expert_shared    != other.n_expert_shared)    return true;

        if (this->rope_finetuned  != other.rope_finetuned)  return true;
        if (this->n_ctx_orig_yarn != other.n_ctx_orig_yarn) return true;

        if (this->ssm_d_conv  != other.ssm_d_conv)  return true;
        if (this->ssm_d_inner != other.ssm_d_inner) return true;
        if (this->ssm_d_state != other.ssm_d_state) return true;
        if (this->ssm_dt_rank != other.ssm_dt_rank) return true;
        if (this->ssm_n_group != other.ssm_n_group) return true;
        if (this->ssm_dt_b_c_rms != other.ssm_dt_b_c_rms) return true;

        for (int i = 0; i < 4; ++i) {
            if (this->recr_mask[i]     != other.recr_mask[i])     return true;
            if (this->rope_sections[i] != other.rope_sections[i]) return true;
        }

        if (this->n_layer_nextn != other.n_layer_nextn) return true;

        if (this->rescale_every_n_layers != other.rescale_every_n_layers) return true;
        if (this->time_mix_extra_dim     != other.time_mix_extra_dim)     return true;
        if (this->time_decay_extra_dim   != other.time_decay_extra_dim)   return true;
        if (this->wkv_head_size          != other.wkv_head_size)          return true;
        if (this->token_shift_count      != other.token_shift_count)      return true;

        if (this->dec_start_token_id != other.dec_start_token_id) return true;

        const float EPSILON = 1e-9f;

        if (!is_float_close(this->f_norm_eps,            other.f_norm_eps,            EPSILON)) return true;
        if (!is_float_close(this->f_norm_rms_eps,        other.f_norm_rms_eps,        EPSILON)) return true;
        if (!is_float_close(this->rope_attn_factor,      other.rope_attn_factor,      EPSILON)) return true;
        if (!is_float_close(this->rope_freq_base_train,  other.rope_freq_base_train,  EPSILON)) return true;
        if (!is_float_close(this->rope_freq_base_train_swa, other.rope_freq_base_train_swa, EPSILON)) return true;
        if (!is_float_close(this->rope_freq_scale_train, other.rope_freq_scale_train, EPSILON)) return true;
        if (!is_float_close(this->expert_weights_scale,  other.expert_weights_scale,  EPSILON)) return true;
        if (!is_float_close(this->rope_yarn_log_mul,     other.rope_yarn_log_mul,     EPSILON)) return true;
        if (!is_float_close(this->f_residual_scale,      other.f_residual_scale,      EPSILON)) return true;
        if (!is_float_close(this->f_embedding_scale,     other.f_embedding_scale,     EPSILON)) return true;
        if (!is_float_close(this->f_attention_scale,     other.f_attention_scale,     EPSILON)) return true;

        return false;
    }

    // if is_swa_impl[il] == 1, then layer il uses sliding window attention;
    // by default, all layers are dense
    // ref: upstream llama.cpp llama_hparams::set_swa_pattern()
    //   dense_first == false: layers il % n_pattern < n_pattern - 1 are SWA
    //     (gemma3 pattern 6: 5 local + 1 global per block)
    //   dense_first == true:  layers il % n_pattern != 0 are SWA
    void set_swa_pattern(uint32_t n_pattern, bool dense_first = false) {
        if (dense_first) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                is_swa_impl[il] = n_pattern == 0 || (il % n_pattern != 0);
            }
        } else {
            for (uint32_t il = 0; il < n_layer; ++il) {
                is_swa_impl[il] = n_pattern == 0 || (il % n_pattern < (n_pattern - 1));
            }
        }

        for (uint32_t il = n_layer; il < LLAMA_MAX_LAYERS; ++il) {
            is_swa_impl[il] = false;
        }
    }

    bool is_swa(uint32_t il) const {
        return is_swa_impl[il] != 0;
    }

    uint32_t n_head(uint32_t il = 0) const {
        if (il < n_layer) {
            return n_head_arr[il];
        }

        GGML_ABORT("fatal error");
    }

    uint32_t n_head_kv(uint32_t il = 0) const {
        if (il < n_layer) {
            return n_head_kv_arr[il];
        }

        GGML_ABORT("fatal error");
    }

    uint32_t n_ff(uint32_t il = 0) const {
        if (il < n_layer) {
            return n_ff_arr[il];
        }

        GGML_ABORT("fatal error");
    }

    uint32_t n_gqa(uint32_t il = 0) const {
        const uint32_t n_head    = this->n_head(il);
        const uint32_t n_head_kv = this->n_head_kv(il);

        if (n_head_kv == 0) {
            return 0;
        }

        return n_head/n_head_kv;
    }

    // per-layer head dims / rope dims (gemma4: SWA layers use the *_swa sizes)
    uint32_t n_embd_head_k_at(uint32_t il) const {
        if (n_embd_head_k_swa != 0 && is_swa(il)) {
            return n_embd_head_k_swa;
        }
        return n_embd_head_k;
    }
    uint32_t n_embd_head_v_at(uint32_t il) const {
        if (n_embd_head_v_swa != 0 && is_swa(il)) {
            return n_embd_head_v_swa;
        }
        return n_embd_head_v;
    }
    uint32_t n_rot_at(uint32_t il) const {
        if (n_rot_swa != 0 && is_swa(il)) {
            return n_rot_swa;
        }
        return n_rot;
    }

    // shared-KV (gemma4): does layer il own a KV cache, and if not, which
    // layer's cache does it read? (has_kv == true / il for all other archs)
    bool has_kv(uint32_t il) const {
        return kv_source(il) == il;
    }
    uint32_t kv_source(uint32_t il) const {
        if (n_layer_kv_from_start < 0) {
            return il; // no shared-KV scheme: every layer owns its cache
        }
        if (il < n_layer) {
            return kv_source_impl[il];
        }
        return il;
    }

    uint32_t n_embd_k_gqa(uint32_t il = 0) const { // dimension of key embeddings across all k-v heads
        const uint32_t n_head_kv = this->n_head_kv(il);

        return n_embd_head_k_at(il) * n_head_kv;
    }

    uint32_t n_embd_v_gqa(uint32_t il = 0) const { // dimension of value embeddings across all k-v heads
        const uint32_t n_head_kv = this->n_head_kv(il);

        return n_embd_head_v_at(il) * n_head_kv;
    }

    uint32_t n_embd_k_s() const { // dimension of the rolling state embeddings
        // corresponds to Mamba's conv_states size or RWKV's token_shift states size
        if (wkv_head_size != 0) {
            // for RWKV models (token_shift_count = 2 for classic RWKV6,
            // 1 for the Qwen2 variant with a single token shift)
            return token_shift_count * n_embd;
        } else {
            // TODO: maybe support other convolution strides than 1
            // NOTE: since the first column of the conv_state is shifted out each time, it's not actually needed
            // upstream n_embd_r(): qwen35's gated delta net conv state spans
            // key_dim*2 + value_dim = ssm_d_inner + 2*ssm_n_group*ssm_d_state
            // channels (mamba and friends leave ssm_n_group = 0, so the term vanishes)
            return (ssm_d_conv > 0 ? ssm_d_conv - 1 : 0) * (ssm_d_inner + 2*ssm_n_group*ssm_d_state);
        }
    }

    uint32_t n_embd_v_s() const { // dimension of the recurrent state embeddings
        if (wkv_head_size != 0) {
            // corresponds to RWKV's wkv_states size
            return n_embd * wkv_head_size;
        } else {
            // corresponds to Mamba's ssm_states size
            return ssm_d_state * ssm_d_inner;
        }
    }
};

static_assert(std::is_trivially_copyable<llama_hparams>::value, "llama_hparams must be trivially copyable");
