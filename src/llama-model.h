#pragma once

#include "llama-impl.h"

#include "llama-arch.h"
#include "llama-hparams.h"
#include "llama-mmap.h"
#include "llama-vocab.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

//
// model types
//
// extracted from llama.cpp. llama_lora_adapter is only referenced through
// pointers here, so a forward declaration is enough - the definition lives in
// llama-adapter.h, which includes this header
//

struct llama_lora_adapter;
struct llama_model_loader;

enum e_model {
    MODEL_UNKNOWN,
    MODEL_14M,
    MODEL_17M,
    MODEL_22M,
    MODEL_33M,
    MODEL_60M,
    MODEL_70M,
    MODEL_80M,
    MODEL_109M,
    MODEL_137M,
    MODEL_160M,
    MODEL_220M,
    MODEL_250M,
    MODEL_270M,
    MODEL_335M,
    MODEL_410M,
    MODEL_450M,
    MODEL_770M,
    MODEL_780M,
    MODEL_0_5B,
    MODEL_1B,
    MODEL_1_3B,
    MODEL_1_4B,
    MODEL_1_5B,
    MODEL_1_6B,
    MODEL_2B,
    MODEL_2_8B,
    MODEL_3B,
    MODEL_4B,
    MODEL_6B,
    MODEL_6_9B,
    MODEL_7B,
    MODEL_8B,
    MODEL_9B,
    MODEL_11B,
    MODEL_12B,
    MODEL_13B,
    MODEL_14B,
    MODEL_15B,
    MODEL_16B,
    MODEL_20B,
    MODEL_30B,
    MODEL_32B,
    MODEL_34B,
    MODEL_35B,
    MODEL_40B,
    MODEL_65B,
    MODEL_70B,
    MODEL_236B,
    MODEL_314B,
    MODEL_SMALL,
    MODEL_MEDIUM,
    MODEL_LARGE,
    MODEL_XL,
    MODEL_A1_7B,
    MODEL_A2_7B,
    MODEL_8x7B,
    MODEL_8x22B,
    MODEL_16x12B,
    MODEL_10B_128x3_66B,
    MODEL_57B_A14B,
    MODEL_27B,
};

// TODO: separate into "llama_layer_enc" and "llama_layer_dec"
// TODO: separate into "llama_layer_enc" and "llama_layer_dec"
struct llama_layer {
    // normalization
    struct ggml_tensor * attn_norm;
    struct ggml_tensor * attn_norm_b;
    struct ggml_tensor * attn_norm_2;
    struct ggml_tensor * attn_norm_2_b;
    struct ggml_tensor * attn_q_norm;
    struct ggml_tensor * attn_q_norm_b;
    struct ggml_tensor * attn_k_norm;
    struct ggml_tensor * attn_k_norm_b;
    struct ggml_tensor * attn_out_norm;
    struct ggml_tensor * attn_out_norm_b;
    struct ggml_tensor * attn_q_a_norm;
    struct ggml_tensor * attn_kv_a_norm;
    struct ggml_tensor * attn_sub_norm;
    struct ggml_tensor * attn_post_norm;
    struct ggml_tensor * ffn_sub_norm;
    struct ggml_tensor * attn_norm_cross;
    struct ggml_tensor * attn_norm_enc;

    // attention
    struct ggml_tensor * wq;
    struct ggml_tensor * wk;
    struct ggml_tensor * wv;
    struct ggml_tensor * wo;
    struct ggml_tensor * wqkv;
    struct ggml_tensor * wq_a;
    struct ggml_tensor * wq_b;
    struct ggml_tensor * wkv_a_mqa;
    struct ggml_tensor * wkv_b;
    struct ggml_tensor * wq_cross;
    struct ggml_tensor * wk_cross;
    struct ggml_tensor * wv_cross;
    struct ggml_tensor * wo_cross;
    struct ggml_tensor * wq_enc;
    struct ggml_tensor * wk_enc;
    struct ggml_tensor * wv_enc;
    struct ggml_tensor * wo_enc;

    // attention bias
    struct ggml_tensor * bq;
    struct ggml_tensor * bk;
    struct ggml_tensor * bv;
    struct ggml_tensor * bo;
    struct ggml_tensor * bqkv;

    // relative position bias
    struct ggml_tensor * attn_rel_b;
    struct ggml_tensor * attn_rel_b_enc;
    struct ggml_tensor * attn_rel_b_cross;

    // normalization
    struct ggml_tensor * ffn_norm;
    struct ggml_tensor * ffn_norm_b;
    struct ggml_tensor * ffn_post_norm;
    struct ggml_tensor * layer_out_norm;
    struct ggml_tensor * layer_out_norm_b;
    struct ggml_tensor * ffn_norm_exps;
    struct ggml_tensor * ffn_norm_enc;

    // ff
    struct ggml_tensor * ffn_gate; // w1
    struct ggml_tensor * ffn_down; // w2
    struct ggml_tensor * ffn_up;   // w3
    struct ggml_tensor * ffn_gate_enc;
    struct ggml_tensor * ffn_down_enc;
    struct ggml_tensor * ffn_up_enc;

    // ff MoE
    struct ggml_tensor * ffn_gate_inp;
    struct ggml_tensor * ffn_gate_exps;
    struct ggml_tensor * ffn_down_exps;
    struct ggml_tensor * ffn_up_exps ;

    // ff shared expert (shexp)
    struct ggml_tensor * ffn_gate_inp_shexp;
    struct ggml_tensor * ffn_gate_shexp;
    struct ggml_tensor * ffn_down_shexp;
    struct ggml_tensor * ffn_up_shexp;

    // ff bias
    struct ggml_tensor * ffn_gate_b = nullptr;
    struct ggml_tensor * ffn_down_b = nullptr; // b2
    struct ggml_tensor * ffn_up_b   = nullptr; // b3
    struct ggml_tensor * ffn_act;

    // mamba proj
    struct ggml_tensor * ssm_in;
    struct ggml_tensor * ssm_x;
    struct ggml_tensor * ssm_dt;
    struct ggml_tensor * ssm_out;

    // mamba
    struct ggml_tensor * ssm_conv1d;
    struct ggml_tensor * ssm_a;
    struct ggml_tensor * ssm_d;

    // qwen35 gated delta net (linear attention)
    struct ggml_tensor * wqkv_gate;       // separate z/gate projection (when fused attn_qkvz is absent)
    struct ggml_tensor * ssm_beta;
    struct ggml_tensor * ssm_alpha;
    struct ggml_tensor * ssm_beta_alpha_cat; // fused beta+alpha projection
    struct ggml_tensor * ssm_norm;           // gated RMS norm over value heads

    // mamba bias
    struct ggml_tensor * ssm_conv1d_b;
    struct ggml_tensor * ssm_dt_b;

    // gemma4 per-layer input (PLE) + per-layer output scale
    struct ggml_tensor * per_layer_inp_gate;  // blk.%d.inp_gate
    struct ggml_tensor * per_layer_proj;      // blk.%d.proj
    struct ggml_tensor * per_layer_post_norm; // blk.%d.post_norm
    struct ggml_tensor * layer_out_scale;     // blk.%d.layer_output_scale

    // rwkv
    struct ggml_tensor * time_mix_w1;
    struct ggml_tensor * time_mix_w2;
    struct ggml_tensor * time_mix_lerp_x;
    struct ggml_tensor * time_mix_lerp_w;
    struct ggml_tensor * time_mix_lerp_k;
    struct ggml_tensor * time_mix_lerp_v;
    struct ggml_tensor * time_mix_lerp_r;
    struct ggml_tensor * time_mix_lerp_g;
    struct ggml_tensor * time_mix_lerp_fused;

    struct ggml_tensor * time_mix_first;
    struct ggml_tensor * time_mix_decay;
    struct ggml_tensor * time_mix_decay_w1;
    struct ggml_tensor * time_mix_decay_w2;
    struct ggml_tensor * time_mix_key;
    struct ggml_tensor * time_mix_value;
    struct ggml_tensor * time_mix_receptance;
    struct ggml_tensor * time_mix_gate;
    struct ggml_tensor * time_mix_key_b;
    struct ggml_tensor * time_mix_value_b;
    struct ggml_tensor * time_mix_receptance_b;

    struct ggml_tensor * time_mix_ln;
    struct ggml_tensor * time_mix_ln_b;
    struct ggml_tensor * time_mix_output;

    struct ggml_tensor * channel_mix_lerp_k;
    struct ggml_tensor * channel_mix_lerp_r;

    struct ggml_tensor * channel_mix_key;
    struct ggml_tensor * channel_mix_receptance;
    struct ggml_tensor * channel_mix_value;

    // long rope factors
    struct ggml_tensor * rope_long  = nullptr;
    struct ggml_tensor * rope_short = nullptr;
    struct ggml_tensor * rope_freqs = nullptr;

    // bitnet scale
    struct ggml_tensor * wq_scale;
    struct ggml_tensor * wk_scale;
    struct ggml_tensor * wv_scale;
    struct ggml_tensor * wo_scale;
    struct ggml_tensor * ffn_gate_scale;
    struct ggml_tensor * ffn_up_scale;
    struct ggml_tensor * ffn_down_scale;
};

struct llama_control_vector {
    std::vector<struct ggml_tensor *> tensors; // per layer
    std::vector<struct ggml_context *> ctxs;
    std::vector<ggml_backend_buffer_t> bufs;

    int32_t layer_start = -1;
    int32_t layer_end   = -1;

    struct ggml_tensor * tensor_for(int il) const {
        if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
            return nullptr;
        }
        return tensors[il];
    }

    struct ggml_tensor * apply_to(struct ggml_context * ctx, struct ggml_tensor * cur, int  il) const {
        ggml_tensor * layer_dir = tensor_for(il);
        if (layer_dir != nullptr) {
            cur = ggml_add(ctx, cur, layer_dir);
        }
        return cur;
    }

    ~llama_control_vector() {
        for (struct ggml_context * ctx : ctxs) {
            ggml_free(ctx);
        }
        for (ggml_backend_buffer_t buf : bufs) {
            ggml_backend_buffer_free(buf);
        }
    }
};

struct llama_model {
    e_model     type  = MODEL_UNKNOWN;
    llm_arch    arch  = LLM_ARCH_UNKNOWN;
    llama_ftype ftype = LLAMA_FTYPE_ALL_F32;

    std::string name = "n/a";

    llama_hparams hparams = {};
    llama_vocab   vocab;

    // TODO: should init all tensors to nullptr
    struct ggml_tensor * tok_embd   = nullptr;
    struct ggml_tensor * type_embd  = nullptr;
    struct ggml_tensor * pos_embd   = nullptr;
    struct ggml_tensor * tok_norm   = nullptr;
    struct ggml_tensor * tok_norm_b = nullptr;

    struct ggml_tensor * output_norm     = nullptr;
    struct ggml_tensor * output_norm_b   = nullptr;
    struct ggml_tensor * output          = nullptr;
    struct ggml_tensor * output_b        = nullptr;
    struct ggml_tensor * output_norm_enc = nullptr;

    // gemma4 per-layer input (PLE) tables - model-level, read lazily by row
    struct ggml_tensor * per_layer_tok_embd   = nullptr; // [ple*n_layer, n_vocab]
    struct ggml_tensor * per_layer_model_proj = nullptr; // [n_embd, ple*n_layer]
    struct ggml_tensor * per_layer_proj_norm  = nullptr; // [ple]

    // classifier
    struct ggml_tensor * cls       = nullptr;
    struct ggml_tensor * cls_b     = nullptr;
    struct ggml_tensor * cls_out   = nullptr;
    struct ggml_tensor * cls_out_b = nullptr;

    std::vector<llama_layer> layers;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    llama_split_mode split_mode;
    int main_gpu;
    int n_gpu_layers;

    // list of devices used in this model
    std::vector<ggml_backend_dev_t> devices;

    std::vector<std::string> rpc_servers;

    // layer -> buffer type mapping
    struct layer_buft {
        layer_buft() : buft_matrix(nullptr), buft(nullptr) {}
        layer_buft(ggml_backend_buffer_type_t matrix) : buft_matrix(matrix), buft(matrix) {}
        layer_buft(ggml_backend_buffer_type_t matrix, ggml_backend_buffer_type_t other) : buft_matrix(matrix), buft(other) {}

        ggml_backend_buffer_type_t buft_matrix; // matrices only - used by split buffers and backends that support only matrix multiplication
        ggml_backend_buffer_type_t buft;        // everything else
    };

    layer_buft buft_input;
    layer_buft buft_output;
    std::vector<layer_buft> buft_layer;

    // contexts where the model tensors metadata is stored
    std::vector<struct ggml_context *> ctxs;

    // the model memory buffers for the tensor data
    std::vector<ggml_backend_buffer_t> bufs;

    // model memory mapped files
    llama_mmaps mappings;

    // objects representing data potentially being locked in memory
    llama_mlocks mlock_bufs;
    llama_mlocks mlock_mmaps;

    // for quantize-stats only
    std::vector<std::pair<std::string, struct ggml_tensor *>> tensors_by_name;

    int64_t t_load_us = 0;
    int64_t t_start_us = 0;

    // keep track of loaded lora adapters
    std::set<struct llama_lora_adapter *> lora_adapters;

    ~llama_model() {
        for (struct ggml_context * ctx : ctxs) {
            ggml_free(ctx);
        }
        for (ggml_backend_buffer_t buf : bufs) {
            ggml_backend_buffer_free(buf);
        }
        while (!lora_adapters.empty()) {
            llama_lora_adapter_free(*lora_adapters.begin());
        }
    }
};

// the graph-builder context needs a per-model node budget (defined in llama.cpp
// for now, it moves with llama-model.cpp)
size_t llama_model_max_nodes(const llama_model & model);

//
// model metadata names and the loading entry points (llama-model.cpp).
// llama.cpp still calls a few of them from llama_quantize and
// llama_model_n_flops, so they are no longer static
//

int                       llama_get_device_count(const llama_model & model);
ggml_backend_buffer_type_t llama_default_buffer_type_cpu(const llama_model & model, bool host_buffer);
ggml_backend_buffer_type_t llama_default_buffer_type_offload(const llama_model & model, int device);

const char * llama_model_arch_name(llm_arch arch);
std::string  llama_model_ftype_name(llama_ftype ftype);
const char * llama_model_type_name(e_model type);

void llm_load_arch(llama_model_loader & ml, llama_model & model);
void llm_load_hparams(llama_model_loader & ml, llama_model & model);

// per-architecture tensor loaders, shared with llama_model_n_flops
using llama_ctx_map = std::map<ggml_backend_buffer_type_t, ggml_context *>;

void llm_load_llama_tensors(
        llama_model_loader & ml,
        llama_model        & model,
        llama_ctx_map      & ctx_map,
        uint32_t             n_world,
        uint32_t             my_rank,
        const uint32_t     * n_layer_window,
        bool               * use_mmap_buffer,
        bool                 set_needed);

void llm_load_rwkv6qwen2_tensors(
        llama_model_loader & ml,
        llama_model        & model,
        llama_ctx_map      & ctx_map,
        uint32_t             n_world,
        uint32_t             my_rank,
        const uint32_t     * n_layer_window,
        bool                 set_needed);

void llm_load_qwen_tensors(
        llama_model_loader & ml,
        llama_model        & model,
        llama_ctx_map      & ctx_map,
        uint32_t             n_world,
        uint32_t             my_rank,
        const uint32_t     * n_layer_window,
        bool                 set_needed);

void llm_load_qwen2_tensors(
        llama_model_loader & ml,
        llama_model        & model,
        llama_ctx_map      & ctx_map,
        uint32_t             n_world,
        uint32_t             my_rank,
        const uint32_t     * n_layer_window,
        bool                 set_needed);

void llm_load_qwen2moe_tensors(
        llama_model_loader & ml,
        llama_model        & model,
        llama_ctx_map      & ctx_map,
        uint32_t             n_world,
        uint32_t             my_rank,
        const uint32_t     * n_layer_window,
        bool                 set_needed);

void llm_load_qwen3_tensors(
        llama_model_loader & ml,
        llama_model        & model,
        llama_ctx_map      & ctx_map,
        uint32_t             n_world,
        uint32_t             my_rank,
        const uint32_t     * n_layer_window,
        bool                 set_needed);

void llm_load_qwen3moe_tensors(
        llama_model_loader & ml,
        llama_model        & model,
        llama_ctx_map      & ctx_map,
        uint32_t             n_world,
        uint32_t             my_rank,
        const uint32_t     * n_layer_window,
        bool                 set_needed);

void llm_load_qwen35_tensors(
        llama_model_loader & ml,
        llama_model        & model,
        llama_ctx_map      & ctx_map,
        uint32_t             n_world,
        uint32_t             my_rank,
        const uint32_t     * n_layer_window,
        bool                 set_needed,
        bool                 is_moe = false);

void llm_load_gemma3_tensors(
        llama_model_loader & ml,
        llama_model        & model,
        llama_ctx_map      & ctx_map,
        uint32_t             n_world,
        uint32_t             my_rank,
        const uint32_t     * n_layer_window,
        bool                 set_needed);

void llm_load_gemma4_tensors(
        llama_model_loader & ml,
        llama_model        & model,
        llama_ctx_map      & ctx_map,
        uint32_t             n_world,
        uint32_t             my_rank,
        const uint32_t     * n_layer_window,
        bool                 set_needed);
