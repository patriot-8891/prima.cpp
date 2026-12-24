//
// LLaMA (+ layer-window / world-split variant)
//
// llm_build_context::build_llama - extracted from llama-graph.cpp
// the other architectures live in src/models/unsupported.cpp
//

#include "llama-graph.h"

#include <cfloat>
#include <cmath>
#include <vector>

std::vector<ggml_cgraph *> llm_build_context::build_llama() {
    // mutable variable, needed during the last layer of the computation to skip unused tokens
    int32_t n_tokens = this->n_tokens;

    const int64_t n_embd_head = hparams.n_embd_head_v;
    GGML_ASSERT(n_embd_head   == hparams.n_embd_head_k);
    GGML_ASSERT(n_embd_head   == hparams.n_rot);

    // create a vector to hold sub-graphs
    std::vector<struct ggml_cgraph *> sub_gfs;
    struct ggml_cgraph * sub_gf  = nullptr;
    struct ggml_tensor * cur     = nullptr;
    struct ggml_tensor * inpL    = nullptr;
    struct ggml_tensor * inpB    = nullptr;
    const  uint32_t      n_world = this->cparams.n_world;
    const  uint32_t      my_rank = this->cparams.rank;
    const  uint32_t    * n_layer_window = this->cparams.n_layer_window;

    if (my_rank == 0) {
        sub_gf = ggml_new_graph_custom(ctx0, llama_model_max_nodes(model), false);

        // inp_embd - contains the input embedding
        inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);

        // build the input layer as a seperate subgraph
        ggml_build_forward_expand(sub_gf, inpL);
        sub_gfs.push_back(sub_gf);

        sub_gf = nullptr;
        inpL   = nullptr;
    }

    // inpB - contains the output embedding from other nodes
    inpB = llm_build_backend_embd(ctx0, lctx, hparams, batch, cb);

    // inp_pos - contains the positions
    struct ggml_tensor * inp_pos = build_inp_pos();

    // KQ_mask (mask for 1 head, it will be broadcasted to all heads)
    struct ggml_tensor * KQ_mask = build_inp_KQ_mask();

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f/sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
    for (int il = 0; il < n_layer; ++il) {
        if (!this_layer_is_mine(il, n_world, my_rank, n_layer_window)) {
            // if we have an active sub-graph, add it to the list 
            if (sub_gf != nullptr && inpL != nullptr) {
                ggml_build_forward_expand(sub_gf, cur);
                sub_gfs.push_back(sub_gf);
                sub_gf = nullptr;
            }
            if (inpL != inpB) {
                inpL = inpB;
            }
            continue;
        }

        if (inpL == nullptr) {
            inpL = inpB;
        }

        // start a new sub-graph
        if (sub_gf == nullptr) {
            sub_gf = ggml_new_graph_custom(ctx0, llama_model_max_nodes(model), false);
        }

        struct ggml_tensor * inpSA = inpL;  // use for shortcut
        int local_il = map_layer_to_local_id(il, n_world, my_rank, n_layer_window);

        // norm
        cur = llm_build_norm(ctx0, inpL, hparams,
                model.layers[local_il].attn_norm, NULL,
                LLM_NORM_RMS, cb, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            // rope freq factors for llama3; may return nullptr for llama2 and other models
            struct ggml_tensor * rope_factors = build_rope_factors(local_il);

            // compute Q and K and RoPE them
            struct ggml_tensor * Qcur = llm_build_lora_mm(lctx, ctx0, model.layers[local_il].wq, cur);
            cb(Qcur, "Qcur", il);
            if (model.layers[local_il].bq) {
                Qcur = ggml_add(ctx0, Qcur, model.layers[local_il].bq);
                cb(Qcur, "Qcur", il);
            }

            struct ggml_tensor * Kcur = llm_build_lora_mm(lctx, ctx0, model.layers[local_il].wk, cur);
            cb(Kcur, "Kcur", il);
            if (model.layers[local_il].bk) {
                Kcur = ggml_add(ctx0, Kcur, model.layers[local_il].bk);
                cb(Kcur, "Kcur", il);
            }

            struct ggml_tensor * Vcur = llm_build_lora_mm(lctx, ctx0, model.layers[local_il].wv, cur);
            cb(Vcur, "Vcur", il);
            if (model.layers[local_il].bv) {
                Vcur = ggml_add(ctx0, Vcur, model.layers[local_il].bv);
                cb(Vcur, "Vcur", il);
            }

            Qcur = ggml_rope_ext(
                ctx0, ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_tokens), inp_pos, rope_factors,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow
            );
            cb(Qcur, "Qcur", il);

            Kcur = ggml_rope_ext(
                ctx0, ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), inp_pos, rope_factors,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow
            );
            cb(Kcur, "Kcur", il);

            cur = llm_build_kv(ctx0, lctx, kv_self, sub_gf,
                    model.layers[local_il].wo, model.layers[local_il].bo,
                    Kcur, Vcur, Qcur, KQ_mask, n_tokens, kv_head, n_kv, kq_scale, cb, il);
        }

        if (il == n_layer - 1) {
            // skip computing output for unused tokens
            struct ggml_tensor * inp_out_ids = build_inp_out_ids();
            cur      = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA    = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // For Granite architecture
        if (hparams.f_residual_scale) {
            cur = ggml_scale(ctx0, cur, hparams.f_residual_scale);
        }

        struct ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA); // shortcut
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward network
        if (model.layers[local_il].ffn_gate_inp == nullptr) {
            cur = llm_build_norm(ctx0, ffn_inp, hparams,
                    model.layers[local_il].ffn_norm, NULL,
                    LLM_NORM_RMS, cb, il);
            cb(cur, "ffn_norm", il);

            cur = llm_build_ffn(ctx0, lctx, cur,
                    model.layers[local_il].ffn_up,   model.layers[local_il].ffn_up_b,   NULL,
                    model.layers[local_il].ffn_gate, model.layers[local_il].ffn_gate_b, NULL,
                    model.layers[local_il].ffn_down, model.layers[local_il].ffn_down_b, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, cb, il);
            cb(cur, "ffn_out", il);
        } else {
            // MoE branch
            cur = llm_build_norm(ctx0, ffn_inp, hparams,
                    model.layers[local_il].ffn_norm, NULL,
                    LLM_NORM_RMS, cb, il);
            cb(cur, "ffn_norm", il);

            cur = llm_build_moe_ffn(ctx0, lctx, cur,
                    model.layers[local_il].ffn_gate_inp,
                    model.layers[local_il].ffn_up_exps,
                    model.layers[local_il].ffn_gate_exps,
                    model.layers[local_il].ffn_down_exps,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, true,
                    false, 0.0,
                    cb, il);
            cb(cur, "ffn_moe_out", il);
        }

        // For Granite architecture
        if (hparams.f_residual_scale) {
            cur = ggml_scale(ctx0, cur, hparams.f_residual_scale);
        }

        cur = ggml_add(ctx0, cur, ffn_inp); // shortcut
        cb(cur, "ffn_out", il);

        cur = lctx.cvec.apply_to(ctx0, cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }

    // add the last active sub-graph to the list
    if (sub_gf != nullptr){
        ggml_build_forward_expand(sub_gf, cur);
        sub_gfs.push_back(sub_gf);
        sub_gf = nullptr;
    }

    // output norm and lm_head
    if (my_rank == 0) {
        // start a new sub-graph for the output
        sub_gf = ggml_new_graph_custom(ctx0, llama_model_max_nodes(model), false);

        cur = llm_build_out_embd(ctx0, lctx, hparams, cb);

        cur = llm_build_norm(ctx0, cur, hparams,
                model.output_norm, NULL,
                LLM_NORM_RMS, cb, -1);
        cb(cur, "result_norm", -1);

        // lm_head
        cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);

        // For Granite architecture
        if (hparams.f_logit_scale) {
            cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_logit_scale);
        }

        cb(cur, "result_output", -1);

        ggml_build_forward_expand(sub_gf, cur);
        sub_gfs.push_back(sub_gf);
        sub_gf = nullptr;
    }

    return sub_gfs;
}

