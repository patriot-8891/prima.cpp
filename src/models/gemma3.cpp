//
// Gemma 3
//
// llm_build_context::build_gemma3 - windowed (distributed) port of upstream
// llama.cpp v1.2.0 src/models/gemma3.cpp. Differences from gemma2:
//   * hybrid local/global attention: layers with hparams.is_swa(il) use the
//     sliding-window mask and the SWA rope freq base
//   * no attention soft-capping (f_attn_logit_softcapping), but QK-norm
//   * ffn_post_norm after the FFN (like gemma2), gelu FFN
//   * final logit soft-capping is optional (f_final_logit_softcapping)
//
// the other architectures live in src/models/unsupported.cpp
//

#include "llama-graph.h"

#include <cfloat>
#include <cmath>
#include <vector>

std::vector<ggml_cgraph *> llm_build_context::build_gemma3() {
    // mutable variable, needed during the last layer of the computation to skip unused tokens
    int32_t n_tokens = this->n_tokens;

    const int64_t n_embd_head = hparams.n_embd_head_k;
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_v);

    // create a vector to hold the subgraphs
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
        // NOTE: keep "inp_embd" as the last node of this sub-graph - the
        // distributed scheduler identifies sub-graphs by their output node name
        inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);

        // gemma3 scales the embeddings by sqrt(n_embd) ONCE, before the first
        // layer (upstream does it inside build_inp_embd, so the residual
        // shortcut carries the scaled embedding too); for world>1 only rank 0
        // does it - the other ranks receive already-scaled activations
        inpL = ggml_scale(ctx0, inpL, sqrtf(n_embd));
        cb(inpL, "inp_embd", -1); // keep "inp_embd" as the last node name

        // build the input layer as a separate subgraph
        ggml_build_forward_expand(sub_gf, inpL);
        sub_gfs.push_back(sub_gf);

        sub_gf = nullptr;
        inpL   = nullptr;
    }

    // inpB - contains the output embedding from other nodes
    inpB = llm_build_backend_embd(ctx0, lctx, hparams, batch, cb);

    // inp_pos - contains the positions
    struct ggml_tensor * inp_pos = build_inp_pos();

    // KQ_mask (mask for 1 head, it will be broadcasted to all heads);
    // gemma3 requires a different mask for the layers using sliding window (SWA)
    struct ggml_tensor * KQ_mask     = build_inp_KQ_mask();
    struct ggml_tensor * KQ_mask_swa = build_inp_KQ_mask_swa();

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

        int local_il = map_layer_to_local_id(il, n_world, my_rank, n_layer_window);

        // SWA layers use the sliding-window mask and their own rope freq base
        const bool  is_swa    = hparams.is_swa(il);
        const float freq_base = is_swa ? hparams.rope_freq_base_train_swa : this->freq_base;
        struct ggml_tensor * KQ_mask_l = is_swa ? KQ_mask_swa : KQ_mask;

        // norm; the scale is applied once before the first owned layer (see above),
        // so inpL here is already the scaled embedding and the residual shortcut
        // uses it as-is
        cur = llm_build_norm(ctx0, inpL, hparams,
            model.layers[local_il].attn_norm, NULL,
            LLM_NORM_RMS, cb, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            // compute Q and K and RoPE them
            struct ggml_tensor * Qcur = llm_build_lora_mm(lctx, ctx0, model.layers[local_il].wq, cur);
            cb(Qcur, "Qcur", il);

            struct ggml_tensor * Kcur = llm_build_lora_mm(lctx, ctx0, model.layers[local_il].wk, cur);
            cb(Kcur, "Kcur", il);

            struct ggml_tensor * Vcur = llm_build_lora_mm(lctx, ctx0, model.layers[local_il].wv, cur);
            cb(Vcur, "Vcur", il);

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);

            // QK-norm
            Qcur = llm_build_norm(ctx0, Qcur, hparams,
                    model.layers[local_il].attn_q_norm, NULL,
                    LLM_NORM_RMS, cb, il);
            cb(Qcur, "Qcur_normed", il);

            Kcur = llm_build_norm(ctx0, Kcur, hparams,
                    model.layers[local_il].attn_k_norm, NULL,
                    LLM_NORM_RMS, cb, il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = ggml_rope_ext(
                ctx0, Qcur, inp_pos, nullptr,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow
            );
            cb(Qcur, "Qcur", il);

            Kcur = ggml_rope_ext(
                ctx0, Kcur, inp_pos, nullptr,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow
            );
            cb(Kcur, "Kcur", il);

            // ref: https://github.com/google/gemma_pytorch/blob/014acb7ac4563a5f77c76d7ff98f31b568c16508/gemma/model.py#L315
            Qcur = ggml_scale(ctx0, Qcur, hparams.f_attention_scale);
            cb(Qcur, "Qcur_scaled", il);

            cur = llm_build_kv(ctx0, lctx, kv_self, sub_gf,
                model.layers[local_il].wo, model.layers[local_il].bo,
                Kcur, Vcur, Qcur, KQ_mask_l, n_tokens, kv_head, n_kv, 1.0f, cb, il);
        }

        // post-attention norm
        cur = llm_build_norm(ctx0, cur, hparams,
                model.layers[local_il].attn_post_norm, NULL,
                LLM_NORM_RMS, cb, il);
        cb(cur, "attn_post_norm", il);

        if (il == n_layer - 1) {
            // skip computing output for unused tokens
            struct ggml_tensor * inp_out_ids = build_inp_out_ids();
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpL  = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        struct ggml_tensor * sa_out = ggml_add(ctx0, cur, inpL); // shortcut
        cb(sa_out, "sa_out", il);

        // feed-forward network
        cur = llm_build_norm(ctx0, sa_out, hparams,
                model.layers[local_il].ffn_norm, NULL,
                LLM_NORM_RMS, cb, il);
        cb(cur, "ffn_norm", il);

        cur = llm_build_ffn(ctx0, lctx, cur,
                model.layers[local_il].ffn_up,   NULL, NULL,
                model.layers[local_il].ffn_gate, NULL, NULL,
                model.layers[local_il].ffn_down, NULL, NULL,
                NULL,
                LLM_FFN_GELU, LLM_FFN_PAR, cb, il);
        cb(cur, "ffn_out", il);

        cur = llm_build_norm(ctx0, cur, hparams,
                model.layers[local_il].ffn_post_norm, NULL,
                LLM_NORM_RMS, cb, -1);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, sa_out);
        cb(cur, "l_out", il);

        cur = lctx.cvec.apply_to(ctx0, cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }

    // add the last active sub-graph to the list
    if (sub_gf != nullptr) {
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
        cb(cur, "result_output", -1);

        // final logit soft-capping (optional for gemma3)
        if (hparams.f_final_logit_softcapping) {
            cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
            cur = ggml_tanh(ctx0, cur);
            cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
        }
        cb(cur, "result_output", -1);

        ggml_build_forward_expand(sub_gf, cur);
        sub_gfs.push_back(sub_gf);
        sub_gf = nullptr;
    }

    return sub_gfs;
}
