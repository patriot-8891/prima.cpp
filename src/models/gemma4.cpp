//
// Gemma 4
//
// llm_build_context::build_gemma4 - windowed (distributed) port of upstream
// llama.cpp v1.2.0 src/models/gemma4.cpp. Differences from gemma3:
//   * hybrid local/global attention (per-layer SWA pattern) with separate head
//     dims / rope dims for SWA vs full layers (n_embd_head_k_at / n_rot_at)
//   * shared-KV layers: the trailing layers do not own a KV cache and read the
//     cache of a source layer of the same SWA type (hparams.kv_source / has_kv)
//   * QK-norm, RMS-norm on V, optional final logit soft-capping
//   * per-layer input (PLE): a per-layer embedding stream gated into every block
//   * optional per-layer output scale (layer_output_scale)
//
// The PLE stream is rebuilt inside each owned sub-graph (from inp_tokens + the
// received embedding) so the input sub-graph keeps "inp_embd" as its last node
// and no extra cross-sub-graph transport is needed (world-1). World>1 PLE
// transport is a follow-up.
//
// the other architectures live in src/models/unsupported.cpp
//

#include "llama-graph.h"

#include <cfloat>
#include <cmath>
#include <vector>

// 2D slice view from a 3D tensor; idx selects the 3rd dim
// ref: upstream gemma4_view_2d_slice
static ggml_tensor * gemma4_view_2d_slice(struct ggml_context * ctx, ggml_tensor * x, int idx) {
    GGML_ASSERT(idx < (int) x->ne[2]);
    return ggml_view_2d(ctx, x, x->ne[0], x->ne[1], x->nb[1], idx * x->nb[2]);
}

// project_per_layer_inputs (equivalent to HF): returns [ple, n_tokens, n_layer]
// inp_batch     : [n_embd, n_tokens]  (the sqrt(n_embd)-scaled token embedding)
// inp_raw       : [ple, n_layer, n_tokens] (gathered PLE rows, already input-scaled)
static ggml_tensor * gemma4_project_per_layer(
        struct ggml_context * ctx0, struct llama_context & lctx,
        const llama_hparams & hparams, int64_t n_embd, int64_t n_embd_per_layer,
        int64_t n_layer, int64_t n_tokens,
        ggml_tensor * inp_batch, ggml_tensor * inp_raw,
        const llm_build_cb & cb) {
    const float per_layer_projection_scale = 1.0f / sqrtf((float) n_embd);
    const float per_layer_input_scale      = 1.0f / sqrtf(2.0f);

    struct ggml_tensor * proj_norm_w = ggml_scale(ctx0, lctx.model.per_layer_proj_norm, per_layer_input_scale);

    struct ggml_tensor * per_layer_proj = llm_build_lora_mm(lctx, ctx0, lctx.model.per_layer_model_proj, inp_batch);
    per_layer_proj = ggml_reshape_3d(ctx0, per_layer_proj, n_embd_per_layer, n_layer, n_tokens);

    const float proj_eps = hparams.f_norm_rms_eps / (per_layer_projection_scale * per_layer_projection_scale);
    per_layer_proj = ggml_rms_norm(ctx0, per_layer_proj, proj_eps);
    per_layer_proj = ggml_mul(ctx0, per_layer_proj, proj_norm_w);
    cb(per_layer_proj, "per_layer_proj", -1);

    ggml_tensor * out = ggml_add(ctx0, per_layer_proj, inp_raw);
    cb(out, "inp_per_layer", -1);

    return ggml_permute(ctx0, out, 0, 2, 1, 3); // [ple, n_tokens, n_layer]
}

std::vector<ggml_cgraph *> llm_build_context::build_gemma4() {
    const int64_t n_embd_per_layer = hparams.n_embd_per_layer;
    const bool    has_ple          = (model.per_layer_tok_embd != nullptr && n_embd_per_layer > 0);

    std::vector<struct ggml_cgraph *> sub_gfs;
    struct ggml_cgraph * sub_gf  = nullptr;
    struct ggml_tensor * cur     = nullptr;
    struct ggml_tensor * inpL    = nullptr;
    struct ggml_tensor * inpB    = nullptr;
    const  uint32_t      n_world = this->cparams.n_world;
    const  uint32_t      my_rank = this->cparams.rank;
    const  uint32_t    * n_layer_window = this->cparams.n_layer_window;

    // per-sub-graph PLE stream [ple, n_tokens, n_layer]; rebuilt per owned range
    struct ggml_tensor * inp_per_layer = nullptr;

    if (my_rank == 0) {
        sub_gf = ggml_new_graph_custom(ctx0, llama_model_max_nodes(model), false);

        // inp_embd - scaled by sqrt(n_embd) once (like gemma3); "inp_embd" stays
        // the last node of this sub-graph for the distributed scheduler
        inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
        inpL = ggml_scale(ctx0, inpL, sqrtf((float) n_embd));
        cb(inpL, "inp_embd", -1);

        ggml_build_forward_expand(sub_gf, inpL);
        sub_gfs.push_back(sub_gf);

        sub_gf = nullptr;
        inpL   = nullptr;
    }

    // inpB - input activations from this or a previous rank
    inpB = llm_build_backend_embd(ctx0, lctx, hparams, batch, cb);

    struct ggml_tensor * inp_pos = build_inp_pos();

    struct ggml_tensor * KQ_mask     = build_inp_KQ_mask();
    struct ggml_tensor * KQ_mask_swa = build_inp_KQ_mask_swa();

    struct ggml_tensor * inp_out_ids = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        if (!this_layer_is_mine(il, n_world, my_rank, n_layer_window)) {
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

        if (sub_gf == nullptr) {
            sub_gf = ggml_new_graph_custom(ctx0, llama_model_max_nodes(model), false);

            // rebuild the PLE stream at the head of every owned sub-graph:
            // gather the per-layer embeddings for the batch tokens and project
            // them against the received token embedding (inpB)
            if (has_ple) {
                struct ggml_tensor * raw = ggml_get_rows(ctx0, model.per_layer_tok_embd, lctx.inp_tokens);
                cb(raw, "inp_per_layer_selected", -1);
                const float tok_embd_scale = sqrtf((float) n_embd_per_layer) / sqrtf(2.0f);
                raw = ggml_scale(ctx0, raw, tok_embd_scale);
                raw = ggml_reshape_3d(ctx0, raw, n_embd_per_layer, n_layer, n_tokens);

                inp_per_layer = gemma4_project_per_layer(ctx0, lctx, hparams, n_embd,
                        n_embd_per_layer, n_layer, n_tokens, inpB, raw, cb);
            }
        }

        int local_il = map_layer_to_local_id(il, n_world, my_rank, n_layer_window);

        const int64_t n_embd_head = hparams.n_embd_head_k_at(il);
        GGML_ASSERT(n_embd_head == hparams.n_embd_head_v_at(il));
        const int64_t n_head    = hparams.n_head(il);
        const int64_t n_head_kv = hparams.n_head_kv(il);
        const int32_t n_rot_l   = (int32_t) hparams.n_rot_at(il);

        const bool  is_swa    = hparams.is_swa(il);
        const float freq_base = is_swa ? hparams.rope_freq_base_train_swa : this->freq_base;
        struct ggml_tensor * KQ_mask_l = is_swa ? KQ_mask_swa : KQ_mask;

        // shared-KV: attention reads the source layer's cache
        const int il_kv = hparams.has_kv(il) ? il : (int) hparams.kv_source(il);

        struct ggml_tensor * rope_ff = is_swa ? nullptr : model.layers[local_il].rope_freqs;

        cur = llm_build_norm(ctx0, inpL, hparams,
            model.layers[local_il].attn_norm, NULL,
            LLM_NORM_RMS, cb, il);
        cb(cur, "attn_norm", il);

        struct ggml_tensor * Qcur;
        struct ggml_tensor * qkv = nullptr;
        if (model.layers[local_il].wqkv) {
            qkv  = llm_build_lora_mm(lctx, ctx0, model.layers[local_il].wqkv, cur);
            cb(qkv, "wqkv", il);
            const int64_t q_dim = n_embd_head * n_head;
            Qcur = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv, q_dim, n_tokens, qkv->nb[1], 0));
        } else {
            Qcur = llm_build_lora_mm(lctx, ctx0, model.layers[local_il].wq, cur);
        }
        cb(Qcur, "Qcur", il);
        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_tokens);
        Qcur = llm_build_norm(ctx0, Qcur, hparams,
                model.layers[local_il].attn_q_norm, NULL,
                LLM_NORM_RMS, cb, il);
        cb(Qcur, "Qcur_normed", il);
        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_ff,
                n_rot_l, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        cb(Qcur, "Qcur_pos", il);

        if (hparams.has_kv(il)) {
            struct ggml_tensor * Kcur;
            struct ggml_tensor * Vcur;
            if (qkv) {
                const int64_t q_dim = n_embd_head * n_head;
                const int64_t k_dim = n_embd_head * n_head_kv;
                const int64_t v_dim = n_embd_head * n_head_kv;
                const size_t  esize = ggml_element_size(qkv);
                Kcur = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv, k_dim, n_tokens, qkv->nb[1], q_dim * esize));
                Vcur = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv, v_dim, n_tokens, qkv->nb[1], (q_dim + k_dim) * esize));
            } else {
                Kcur = llm_build_lora_mm(lctx, ctx0, model.layers[local_il].wk, cur);
                Vcur = model.layers[local_il].wv
                    ? llm_build_lora_mm(lctx, ctx0, model.layers[local_il].wv, cur)
                    : Kcur;
            }
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Kcur = llm_build_norm(ctx0, Kcur, hparams,
                    model.layers[local_il].attn_k_norm, NULL,
                    LLM_NORM_RMS, cb, il);
            cb(Kcur, "Kcur_normed", il);
            // RMS-norm over the head dim, then flatten back to
            // [n_embd_v_gqa, n_tokens] for the transposed V-cache store
            Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);
            Vcur = ggml_reshape_2d(ctx0, Vcur, n_embd_head * n_head_kv, n_tokens);
            cb(Vcur, "Vcur_normed", il);

            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, rope_ff,
                    n_rot_l, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            cb(Kcur, "Kcur_pos", il);

            cur = llm_build_kv(ctx0, lctx, kv_self, sub_gf,
                model.layers[local_il].wo, model.layers[local_il].bo,
                Kcur, Vcur, Qcur, KQ_mask_l, n_tokens, kv_head, n_kv,
                hparams.f_attention_scale, cb, il, nullptr, nullptr, il);
        } else {
            cur = llm_build_kqv(ctx0, lctx, kv_self, sub_gf,
                model.layers[local_il].wo, model.layers[local_il].bo,
                Qcur, KQ_mask_l, n_tokens, n_kv,
                hparams.f_attention_scale, cb, il, il_kv);
        }

        if (il == n_layer - 1) {
            // skip computing output for unused tokens
            inp_out_ids = build_inp_out_ids();
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpL  = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        cur = llm_build_norm(ctx0, cur, hparams,
                model.layers[local_il].attn_post_norm, NULL,
                LLM_NORM_RMS, cb, il);
        cb(cur, "attn_post_norm", il);

        struct ggml_tensor * sa_out = ggml_add(ctx0, cur, inpL); // shortcut
        cb(sa_out, "sa_out", il);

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

        // per-layer input (PLE) residual block
        if (inp_per_layer) {
            struct ggml_tensor * pe_in = cur;
            cb(cur, "pe_in", il);

            cur = llm_build_lora_mm(lctx, ctx0, model.layers[local_il].per_layer_inp_gate, cur); // [ple, rows]
            cur = ggml_gelu(ctx0, cur);

            struct ggml_tensor * inp_this_layer = gemma4_view_2d_slice(ctx0, inp_per_layer, il); // [ple, n_tokens]
            if (il == n_layer - 1) {
                inp_this_layer = ggml_get_rows(ctx0, inp_this_layer, inp_out_ids);
            }

            cur = ggml_mul(ctx0, cur, inp_this_layer);
            cur = llm_build_lora_mm(lctx, ctx0, model.layers[local_il].per_layer_proj, cur); // [n_embd, rows]
            cur = llm_build_norm(ctx0, cur, hparams,
                    model.layers[local_il].per_layer_post_norm, NULL,
                    LLM_NORM_RMS, cb, il);
            cb(cur, "per_layer_embd_out", il);

            cur = ggml_add(ctx0, pe_in, cur);
        }

        if (model.layers[local_il].layer_out_scale) {
            cur = ggml_mul(ctx0, cur, model.layers[local_il].layer_out_scale);
            cb(cur, "out_scaled", il);
        }

        cur = lctx.cvec.apply_to(ctx0, cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    if (sub_gf != nullptr) {
        ggml_build_forward_expand(sub_gf, cur);
        sub_gfs.push_back(sub_gf);
        sub_gf = nullptr;
    }

    if (my_rank == 0) {
        sub_gf = ggml_new_graph_custom(ctx0, llama_model_max_nodes(model), false);

        cur = llm_build_out_embd(ctx0, lctx, hparams, cb);

        cur = llm_build_norm(ctx0, cur, hparams,
                model.output_norm, NULL,
                LLM_NORM_RMS, cb, -1);
        cb(cur, "result_norm", -1);

        cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);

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
