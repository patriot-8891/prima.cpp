//
// Qwen3.5 (hybrid gated delta net + full attention), dense (qwen35) and MoE
// (qwen35moe) FFN variants
//
// llm_build_context::build_qwen35 - windowed (distributed) port of upstream
// llama.cpp qwen35 graph:
//   * most layers are gated delta net linear attention layers
//     (hparams.is_recr(il)); every `full_attention_interval`-th layer is a
//     full-attention layer with a fused Q+gate projection and QK-norm
//   * rope: text-only inference uses neox rope (mrope with all four section
//     positions equal is equivalent); multimodal rope sections are a P2 item
//   * recurrent states (conv + ssm) are stored in the separate kv_recur cache,
//     one fixed-size F32 cell per sequence (rwkv6-style state slots)
//   * post-attention norm + FFN (dense swiglu for qwen35; MoE with a sigmoid-
//     gated shared expert for qwen35moe), residual taken before the post-norm
//
// the other architectures live in src/models/unsupported.cpp
//

#include "llama-graph.h"

#include <cmath>
#include <vector>

// L2-normalize each row of x ([S, H, T, B] with contiguous rows) over ne[0],
// equivalent to upstream ggml_l2_norm (not present in this fork):
//   x / sqrt(sum(x^2) + eps)
static struct ggml_tensor * gdn_l2_norm(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        float                 eps) {
    struct ggml_tensor * sum = ggml_sum_rows(ctx, ggml_mul(ctx, x, x)); // [1, H, T, B]
    sum = ggml_add1(ctx, sum, ggml_new_f32(ctx, eps));
    return ggml_div(ctx, x, ggml_sqrt(ctx, sum));
}

std::vector<ggml_cgraph *> llm_build_context::build_qwen35() {
    return build_qwen35_impl(false);
}

std::vector<ggml_cgraph *> llm_build_context::build_qwen35moe() {
    return build_qwen35_impl(true);
}

std::vector<ggml_cgraph *> llm_build_context::build_qwen35_impl(bool is_moe) {
    const int64_t n_seqs       = batch.n_seqs;
    const int64_t n_seq_tokens = batch.n_seq_tokens;
    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(batch.equal_seqs); // required by the recurrent-state cache
    GGML_ASSERT(n_tokens == n_seq_tokens * n_seqs);

    GGML_ASSERT(n_embd_head_k == n_embd_head_v);

    // gated delta net geometry (see llm_load_qwen35_tensors)
    const int64_t head_k_dim = hparams.ssm_d_state;
    const int64_t n_k_heads  = hparams.ssm_n_group;
    const int64_t n_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim = hparams.ssm_d_inner / n_v_heads; // == head_k_dim (checked in llm_load_hparams)
    const int64_t key_dim    = head_k_dim * n_k_heads;
    const int64_t value_dim  = head_v_dim * n_v_heads;          // == hparams.ssm_d_inner
    const int64_t conv_dim   = key_dim * 2 + value_dim;
    const int64_t d_conv     = hparams.ssm_d_conv;
    const float   eps_norm   = hparams.f_norm_rms_eps;

    const int64_t n_embd_k_s = hparams.n_embd_k_s();
    const int64_t n_embd_v_s = hparams.n_embd_v_s();
    GGML_ASSERT(n_embd_k_s == (d_conv - 1) * conv_dim);
    GGML_ASSERT(n_embd_v_s == head_k_dim * value_dim);

    std::vector<ggml_cgraph *> sub_gfs;
    struct ggml_cgraph * sub_gf  = nullptr;
    struct ggml_tensor * cur     = nullptr;
    struct ggml_tensor * inpL    = nullptr;
    struct ggml_tensor * inpB    = nullptr;
    const  uint32_t      n_world = this->cparams.n_world;
    const  uint32_t      my_rank = this->cparams.rank;
    const  uint32_t    * n_layer_window = this->cparams.n_layer_window;

    struct ggml_tensor * state_copy = build_inp_s_copy();
    struct ggml_tensor * state_mask = build_inp_s_mask();

    // graph-reuse decode fast path: when a single continuing sequence owns the
    // recurrent cell (cell.src == cell), llm_build_copy_mask_state's get_rows +
    // mask is an identity on that row - read the cache directly and skip
    // ~2 MiB of gather traffic per GDN layer (qwen35-0.8B: 18 layers)
    auto recur_state = [&](struct ggml_tensor * s, int64_t n_state) -> struct ggml_tensor * {
        if (n_seqs == 1 && n_kv_recr == 1 &&
                kv_recur.cells[kv_head_recr].src == (int32_t) kv_head_recr) {
            const size_t row = (size_t) n_state * ggml_element_size(s);
            return ggml_view_2d(ctx0, s, n_state, 1, row, kv_head_recr * row);
        }
        return llm_build_copy_mask_state(ctx0,
                sub_gf, s, state_copy, state_mask,
                n_state, kv_recur.size, kv_head_recr, n_kv_recr, n_seqs);
    };

    if (my_rank == 0) {
        sub_gf = ggml_new_graph_custom(ctx0, llama_model_max_nodes(model), false);

        // NOTE: keep "inp_embd" as the last node name - the distributed
        // scheduler identifies sub-graphs by their output node name
        inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
        cb(inpL, "inp_embd", -1);

        ggml_build_forward_expand(sub_gf, inpL);
        sub_gfs.push_back(sub_gf);
        sub_gf = nullptr;
        inpL   = nullptr;
    }

    inpB = llm_build_backend_embd(ctx0, lctx, hparams, batch, cb);

    struct ggml_tensor * inp_pos  = build_inp_pos();
    struct ggml_tensor * KQ_mask  = build_inp_KQ_mask();

    const float kq_scale = hparams.f_attention_scale == 0.0f ?
        1.0f / sqrtf((float) n_embd_head_k) : hparams.f_attention_scale;

    // graph reuse: dynamic KV store cells (see llm_build_kv_store). the index
    // inputs are built once per subgraph set; llama_set_inputs refills them.
    struct ggml_tensor * kv_k_idxs = nullptr;
    struct ggml_tensor * kv_v_idxs = nullptr;
    if (use_dyn_kv_store()) {
        kv_k_idxs = build_inp_k_idxs();
        kv_v_idxs = build_inp_v_idxs();
    }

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
        }

        int local_il = map_layer_to_local_id(il, n_world, my_rank, n_layer_window);
        const llama_layer * layer = &model.layers[local_il];

        cur = llm_build_norm(ctx0, inpL, hparams, layer->attn_norm, NULL, LLM_NORM_RMS, cb, il);
        cb(cur, "attn_norm", il);

        if (hparams.is_recr(il)) {
            //
            // linear attention (gated delta net) layer
            //

            // qkvz projection
            struct ggml_tensor * qkv_mixed = nullptr;
            struct ggml_tensor * z         = nullptr;
            if (layer->wqkv != nullptr) {
                // separate qkv and gate projections
                qkv_mixed = llm_build_lora_mm(lctx, ctx0, layer->wqkv, cur);
                qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, conv_dim, n_seq_tokens, n_seqs);
                cb(qkv_mixed, "linear_attn_qkv_mixed", il);

                z = llm_build_lora_mm(lctx, ctx0, layer->wqkv_gate, cur);
                z = ggml_reshape_3d(ctx0, z, value_dim, n_seq_tokens, n_seqs);
                cb(z, "z", il);
            } else {
                // fused qkvz projection: [key_dim*2 + value_dim | value_dim]
                struct ggml_tensor * qkvz = llm_build_lora_mm(lctx, ctx0, layer->wqkv_gate, cur);
                cb(qkvz, "linear_attn_qkvz", il);

                qkv_mixed = ggml_view_3d(ctx0, qkvz, conv_dim, n_seq_tokens, n_seqs,
                        qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
                cb(qkv_mixed, "linear_attn_qkv_mixed", il);

                z = ggml_view_3d(ctx0, qkvz, value_dim, n_seq_tokens, n_seqs,
                        qkvz->nb[1], qkvz->nb[1] * n_seq_tokens,
                        ggml_row_size(qkvz->type, conv_dim));
                cb(z, "z", il);
            }

            // beta / alpha projections
            struct ggml_tensor * beta  = nullptr;
            struct ggml_tensor * alpha = nullptr;
            if (layer->ssm_beta_alpha_cat != nullptr) {
                struct ggml_tensor * ba = llm_build_lora_mm(lctx, ctx0, layer->ssm_beta_alpha_cat, cur);
                cb(ba, "beta_alpha", il);

                beta = ggml_view_4d(ctx0, ba, 1, n_v_heads, n_seq_tokens, n_seqs,
                        ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
                alpha = ggml_view_3d(ctx0, ba, n_v_heads, n_seq_tokens, n_seqs,
                        ba->nb[1], ba->nb[1] * n_seq_tokens,
                        ggml_row_size(ba->type, n_v_heads));
                // vulkan: contiguous input for the elementwise ops below
                alpha = ggml_cont(ctx0, alpha);
            } else {
                beta = llm_build_lora_mm(lctx, ctx0, layer->ssm_beta, cur);
                beta = ggml_reshape_4d(ctx0, beta, 1, n_v_heads, n_seq_tokens, n_seqs);

                alpha = llm_build_lora_mm(lctx, ctx0, layer->ssm_alpha, cur);
                alpha = ggml_reshape_3d(ctx0, alpha, n_v_heads, n_seq_tokens, n_seqs);
            }
            cb(beta, "beta", il);
            cb(alpha, "alpha", il);

            beta = ggml_sigmoid(ctx0, ggml_cont(ctx0, beta));
            cb(beta, "beta_sigmoid", il);

            struct ggml_tensor * ssm_a = layer->ssm_a->type == GGML_TYPE_F32 ?
                layer->ssm_a : ggml_cast(ctx0, layer->ssm_a, GGML_TYPE_F32);
            struct ggml_tensor * gate = ggml_mul(ctx0,
                    ggml_softplus(ctx0, ggml_add(ctx0, alpha, layer->ssm_dt)),
                    ssm_a); // -A_log.exp() * softplus
            cb(gate, "gate", il);
            gate = ggml_reshape_4d(ctx0, gate, 1, n_v_heads, n_seq_tokens, n_seqs);

            // conv: state (from the recurrent cache) + the qkvz projection
            struct ggml_tensor * conv_states = recur_state(kv_recur.k_l[local_il], n_embd_k_s);
            conv_states = ggml_reshape_3d(ctx0, conv_states, d_conv - 1, conv_dim, n_seqs);

            struct ggml_tensor * conv_input = ggml_concat(ctx0,
                    conv_states, ggml_transpose(ctx0, qkv_mixed), 0);
            cb(conv_input, "conv_input", il);

            // copy the last (d_conv - 1) columns back into the state cache
            ggml_build_forward_expand(sub_gf,
                ggml_cpy(ctx0,
                    ggml_view_3d(ctx0, conv_input, d_conv - 1, conv_dim, n_seqs,
                        conv_input->nb[1], conv_input->nb[2],
                        n_seq_tokens * conv_input->nb[0]),
                    ggml_view_1d(ctx0, kv_recur.k_l[local_il],
                        (d_conv - 1) * conv_dim * n_seqs,
                        kv_head_recr * (d_conv - 1) * conv_dim * ggml_element_size(kv_recur.k_l[local_il]))));

            // 1D convolution + SiLU (the GGUF kernel may be f16; ssm_conv requires f32)
            struct ggml_tensor * conv_w = layer->ssm_conv1d->type == GGML_TYPE_F32 ?
                layer->ssm_conv1d : ggml_cast(ctx0, layer->ssm_conv1d, GGML_TYPE_F32);
            struct ggml_tensor * conv_out = ggml_ssm_conv(ctx0, conv_input, conv_w);
            cb(conv_out, "conv_output_raw", il);
            conv_out = ggml_silu(ctx0, conv_out);
            cb(conv_out, "conv_output_silu", il);

            // extract the convolved Q, K, V
            const int64_t nb1_qkv = ggml_row_size(conv_out->type, conv_dim);
            struct ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_out, head_k_dim, n_k_heads, n_seq_tokens, n_seqs,
                    ggml_row_size(conv_out->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);
            struct ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_out, head_k_dim, n_k_heads, n_seq_tokens, n_seqs,
                    ggml_row_size(conv_out->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                    key_dim * ggml_element_size(conv_out));
            struct ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_out, head_v_dim, n_v_heads, n_seq_tokens, n_seqs,
                    ggml_row_size(conv_out->type, head_v_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                    2 * key_dim * ggml_element_size(conv_out));

            // vulkan requires contiguous inputs for these elementwise/norm ops
            q_conv = ggml_cont(ctx0, q_conv);
            k_conv = ggml_cont(ctx0, k_conv);
            v_conv = ggml_cont(ctx0, v_conv);

            // L2-normalize Q and K per head
            q_conv = gdn_l2_norm(ctx0, q_conv, eps_norm);
            k_conv = gdn_l2_norm(ctx0, k_conv, eps_norm);
            cb(q_conv, "q_conv_predelta", il);
            cb(k_conv, "k_conv_predelta", il);
            cb(v_conv, "v_conv_predelta", il);

            // ssm state (from the recurrent cache): [head_v_dim, head_k_dim, H_v, n_seqs]
            struct ggml_tensor * state = recur_state(kv_recur.v_l[local_il], n_embd_v_s);
            state = ggml_reshape_4d(ctx0, state, head_v_dim, head_k_dim, n_v_heads, n_seqs);
            cb(state, "state_predelta", il);

            // gated delta rule
            struct ggml_tensor * result = ggml_gated_delta_net_ext(ctx0,
                    q_conv, k_conv, v_conv, gate, beta, state,
                    nullptr, nullptr, nullptr, nullptr, false);

            struct ggml_tensor * attn_out = ggml_view_4d(ctx0, result,
                    head_v_dim, n_v_heads, n_seq_tokens, n_seqs,
                    ggml_row_size(result->type, head_v_dim),
                    ggml_row_size(result->type, head_v_dim * n_v_heads),
                    ggml_row_size(result->type, head_v_dim * n_v_heads * n_seq_tokens), 0);

            // write the final state back into the recurrent cache
            ggml_build_forward_expand(sub_gf,
                ggml_cpy(ctx0,
                    ggml_view_2d(ctx0, result, n_embd_v_s, n_seqs,
                        ggml_row_size(result->type, n_embd_v_s),
                        ggml_row_size(result->type, head_v_dim * n_v_heads * n_seq_tokens * n_seqs)),
                    ggml_view_1d(ctx0, kv_recur.v_l[local_il],
                        n_embd_v_s * n_seqs,
                        kv_head_recr * n_embd_v_s * ggml_element_size(kv_recur.v_l[local_il]))));

            // gated normalization: ssm_norm(attn_out) * silu(z)
            // (vulkan: materialize the strided views first)
            struct ggml_tensor * z_4d = ggml_cont(ctx0, ggml_view_4d(ctx0, z, head_v_dim, n_v_heads, n_seq_tokens, n_seqs,
                    ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[2], 0));
            cb(z_4d, "z_reshaped", il);

            struct ggml_tensor * attn_out_norm = llm_build_norm(ctx0, ggml_cont(ctx0, attn_out), hparams,
                    layer->ssm_norm, NULL, LLM_NORM_RMS, cb, il);
            attn_out_norm = ggml_mul(ctx0, attn_out_norm, ggml_silu(ctx0, z_4d));
            cb(attn_out_norm, "attn_out_norm_gated", il);

            // output projection
            cur = ggml_cont(ctx0, attn_out_norm);
            cur = ggml_reshape_2d(ctx0, cur, head_v_dim * n_v_heads, n_seq_tokens * n_seqs);
            cur = llm_build_lora_mm(lctx, ctx0, layer->ssm_out, cur);
            cb(cur, "linear_attn_out", il);
        } else {
            //
            // full attention layer with a fused Q + gate projection
            //

            struct ggml_tensor * Qcur_full = llm_build_lora_mm(lctx, ctx0, layer->wq, cur);
            cb(Qcur_full, "Qcur_full", il);

            const size_t es = ggml_element_size(Qcur_full);
            struct ggml_tensor * Qcur = ggml_cont(ctx0, ggml_view_3d(ctx0, Qcur_full,
                    n_embd_head_k, n_head, n_tokens,
                    es * n_embd_head_k * 2, es * n_embd_head_k * 2 * n_head, 0));
            struct ggml_tensor * gate = ggml_cont(ctx0, ggml_view_3d(ctx0, Qcur_full,
                    n_embd_head_k, n_head, n_tokens,
                    es * n_embd_head_k * 2, es * n_embd_head_k * 2 * n_head,
                    es * n_embd_head_k));
            cb(gate, "gate_reshaped", il);

            // QK-norm
            Qcur = llm_build_norm(ctx0, Qcur, hparams, layer->attn_q_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(Qcur, "Qcur_normed", il);

            struct ggml_tensor * Kcur = llm_build_lora_mm(lctx, ctx0, layer->wk, cur);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, n_head_kv, n_tokens);
            Kcur = llm_build_norm(ctx0, Kcur, hparams, layer->attn_k_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(Kcur, "Kcur_normed", il);

            struct ggml_tensor * Vcur = llm_build_lora_mm(lctx, ctx0, layer->wv, cur);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_v, n_head_kv, n_tokens);

            // text-only: neox rope (mrope with equal section positions)
            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            cb(Qcur, "Qcur", il);

            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            cb(Kcur, "Kcur", il);

            // attention (output projection applied separately below, after gating)
            cur = llm_build_kv(ctx0, lctx, kv_self, sub_gf,
                    nullptr, nullptr,
                    Kcur, Vcur, Qcur, KQ_mask, n_tokens, kv_head, n_kv, kq_scale, cb, il,
                    kv_k_idxs, kv_v_idxs);
            cb(cur, "attn_pregate", il);

            // gate the attention output per head
            cur = ggml_reshape_3d(ctx0, cur, n_embd_head_k, n_head, n_tokens);
            cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
            cur = ggml_reshape_2d(ctx0, cur, n_embd_head_k * n_head, n_tokens);
            cb(cur, "attn_gated", il);

            cur = llm_build_lora_mm(lctx, ctx0, layer->wo, cur);
            cb(cur, "attn_output", il);
        }

        if (il == n_layer - 1) {
            // skip computing output for unused tokens
            struct ggml_tensor * inp_out_ids = build_inp_out_ids();
            cur  = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        // residual
        struct ggml_tensor * sa_out = ggml_add(ctx0, cur, inpL);
        cb(sa_out, "attn_residual", il);

        // post-attention norm
        struct ggml_tensor * ffn_residual = sa_out;
        cur = llm_build_norm(ctx0, sa_out, hparams, layer->attn_post_norm, NULL, LLM_NORM_RMS, cb, il);
        cb(cur, "attn_post_norm", il);

        // FFN: dense swiglu (qwen35) or MoE with a sigmoid-gated shared expert
        // (qwen35moe, upstream llama_model_qwen35moe::graph::build_layer_ffn)
        if (!is_moe) {
            cur = llm_build_ffn(ctx0, lctx, cur,
                    layer->ffn_up,   NULL, NULL,
                    layer->ffn_gate, NULL, NULL,
                    layer->ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, cb, il);
            cb(cur, "ffn_out", il);
        } else {
            GGML_ASSERT(layer->ffn_gate_inp != nullptr);

            struct ggml_tensor * ffn_in = cur; // the MoE and the shared expert both read the post-norm input

            struct ggml_tensor * moe_out = llm_build_moe_ffn(ctx0, lctx, ffn_in,
                    layer->ffn_gate_inp,
                    layer->ffn_up_exps,
                    layer->ffn_gate_exps,
                    layer->ffn_down_exps,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU,
                    true,  // renormalize the selected expert weights (softmax)
                    hparams.expert_weights_scale != 0.0f, hparams.expert_weights_scale,
                    cb, il);
            cb(moe_out, "ffn_moe_out", il);
            cur = moe_out;

            // shared expert with its own sigmoid gate
            if (layer->ffn_up_shexp != nullptr) {
                struct ggml_tensor * shared_gate = llm_build_lora_mm(lctx, ctx0,
                        layer->ffn_gate_inp_shexp, ffn_in);
                cb(shared_gate, "shared_expert_gate", il);

                shared_gate = ggml_sigmoid(ctx0, ggml_cont(ctx0, shared_gate));
                cb(shared_gate, "shared_expert_gate_sigmoid", il);

                struct ggml_tensor * shexp = llm_build_ffn(ctx0, lctx, ffn_in,
                        layer->ffn_up_shexp,   NULL, NULL,
                        layer->ffn_gate_shexp, NULL, NULL,
                        layer->ffn_down_shexp, NULL, NULL,
                        NULL,
                        LLM_FFN_SILU, LLM_FFN_PAR, cb, il);
                cb(shexp, "ffn_shexp", il);

                cur = ggml_add(ctx0, cur, ggml_mul(ctx0, shexp, shared_gate));
            }
            cb(cur, "ffn_out", il);
        }

        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_ffn", il);

        cur = lctx.cvec.apply_to(ctx0, cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }

    if (sub_gf != nullptr) {
        ggml_build_forward_expand(sub_gf, cur);
        sub_gfs.push_back(sub_gf);
        sub_gf = nullptr;
    }

    // output norm and lm_head
    if (my_rank == 0) {
        sub_gf = ggml_new_graph_custom(ctx0, llama_model_max_nodes(model), false);

        cur = llm_build_out_embd(ctx0, lctx, hparams, cb);

        cur = llm_build_norm(ctx0, cur, hparams, model.output_norm, NULL, LLM_NORM_RMS, cb, -1);
        cb(cur, "result_norm", -1);

        cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);
        cb(cur, "result_output", -1);

        ggml_build_forward_expand(sub_gf, cur);
        sub_gfs.push_back(sub_gf);
        sub_gf = nullptr;
    }

    return sub_gfs;
}
