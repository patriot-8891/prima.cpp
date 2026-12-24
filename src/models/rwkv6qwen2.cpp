//
// RWKV6-Qwen2
//
// llm_build_context::build_rwkv6qwen2 - extracted from llama-graph.cpp
// the other architectures live in src/models/unsupported.cpp
//

#include "llama-graph.h"

#include <cfloat>
#include <cmath>
#include <vector>

std::vector<ggml_cgraph *> llm_build_context::build_rwkv6qwen2() {
    // Token shift state dimension is 1 * n_embd for this variant
    GGML_ASSERT(n_embd == hparams.n_embd_k_s());

    const int64_t n_seqs = batch.n_seqs;
    const int64_t n_seq_tokens = batch.n_seq_tokens;
    const int64_t n_tokens = batch.n_tokens;
    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(batch.equal_seqs);
    GGML_ASSERT(n_tokens == n_seq_tokens * n_seqs);

    std::vector<struct ggml_cgraph *> sub_gfs;
    struct ggml_cgraph * sub_gf = nullptr;
    struct ggml_tensor * cur    = nullptr;
    struct ggml_tensor * inpL   = nullptr;
    struct ggml_tensor * inpB   = nullptr;
    const  uint32_t      n_world = this->cparams.n_world;
    const  uint32_t      my_rank = this->cparams.rank;
    const  uint32_t    * n_layer_window = this->cparams.n_layer_window;

    struct ggml_tensor * state_copy = build_inp_s_copy();
    struct ggml_tensor * state_mask = build_inp_s_mask();

    if (my_rank == 0) {
        sub_gf = ggml_new_graph_custom(ctx0, llama_model_max_nodes(model), false);
        inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
        ggml_build_forward_expand(sub_gf, inpL);
        sub_gfs.push_back(sub_gf);
        sub_gf = nullptr;
        inpL   = nullptr;
    }

    inpB = llm_build_backend_embd(ctx0, lctx, hparams, batch, cb);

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

        // (ab)using the KV cache to store the states
        struct ggml_tensor * token_shift = llm_build_copy_mask_state(ctx0,
                sub_gf, kv_self.k_l[local_il], state_copy, state_mask,
                hparams.n_embd_k_s(), kv_self.size, kv_head, n_kv, n_seqs);
        struct ggml_tensor * wkv_states = llm_build_copy_mask_state(ctx0,
                sub_gf, kv_self.v_l[local_il], state_copy, state_mask,
                hparams.n_embd_v_s(), kv_self.size, kv_head, n_kv, n_seqs);

        cur = ggml_reshape_3d(ctx0, inpL, n_embd, n_seq_tokens, n_seqs);
        token_shift = ggml_reshape_3d(ctx0, token_shift, n_embd, 1, n_seqs);

        struct ggml_tensor * x_norm_att = llm_build_norm(ctx0, cur, hparams, layer->attn_norm, layer->attn_norm_b, LLM_NORM_RMS, cb, il);

        struct ggml_tensor * x_prev = ggml_concat(
            ctx0,
            token_shift,
            ggml_view_3d(ctx0, x_norm_att, n_embd, n_seq_tokens - 1, n_seqs, x_norm_att->nb[1], x_norm_att->nb[2], 0),
            1
        );

        cur = llm_build_rwkv6_time_mix(lctx, ctx0, layer, x_norm_att, x_prev, &wkv_states);
        ggml_build_forward_expand(sub_gf, cur);
        ggml_build_forward_expand(
            sub_gf,
            ggml_cpy(
                ctx0,
                wkv_states,
                ggml_view_1d(
                    ctx0,
                    kv_self.v_l[local_il],
                    hparams.n_embd_v_s() * n_seqs,
                    hparams.n_embd_v_s() * kv_head * ggml_element_size(kv_self.v_l[local_il])
                )
            )
        );

        // store the last normed hidden state of each sequence as the new
        // token shift (upstream rwkv6qwen2 semantics)
        struct ggml_tensor * last_norm_att = ggml_view_3d(ctx0, x_norm_att, n_embd, 1, n_seqs, x_norm_att->nb[1], x_norm_att->nb[2], (n_seq_tokens-1)*n_embd*ggml_element_size(x_norm_att));
        ggml_build_forward_expand(
            sub_gf,
            ggml_cpy(
                ctx0,
                ggml_view_1d(ctx0, last_norm_att, n_embd * n_seqs, 0),
                ggml_view_1d(ctx0, kv_self.k_l[local_il], hparams.n_embd_k_s() * n_seqs, hparams.n_embd_k_s() * kv_head * ggml_element_size(kv_self.k_l[local_il]))
            )
        );

        struct ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur   = ggml_reshape_2d(ctx0, cur,     n_embd, n_tokens);
        ffn_inp = ggml_reshape_2d(ctx0, ffn_inp, n_embd, n_tokens);

        if (il == n_layer - 1) {
            struct ggml_tensor * inp_out_ids = build_inp_out_ids();
            cur     = ggml_get_rows(ctx0, cur,     inp_out_ids);
            ffn_inp = ggml_get_rows(ctx0, ffn_inp, inp_out_ids);
        }

        cur = llm_build_norm(ctx0, ffn_inp, hparams, layer->ffn_norm, layer->ffn_norm_b, LLM_NORM_RMS, cb, il);
        cb(cur, "ffn_norm", il);

        cur = llm_build_ffn(ctx0, lctx, cur,
                model.layers[local_il].ffn_up,   NULL, NULL,
                model.layers[local_il].ffn_gate, NULL, NULL,
                model.layers[local_il].ffn_down, NULL, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, cb, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);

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

    if (my_rank == 0) {
        sub_gf = ggml_new_graph_custom(ctx0, llama_model_max_nodes(model), false);

        cur = llm_build_out_embd(ctx0, lctx, hparams, cb);

        cur = llm_build_norm(ctx0, cur, hparams, model.output_norm, model.output_norm_b, LLM_NORM_RMS, cb, -1);
        cb(cur, "result_norm", -1);

        cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);
        cb(cur, "result_output", -1);

        ggml_build_forward_expand(sub_gf, cur);
        sub_gfs.push_back(sub_gf);
        sub_gf = nullptr;
    }

    return sub_gfs;
}

