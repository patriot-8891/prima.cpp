#pragma once

#include "llama.h"
#include "llama-ubatch.h"

#include "ggml.h"

#include "zmq.hpp"

#include <cstdint>
#include <vector>

struct TopoRebuildHelperInfo;

//
// distributed inference (world > 1) helpers
//
// layer-window mapping and the zero-copy wire protocol shared between
// the master rank and the workers. the socket lifecycle itself currently
// lives in llama.cpp (it needs the full llama_context definition)
//

bool this_layer_is_mine(
        uint32_t layer_id,
        uint32_t n_world,
        uint32_t my_rank,
        const uint32_t * n_layer_window);

int32_t map_layer_to_local_id(
        uint32_t layer_id,
        uint32_t n_world,
        uint32_t my_rank,
        const uint32_t * n_layer_window);

int32_t map_layer_to_subgf_id(
        uint32_t il,
        uint32_t my_rank,
        uint32_t n_world,
        const uint32_t * n_layer_window);

struct input_tensors {
    ggml_tensor * sub_gf_out;
    ggml_tensor * inp_pos;
};

struct sync_meta {
    int32_t         n_tokens = 0;
    llama_pos    *  pos      = nullptr;
    int32_t      *  n_seq_id = nullptr;
    llama_seq_id ** seq_id   = nullptr;
    int8_t       *  logits   = nullptr;

    llama_pos all_pos_0;
    llama_pos all_pos_1;
    uint32_t  n_ctx          = 0;

    // signal to clear the kv cache
    bool clear_kv_cache        = false;

    // signal to remove a kv cache sequence
    bool kv_seq_rm             = false;
    llama_seq_id rm_seq_id     = 0;
    llama_pos    rm_p0         = 0;
    llama_pos    rm_p1         = 0;

    // signal to add a kv cache sequence
    bool kv_seq_add            = false;
    llama_seq_id add_seq_id    = 0;
    llama_pos    add_p0        = 0;
    llama_pos    add_p1        = 0;
    llama_pos    add_delta     = 0;

    // signal to copy a kv cache sequence
    bool kv_seq_cp             = false;
    llama_seq_id cp_src_seq_id = 0;
    llama_seq_id cp_dst_seq_id = 0;
    llama_pos    cp_p0         = 0;
    llama_pos    cp_p1         = 0;

    bool kv_seq_keep           = false;
    llama_seq_id keep_seq_id   = 0;

    // signal to divide the kv cache range
    bool kv_seq_div            = false;
    llama_seq_id div_seq_id    = 0;
    llama_pos    div_p0        = 0;
    llama_pos    div_p1        = 0;
    int          div_factor    = 1;
};

std::vector<zmq::message_t> topohelper_to_messages(
        const TopoRebuildHelperInfo * infos,
                         uint32_t n_world);

void llama_send_meta   (zmq::socket_t & socket, struct sync_meta * meta, bool align_seq_ids = false);
int  llama_recv_meta   (zmq::socket_t & socket, struct sync_meta * meta);

void llama_send_tensors(zmq::socket_t & socket, struct llama_ubatch * ubatch, struct input_tensors * tensors);
void llama_recv_tensors(zmq::socket_t & socket, struct llama_ubatch * ubatch, const bool is_out_embd = false);
