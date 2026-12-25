#pragma once

#include "llama.h"
#include "llama-kv-cache.h"
#include "llama-batch.h"

#include <vector>

struct ggml_cgraph;
struct llama_context;
struct llama_model;

//
// internal helpers shared by llama.cpp / llama-state.cpp / llama-context.cpp
// (definitions live in llama-context.cpp)
//

// output buffers
size_t llama_output_reserve(struct llama_context & lctx, size_t n_outputs);
void   llama_output_reorder(struct llama_context * ctx);

// kv-cache helpers, the struct lives in llama-kv-cache.h
bool      llama_kv_cache_init(
                  struct llama_kv_cache & cache,
                    const llama_context * ctx,
                                ggml_type   type_k,
                                ggml_type   type_v,
                                 uint32_t   kv_size,
                                     bool   offload,
                                     int    layer_mode = 0); // 0 = all layers, 1 = attention-only layers (hybrid), 2 = recurrent-only layers (hybrid)
bool      llama_kv_cache_find_slot(struct llama_kv_cache & cache, const struct llama_ubatch & batch);
bool      llama_kv_cache_seq_rm(
                  struct llama_kv_cache & cache,
                          llama_seq_id     seq_id,
                              llama_pos     p0,
                              llama_pos     p1);
void      llama_kv_cache_seq_cp(
                  struct llama_kv_cache & cache,
                          llama_seq_id     seq_id_src,
                          llama_seq_id     seq_id_dst,
                              llama_pos     p0,
                              llama_pos     p1);
void      llama_kv_cache_clear(struct llama_kv_cache & cache);
void      llama_kv_cache_seq_keep(struct llama_kv_cache & cache, llama_seq_id seq_id);
void      llama_kv_cache_seq_add(
                  struct llama_kv_cache & cache,
                          llama_seq_id     seq_id,
                              llama_pos     p0,
                              llama_pos     p1,
                              llama_pos     delta);
void      llama_kv_cache_seq_div(
                  struct llama_kv_cache & cache,
                          llama_seq_id     seq_id,
                              llama_pos     p0,
                              llama_pos     p1,
                                      int   d);
void      llama_kv_cache_defrag(struct llama_kv_cache & cache);
uint32_t  llama_kv_cache_cell_max(const struct llama_kv_cache & cache);
llama_pos llama_kv_cache_seq_pos_max(struct llama_kv_cache & cache, llama_seq_id seq_id);

// graph building / decode
std::vector<struct ggml_cgraph *> llama_build_graph(
        struct llama_context & lctx,
        const llama_ubatch &   batch,
        bool                   worst_case);
int  llama_decode_internal(struct llama_context & lctx, llama_batch batch_all, bool server_mode);
int  llama_encode_internal(struct llama_context & lctx, llama_batch batch);
void llama_kv_cache_defrag_internal(struct llama_context & lctx);
void llama_kv_cache_update_internal(struct llama_context & lctx);
