#pragma once

#include "llama-impl.h"

#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-kv-cache.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

// the ZeroMQ members below are held by pointer only, so a forward declaration
// keeps zmq.hpp out of every TU that includes this header (llama.cpp and
// llama-dist.cpp include it where the sockets are actually used)
namespace zmq {
    class context_t;
    class socket_t;
}

//
// context
//
// extracted from llama.cpp
//

struct llama_context {
    llama_context(const llama_model & model)
        : model(model)
        , t_start_us(model.t_start_us)
        , t_load_us(model.t_load_us) {}

    ~llama_context() {
        for (ggml_backend_sched_t s : sched) {
            ggml_backend_sched_free(s);
        }

        for (ggml_backend_t backend : backends) {
            ggml_backend_free(backend);
        }

        ggml_backend_buffer_free(buf_output);
    }

    const struct llama_model  & model;

    struct llama_cparams        cparams;
    struct llama_sbatch         sbatch;
    struct llama_kv_cache       kv_self;
    struct llama_control_vector cvec;

    std::unordered_map<struct llama_lora_adapter *, float> lora_adapters;

    std::vector<ggml_backend_t> backends;
    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    ggml_backend_t backend_cpu = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    bool has_evaluated_once = false;

    mutable int64_t t_start_us;
    mutable int64_t t_load_us;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = -5; // number of eval calls, set to -5 to ignore the first 5 evals

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_t buf_output = nullptr;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    size_t  logits_size = 0; // capacity (of floats) for logits
    float * logits      = nullptr;

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers
    size_t  output_size = 0; // capacity (of tokens positions) for the output buffers
    int32_t n_outputs   = 0; // number of actually-used outputs in the current ubatch or last logical batch

    bool logits_all = false;

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    size_t  embd_size = 0; // capacity (of floats) for embeddings
    float * embd      = nullptr;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // whether we are computing encoder output or decoder output
    bool is_encoding = false;

    // output of the encoder part of the encoder-decoder models
    std::vector<float> embd_enc;
    std::vector<std::set<llama_seq_id>> seq_ids_enc;

    // memory buffers used to evaluate the model
    std::vector<uint8_t> buf_compute_meta;
    std::vector<ggml_backend_sched_t> sched = {};

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    // input tensors
    struct ggml_tensor * inp_tokens;        // I32 [n_batch]
    struct ggml_tensor * inp_embd;          // F32 [n_embd, n_batch]
    struct ggml_tensor * backend_embd;      // F32 [n_embd, n_tokens]
    struct ggml_tensor * out_embd;          // F32 [n_embd, n_outputs]
    struct ggml_tensor * inp_pos;           // I32 [n_batch]
    struct ggml_tensor * inp_out_ids;       // I32 [n_outputs]
    struct ggml_tensor * inp_KQ_mask;       // F32 [kv_size, n_batch]
    struct ggml_tensor * inp_KQ_mask_swa;   // F32 [kv_size, n_batch]
    struct ggml_tensor * inp_K_shift;       // I32 [kv_size]
    struct ggml_tensor * inp_mean;          // F32 [n_batch, n_batch]
    struct ggml_tensor * inp_cls;           // I32 [n_batch]
    struct ggml_tensor * inp_s_copy;        // I32 [kv_size]
    struct ggml_tensor * inp_s_mask;        // F32 [1, n_kv]
    struct ggml_tensor * inp_s_seq;         // I32 [n_kv, n_batch]
    struct ggml_tensor * inp_pos_bucket;    // I32 [n_batch|n_kv, n_batch]
    struct ggml_tensor * inp_embd_enc;      // F32 [n_embd, n_outputs_enc]
    struct ggml_tensor * inp_KQ_mask_cross; // F32 [n_outputs_enc, n_batch]

    // sockets
    std::string      master_ip     = "127.0.0.1";
    std::string      next_node_ip  = "127.0.0.1";
    uint32_t         data_port     = 9000;
    uint32_t         signal_port   = 10000;
    zmq::context_t * sock_context  = nullptr;
    zmq::socket_t  * send_socket   = nullptr; 
    zmq::socket_t  * recv_socket   = nullptr; 
    zmq::socket_t  * master_socket = nullptr;
    zmq::socket_t  * signal_socket = nullptr;
};

//
// internal helpers shared by llama.cpp / llama-state.cpp / llama-context.cpp
// (definitions moved to llama-context.cpp)
//

// output buffers (llama-context.cpp)
size_t llama_output_reserve(llama_context & lctx, size_t n_outputs);
void   llama_output_reorder(struct llama_context * ctx);

// kv-cache free helpers, the struct lives in llama-kv-cache.h
bool      llama_kv_cache_init(
                  struct llama_kv_cache & cache,
                    const llama_context * ctx,
                                ggml_type   type_k,
                                ggml_type   type_v,
                                 uint32_t   kv_size,
                                     bool   offload);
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

// graph building / decode (llama-context.cpp)
std::vector<struct ggml_cgraph *> llama_build_graph(
        llama_context &      lctx,
        const llama_ubatch & batch,
        bool                 worst_case);
int  llama_decode_internal(llama_context & lctx, llama_batch batch_all, bool server_mode);
int  llama_encode_internal(llama_context & lctx, llama_batch batch);
void llama_kv_cache_defrag_internal(struct llama_context & lctx);
void llama_kv_cache_update_internal(struct llama_context & lctx);
