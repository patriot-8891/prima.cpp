#include "llama-impl.h"

#include "llama-context.h"
#include "llama-internal.h"
#include "llama-dist.h"
#include "llama-dist-wire.h"
#include "llama-graph.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "profiler.h"

#ifdef GGML_USE_RPC
#  include "ggml-rpc.h"
#endif

#if defined(GGML_USE_VULKAN)
#  include "ggml-vulkan.h"
#elif defined(GGML_USE_SYCL)
#  include "ggml-sycl.h"
#elif defined(GGML_USE_KOMPUTE)
#  include "ggml-kompute.h"
#elif defined(GGML_USE_CANN)
#  include "ggml-cann.h"
#endif

#include <algorithm>
#include <cassert>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

// TODO: replace with ggml API call
#define QK_K 256
#define MAX_SCHEDULERS 32

#define timer(name) auto _timer_##name = Timer(#name)

struct Timer {
    const char * name;
    int64_t start_time;
    bool enable_timer = false;
    Timer(const char * name) : name(name), start_time(ggml_time_us()) {}
    ~Timer() {
        if (enable_timer) {
            int64_t end_time = ggml_time_us();
            LLAMA_LOG_INFO("\nTime to run %s: %" PRId64 " ms: ", name, (end_time - start_time) / 1000);
        }
    }
};

template<typename LocalFn, typename RemoteFn>
bool kv_cache_op(bool        flag,
                 LocalFn     local_fn,
                 RemoteFn    remote_fn,
                 bool        is_last_dev) {
    if (!flag) return false;
    local_fn();
    if (!is_last_dev) remote_fn();
    return true;
}

//
// kv cache helpers
//

bool llama_kv_cache_init(
             struct llama_kv_cache & cache,
               const llama_context * ctx,
                         ggml_type   type_k,
                         ggml_type   type_v,
                          uint32_t   kv_size,
                              bool   offload,
                              int    layer_mode) {
    const llama_model & model            = ctx->model;
    const llama_cparams & cparams        = ctx->cparams;
    const struct llama_hparams & hparams = model.hparams;
    const int64_t  n_layer               = hparams.n_layer;
    const uint32_t n_world               = cparams.n_world;
    const uint32_t my_rank               = cparams.rank;
    const uint32_t * n_layer_window      = cparams.n_layer_window;

    // layer_mode: 0 = all layers (default), 1 = attention-only layers of a
    // hybrid model (kv_self), 2 = recurrent-only layers of a hybrid model
    // (kv_recur). Layers skipped by the mode get null k_l/v_l entries.
    GGML_ASSERT(layer_mode == 0 || layer_mode == 1 || layer_mode == 2);

    cache.has_shift = false;
    cache.do_defrag = false;
    if (layer_mode == 0) {
        cache.recurrent = llama_model_is_recurrent(&model);
        cache.hybrid    = false;
    } else {
        cache.recurrent = layer_mode == 2;
        cache.hybrid    = true;
    }
    cache.v_trans   = !cache.recurrent && !cparams.flash_attn;
    cache.head = 0;
    cache.size = kv_size;
    cache.used = 0;
    cache.type_k = type_k;
    cache.type_v = type_v;
    cache.cells.clear();
    cache.cells.resize(kv_size);

    // does this layer belong to this cache?
    auto layer_in_cache = [&](int64_t i) {
        // gemma4-style shared-KV: layers without their own cache reuse a
        // source layer's cache; they get a null slot here. has_kv() is true
        // for every layer of all other architectures (kv_source == il).
        if (!hparams.has_kv(i)) {
            return false;
        }
        switch (layer_mode) {
            case 1:  return !hparams.is_recr(i);
            case 2:  return  hparams.is_recr(i);
            default: return true;
        }
    };

    // count used buffer types
    std::map<ggml_backend_buffer_type_t, int> buft_layer_count;
    int32_t  local_i;
    uint32_t my_layers = 0;

    for (int64_t i = 0; i < n_layer; ++i) {
        if (!this_layer_is_mine(i, n_world, my_rank, n_layer_window)) {
            continue;
        }

        local_i = map_layer_to_local_id(i, n_world, my_rank, n_layer_window);
        GGML_ASSERT(local_i != -1);

        if (!layer_in_cache(i)) {
            continue;
        }

        if (offload) {
            buft_layer_count[model.buft_layer[local_i].buft]++;
        } else {
            buft_layer_count[llama_default_buffer_type_cpu(model, true)]++;
        }

        my_layers++;
    }

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    for (auto & it : buft_layer_count) {
        int n_layers = it.second;
        struct ggml_init_params params = {
            /*.mem_size   =*/ 2u*n_layers*ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for kv cache\n", __func__);
            return false;
        }
        ctx_map[it.first] = ctx;
        cache.ctxs.push_back(ctx);
    }

    cache.k_l.reserve(my_layers);
    cache.v_l.reserve(my_layers);

    for (int i = 0; i < (int) n_layer; i++) {
        if (!this_layer_is_mine(i, n_world, my_rank, n_layer_window)) {
            continue;
        }
        int local_i = map_layer_to_local_id(i, n_world, my_rank, n_layer_window);
        GGML_ASSERT(local_i != -1);

        if (!layer_in_cache(i)) {
            // layer not owned by this cache (hybrid model): keep a null slot
            // so that k_l/v_l stay aligned with the local layer ids
            cache.k_l.push_back(nullptr);
            cache.v_l.push_back(nullptr);
            continue;
        }

        const bool has_attn = layer_mode != 2;
        const bool has_ssm  = layer_mode != 1;
        const uint32_t n_embd_k_gqa = (has_attn ? hparams.n_embd_k_gqa(i) : 0) + (has_ssm ? hparams.n_embd_k_s() : 0);
        const uint32_t n_embd_v_gqa = (has_attn ? hparams.n_embd_v_gqa(i) : 0) + (has_ssm ? hparams.n_embd_v_s() : 0);

        struct ggml_context * ctx = offload ? ctx_map.at(model.buft_layer[local_i].buft) : cache.ctxs.front();
        ggml_tensor * k = ggml_new_tensor_1d(ctx, type_k, n_embd_k_gqa * kv_size);  
        ggml_tensor * v = ggml_new_tensor_1d(ctx, type_v, n_embd_v_gqa * kv_size);  
        ggml_format_name(k, "cache_k_l%d", i);
        ggml_format_name(v, "cache_v_l%d", i);
        cache.k_l.push_back(k);
        cache.v_l.push_back(v);
    }

    // allocate tensors and initialize the buffers to avoid NaNs in the padding
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for kv cache\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        LLAMA_LOG_INFO("%s: %11s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
        cache.bufs.push_back(buf);
    }

    return true;
}

// find an empty slot of size "n_tokens" in the cache
// updates the cache head
// Note: On success, it's important that cache.head points
// to the first cell of the slot.
bool llama_kv_cache_find_slot(
           struct llama_kv_cache & cache,
       const struct llama_ubatch & batch) {
    const uint32_t n_tokens = batch.n_tokens;
    const uint32_t n_seqs   = batch.n_seqs;
    const uint32_t n_seq_tokens = batch.n_seq_tokens;

    if (cache.recurrent) {
        // For recurrent state architectures (like Mamba or RWKV),
        // each cache cell can store the state for a whole sequence.
        // A slot should be always be contiguous.

        // can only process batches with an equal number of new tokens in each sequence
        GGML_ASSERT(batch.equal_seqs);

        int32_t min = cache.size - 1;
        int32_t max = 0;

        // everything should fit if all seq_ids are smaller than the max
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t n_seq_id = batch.n_seq_id[s];
            for (uint32_t j = 0; j < n_seq_id; ++j) {
                const llama_seq_id seq_id = batch.seq_id[s][j];

                if (seq_id < 0 || (uint32_t) seq_id >= cache.size) {
                    // too big seq_id
                    // TODO: would it be possible to resize the cache instead?
                    LLAMA_LOG_ERROR("%s: seq_id=%d >= n_seq_max=%d Try using a bigger --parallel value\n", __func__, seq_id, cache.size);
                    return false;
                }
                if (j > 0) {
                    llama_kv_cell & seq = cache.cells[seq_id];
                    if (seq.tail >= 0) {
                        llama_kv_cell & cell = cache.cells[seq.tail];
                        // clear cells from seq_ids that become shared
                        // (should not normally happen, but let's handle it anyway)
                        cell.seq_id.erase(seq_id);
                        seq.tail = -1;
                        if (cell.seq_id.empty()) {
                            cell.pos = -1;
                            cell.src = -1;
                            cache.used -= 1;
                        }
                    }
                }
            }
        }

#ifndef NDEBUG
        {
            std::vector<int32_t> tails_verif;
            tails_verif.assign(cache.size, -1);
            for (uint32_t i = 0; i < cache.size; ++i) {
                llama_kv_cell & cell = cache.cells[i];
                for (llama_seq_id seq_id : cell.seq_id) {
                    if (tails_verif[seq_id] != -1) {
                        LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tails_verif[seq_id]);
                    }
                    tails_verif[seq_id] = i;
                }
            }
            for (uint32_t i = 0; i < cache.size; ++i) {
                if (tails_verif[i] != cache.cells[i].tail) {
                    LLAMA_LOG_ERROR("%s: wrong tail for seq_id %d, (%d instead of %d)\n", __func__, i, cache.cells[i].tail, tails_verif[i]);
                }
            }
        }
#endif

        // find next empty cell
        uint32_t next_empty_cell = cache.head;

        for (uint32_t i = 0; i < cache.size; ++i) {
            if (next_empty_cell >= cache.size) { next_empty_cell -= cache.size; }
            llama_kv_cell & cell = cache.cells[next_empty_cell];
            if (cell.is_empty()) { break; }
            next_empty_cell += 1;
        }

        // find usable cell range
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const llama_seq_id seq_id = batch.seq_id[s][0];
            llama_kv_cell & seq_meta = cache.cells[seq_id];
            bool has_cell = false;
            if (seq_meta.tail >= 0) {
                llama_kv_cell & cell = cache.cells[seq_meta.tail];
                GGML_ASSERT(cell.has_seq_id(seq_id));
                // does this seq_id "own" the cell?
                if (cell.seq_id.size() == 1) { has_cell = true; }
            }
            if (!has_cell) {
                llama_kv_cell & empty_cell = cache.cells[next_empty_cell];
                GGML_ASSERT(empty_cell.is_empty());
                // copy old tail into the empty cell
                if (seq_meta.tail >= 0) {
                    llama_kv_cell & orig_cell = cache.cells[seq_meta.tail];
                    empty_cell.pos = orig_cell.pos;
                    empty_cell.src = orig_cell.src;
                    orig_cell.seq_id.erase(seq_id);
                    empty_cell.seq_id.insert(seq_id); // will be overwritten
                }
                seq_meta.tail = next_empty_cell;
                // find next empty cell
                if (s + 1 < n_seqs) {
                    next_empty_cell += 1;
                    for (uint32_t i = 0; i < cache.size; ++i) {
                        if (next_empty_cell >= cache.size) { next_empty_cell -= cache.size; }
                        llama_kv_cell & cell = cache.cells[next_empty_cell];
                        if (cell.is_empty()) { break; }
                        next_empty_cell += 1;
                    }
                }
            }
            if (min > seq_meta.tail) { min = seq_meta.tail; }
            if (max < seq_meta.tail) { max = seq_meta.tail; }
        }

        // gather and re-order
        for (uint32_t s = 0; s < n_seqs; ++s) {
            int32_t dst_id = s + min;
            int32_t src_id = cache.cells[batch.seq_id[s][0]].tail;
            if (dst_id != src_id) {
                llama_kv_cell & dst_cell = cache.cells[dst_id];
                llama_kv_cell & src_cell = cache.cells[src_id];

                std::swap(dst_cell.pos, src_cell.pos);
                std::swap(dst_cell.src, src_cell.src);
                std::swap(dst_cell.seq_id, src_cell.seq_id);

                // swap tails (assuming they NEVER overlap)
                for (const llama_seq_id seq_id : src_cell.seq_id) {
                    cache.cells[seq_id].tail = src_id;
                }
                for (const llama_seq_id seq_id : dst_cell.seq_id) {
                    cache.cells[seq_id].tail = dst_id;
                }
            }
        }

        // update the pos of the used seqs
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const llama_pos last_pos = batch.pos[n_seq_tokens * s + n_seq_tokens - 1];
            int32_t cell_id = s + min;
            llama_kv_cell & cell = cache.cells[cell_id];

            if (cell.pos >= 0 && last_pos != cell.pos + (llama_pos) n_seq_tokens) {
                // What should happen when the pos backtracks or skips a value?
                // Clearing the state mid-batch would require special-casing which isn't done.
                LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n",
                    __func__, last_pos, cell.pos, batch.seq_id[s][0], n_seq_tokens);
            }
            cell.pos = last_pos;
            cell.seq_id.clear();
            for (int32_t j = 0; j < batch.n_seq_id[s]; ++j) {
                const llama_seq_id seq_id = batch.seq_id[s][j];
                cell.seq_id.insert(seq_id);
                cache.cells[seq_id].tail = cell_id;
            }
        }

        // allow getting the range of used cells, from head to head + n
        cache.head = min;
        cache.n    = max - min + 1;

        // sanity check
        return cache.n >= n_seqs;
    }
    // otherwise, one cell per token.

    if (n_tokens > cache.size) {
        LLAMA_LOG_ERROR("%s: n_tokens=%d > cache.size=%d\n", __func__, n_tokens, cache.size);
        return false;
    }

    uint32_t n_tested = 0;

    while (true) {
        if (cache.head + n_tokens > cache.size) {
            n_tested += cache.size - cache.head;
            cache.head = 0;
            continue;
        }

        bool found = true;
        for (uint32_t i = 0; i < n_tokens; i++) {
            if (cache.cells[cache.head + i].pos >= 0) {
                found = false;
                cache.head += i + 1;
                n_tested   += i + 1;
                break;
            }
        }

        if (found) {
            break;
        }

        if (n_tested >= cache.size) {
            LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
            return false;
        }
    }

    for (uint32_t s = 0; s < n_seqs; s++) {
        for (uint32_t i = 0; i < n_seq_tokens; ++i) {
            uint32_t k = s*n_seq_tokens + i;
            cache.cells[cache.head + k].pos = batch.pos[k];

            for (int32_t j = 0; j < batch.n_seq_id[s]; j++) {
                cache.cells[cache.head + k].seq_id.insert(batch.seq_id[s][j]);
            }
        }
    }

    cache.used += n_tokens;

    return true;
}

// find how many cells are currently in use
uint32_t llama_kv_cache_cell_max(const struct llama_kv_cache & cache) {
    for (uint32_t i = cache.size; i > 0; --i) {
        const llama_kv_cell & cell = cache.cells[i - 1];

        if (cell.pos >= 0 && !cell.is_empty()) {
            return i;
        }
    }

    return 0;
}

void llama_kv_cache_clear(struct llama_kv_cache & cache) {
    for (int32_t i = 0; i < (int32_t) cache.size; ++i) {
        cache.cells[i].pos = -1;
        cache.cells[i].seq_id.clear();
        cache.cells[i].src = -1;
        cache.cells[i].tail = -1;
    }
    cache.head = 0;
    cache.used = 0;

    for (auto & buf : cache.bufs) {
        ggml_backend_buffer_clear(buf, 0);
    }
}

bool llama_kv_cache_seq_rm(
        struct llama_kv_cache & cache,
                 llama_seq_id   seq_id,
                    llama_pos   p0,
                    llama_pos   p1) {
    uint32_t new_head = cache.size;

    if (p0 < 0) p0 = 0;
    if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();

    // models like Mamba or RWKV can't have a state partially erased
    if (cache.recurrent) {
        if (seq_id >= (int64_t) cache.size) {
            // could be fatal
            return false;
        }
        if (0 <= seq_id) {
            int32_t & tail_id = cache.cells[seq_id].tail;
            if (tail_id >= 0) {
                const llama_kv_cell & cell = cache.cells[tail_id];
                // partial intersection is invalid
                if ((0 < p0 && p0 <= cell.pos) || (0 < p1 && p1 <= cell.pos)) {
                    return false;
                }
                // invalidate tails which will be cleared
                if (p0 <= cell.pos && cell.pos < p1) {
                    tail_id = -1;
                }
            }
        } else {
            // seq_id is negative, then the range should include everything or nothing
            if (p0 != p1 && (p0 != 0 || p1 != std::numeric_limits<llama_pos>::max())) {
                return false;
            }
        }
    }

    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].pos >= p0 && cache.cells[i].pos < p1) {
            if (seq_id < 0) {
                cache.cells[i].seq_id.clear();
            } else if (cache.cells[i].has_seq_id(seq_id)) {
                cache.cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cache.cells[i].is_empty()) {
                // keep count of the number of used cells
                if (cache.cells[i].pos >= 0) cache.used--;

                cache.cells[i].pos = -1;
                cache.cells[i].src = -1;
                if (new_head == cache.size) new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cache.size && new_head < cache.head) cache.head = new_head;

    return true;
}

void llama_kv_cache_seq_cp(
        struct llama_kv_cache & cache,
                 llama_seq_id   seq_id_src,
                 llama_seq_id   seq_id_dst,
                    llama_pos   p0,
                    llama_pos   p1) {
    if (p0 < 0) p0 = 0;
    if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();

    if (cache.recurrent) {
        if ((uint32_t) seq_id_dst < cache.size && (uint32_t) seq_id_src < cache.size) {
            llama_kv_cell & tail_src = cache.cells[seq_id_src];
            llama_kv_cell & tail_dst = cache.cells[seq_id_dst];
            if (tail_dst.tail >= 0) {
                // clear destination seq_id if it wasn't empty
                llama_kv_cell & cell_dst = cache.cells[tail_dst.tail];

                cell_dst.seq_id.erase(seq_id_dst);
                tail_dst.tail = -1;
                if (cell_dst.seq_id.empty()) {
                    cell_dst.pos = -1;
                    cell_dst.delta = -1;
                    cell_dst.src = -1;
                    cache.used -= 1;
                }
            }
            if (tail_src.tail >= 0) {
                llama_kv_cell & cell_src = cache.cells[tail_src.tail];

                cell_src.seq_id.insert(seq_id_dst);
                tail_dst.tail = tail_src.tail;
            }
        }

        return;
    }
    // otherwise, this is the KV cache of a Transformer-like model

    cache.head = 0;

    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].has_seq_id(seq_id_src) && cache.cells[i].pos >= p0 && cache.cells[i].pos < p1) {
            cache.cells[i].seq_id.insert(seq_id_dst);
        }
    }
}

void llama_kv_cache_seq_keep(struct llama_kv_cache & cache, llama_seq_id seq_id) {
    uint32_t new_head = cache.size;

    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.recurrent && (llama_seq_id) i != seq_id) {
            cache.cells[i].tail = -1;
        }
        if (!cache.cells[i].has_seq_id(seq_id)) {
            if (cache.cells[i].pos >= 0) cache.used--;
            cache.cells[i].pos = -1;
            cache.cells[i].src = -1;
            cache.cells[i].seq_id.clear();
            if (new_head == cache.size) new_head = i;
        } else {
            cache.cells[i].seq_id.clear();
            cache.cells[i].seq_id.insert(seq_id);
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cache.size && new_head < cache.head) cache.head = new_head;
}

void llama_kv_cache_seq_add(
        struct llama_kv_cache & cache,
                 llama_seq_id   seq_id,
                    llama_pos   p0,
                    llama_pos   p1,
                    llama_pos   delta) {
    uint32_t new_head = cache.size;

    if (p0 < 0) p0 = 0;
    if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();
    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) return;

    if (cache.recurrent) {
        // for Mamba-like or RWKV models, only the pos needs to be shifted
        if (0 <= seq_id && seq_id < (int64_t) cache.size) {
            const int32_t tail_id = cache.cells[seq_id].tail;
            if (tail_id >= 0) {
                llama_kv_cell & cell = cache.cells[tail_id];
                if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                    cell.pos += delta;
                }
            }
        }
        return;
    }

    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].has_seq_id(seq_id) && cache.cells[i].pos >= p0 && cache.cells[i].pos < p1) {
            cache.has_shift = true;
            cache.cells[i].pos   += delta;
            cache.cells[i].delta += delta;

            if (cache.cells[i].pos < 0) {
                if (!cache.cells[i].is_empty()) {
                    cache.used--;
                }
                cache.cells[i].pos = -1;
                cache.cells[i].seq_id.clear();
                if (new_head == cache.size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    cache.head = new_head != cache.size ? new_head : 0;
}

void llama_kv_cache_seq_div(
        struct llama_kv_cache & cache,
                 llama_seq_id   seq_id,
                    llama_pos   p0,
                    llama_pos   p1,
                          int   d) {
    if (p0 < 0) p0 = 0;
    if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();
    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) return;

    if (cache.recurrent) {
        // for Mamba-like or RWKV models, only the pos needs to be changed
        if (0 <= seq_id && seq_id < (int64_t) cache.size) {
            const int32_t tail_id = cache.cells[seq_id].tail;
            if (tail_id >= 0) {
                llama_kv_cell & cell = cache.cells[tail_id];
                if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                    cell.pos /= d;
                }
            }
        }
        return;
    }

    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].has_seq_id(seq_id) && cache.cells[i].pos >= p0 && cache.cells[i].pos < p1) {
            cache.has_shift = true;

            {
                llama_pos p_old = cache.cells[i].pos;
                cache.cells[i].pos   /= d;
                cache.cells[i].delta += cache.cells[i].pos - p_old;
            }
        }
    }
}

llama_pos llama_kv_cache_seq_pos_max(struct llama_kv_cache & cache, llama_seq_id seq_id) {
    llama_pos result = 0;

    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cache.cells[i].pos);
        }
    }

    return result;
}

void llama_kv_cache_defrag(struct llama_kv_cache & cache) {
    if (!cache.recurrent) {
        cache.do_defrag = true;
    }
}

static uint32_t llama_kv_cache_get_padding(const struct llama_cparams & cparams) {
    // the FA kernels require padding to avoid extra runtime boundary checks
    return cparams.flash_attn ? 256u : 32u;
}
static int get_layer_id(const ggml_tensor * tensor) {
    std::string name(ggml_get_name(tensor));
    std::regex  layer_id_regex(R"(\.([0-9]+)\.)");
    std::smatch match;
    
    if (std::regex_search(name, match, layer_id_regex)) {
        return std::stoi(match[1].str());
    } else {
        return -1;
    }
}



static struct ggml_cgraph * llama_build_graph_defrag(llama_context & lctx, const std::vector<uint32_t> & ids) {
    llama_ubatch dummy = {};
    dummy.equal_seqs = true;

    llm_build_cb cb = [&](struct ggml_tensor * , const char * , int) { };

    struct llm_build_context llm(lctx, dummy, cb, false);

    llm.init();

    struct ggml_cgraph * result = llm.build_defrag(ids);

    llm.free();

    return result;
}

static struct ggml_cgraph * llama_build_graph_k_shift(llama_context & lctx) {
    llama_ubatch dummy = {};
    dummy.equal_seqs = true;

    llm_build_cb cb = [&](struct ggml_tensor * , const char * , int ) { };

    struct llm_build_context llm(lctx, dummy, cb, false);

    llm.init();

    struct ggml_cgraph * result = llm.build_k_shift();

    llm.free();

    return result;
}

std::vector<struct ggml_cgraph *> llama_build_graph(
         llama_context & lctx,
    const llama_ubatch & batch,
                  bool   worst_case) {
    const auto &     model          = lctx.model;
    const uint32_t   n_world        = lctx.cparams.n_world;
    const uint32_t   my_rank        = lctx.cparams.rank;
    const uint32_t * n_layer_window = lctx.cparams.n_layer_window;

    // this callback allows us to apply custom logic to each tensor (e.g. ggml-alloc, offloading, etc.)
    llm_build_cb cb = [&](struct ggml_tensor * cur, const char * name, int il) {
        int sub_gf_id = 0;
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
            sub_gf_id = map_layer_to_subgf_id(il, my_rank, n_world, n_layer_window);
            GGML_ASSERT(sub_gf_id != -1);
        } else {
            ggml_set_name(cur, name);
        }

        if (!lctx.cparams.offload_kqv) {
            if (strcmp(name, "kqv_merged_cont") == 0) {
                // all nodes between the KV store and the attention output are run on the CPU
                ggml_backend_sched_set_tensor_backend(lctx.sched[sub_gf_id], cur, lctx.backend_cpu);
            }
        }

        // norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = false;
        if (batch.n_tokens < 32 || full_offload) {
            if (il != -1 && strcmp(name, "norm") == 0) {
                for (auto * backend : lctx.backends) {
                    int local_id = map_layer_to_local_id(il, n_world, my_rank, n_layer_window);
                    if (ggml_backend_supports_buft(backend, lctx.model.buft_layer[local_id].buft) &&
                        (ggml_backend_supports_op(backend, cur) || ggml_backend_offload_op(backend, cur))) {
                        ggml_backend_sched_set_tensor_backend(lctx.sched[sub_gf_id], cur, backend);
                        break;
                    }
                }
            }
        }
    };

    std::vector<ggml_cgraph *> result = {};

    struct llm_build_context llm(lctx, batch, cb, worst_case);

    llm.init();

    // dynamic KV-store index inputs for the supported archs (see
    // llama_dyn_kv_store_supported) - created once so that every llm_build_kv
    // call in the arch builders picks them up automatically
    if (llm.use_dyn_kv_store()) {
        llm.build_inp_k_idxs();
        llm.build_inp_v_idxs();
    }

    GGML_ASSERT((model.arch == LLM_ARCH_LLAMA || model.arch == LLM_ARCH_QWEN || model.arch == LLM_ARCH_QWEN2 || model.arch == LLM_ARCH_QWEN2MOE || model.arch == LLM_ARCH_QWEN3 || model.arch == LLM_ARCH_QWEN3MOE || model.arch == LLM_ARCH_RWKV6QWEN2 || model.arch == LLM_ARCH_GEMMA3 || model.arch == LLM_ARCH_GEMMA4 || model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE) && "this model is currently not supported.\n");

    switch (model.arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
            {
                result = llm.build_llama();
            } break;
        case LLM_ARCH_BAICHUAN:
            {
                result.push_back(llm.build_baichuan());
            } break;
        case LLM_ARCH_FALCON:
            {
                result.push_back(llm.build_falcon());
            } break;
        case LLM_ARCH_GROK:
            {
                result.push_back(llm.build_grok());
            } break;
        case LLM_ARCH_STARCODER:
            {
                result.push_back(llm.build_starcoder());
            } break;
        case LLM_ARCH_REFACT:
            {
                result.push_back(llm.build_refact());
            } break;
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_NOMIC_BERT:
            {
                result.push_back(llm.build_bert());
            } break;
        case LLM_ARCH_BLOOM:
            {
                result.push_back(llm.build_bloom());
            } break;
        case LLM_ARCH_MPT:
            {
                result.push_back(llm.build_mpt());
            } break;
         case LLM_ARCH_STABLELM:
            {
                result.push_back(llm.build_stablelm());
            } break;
        case LLM_ARCH_QWEN:
            {
                result = llm.build_qwen();
            } break;
        case LLM_ARCH_QWEN2:
            {
                result = llm.build_qwen2();
            } break;
        case LLM_ARCH_QWEN2MOE:
            {
                result = llm.build_qwen2moe();
            } break;
        case LLM_ARCH_QWEN3:
            {
                result = llm.build_qwen3();
            } break;
        case LLM_ARCH_QWEN3MOE:
            {
                result = llm.build_qwen3moe();
            } break;
        case LLM_ARCH_PHI2:
            {
                result.push_back(llm.build_phi2());
            } break;
        case LLM_ARCH_PHI3:
            {
                result.push_back(llm.build_phi3());
            } break;
        case LLM_ARCH_PLAMO:
            {
                result.push_back(llm.build_plamo());
            } break;
        case LLM_ARCH_GPT2:
            {
                result.push_back(llm.build_gpt2());
            } break;
        case LLM_ARCH_CODESHELL:
            {
                result.push_back(llm.build_codeshell());
            } break;
        case LLM_ARCH_ORION:
            {
                result.push_back(llm.build_orion());
            } break;
        case LLM_ARCH_INTERNLM2:
            {
                result.push_back(llm.build_internlm2());
            } break;
        case LLM_ARCH_MINICPM:
            {
                result.push_back(llm.build_minicpm());
            } break;
        case LLM_ARCH_MINICPM3:
            {
                result.push_back(llm.build_minicpm3());
            } break;
        case LLM_ARCH_GEMMA:
            {
                result.push_back(llm.build_gemma());
            } break;
        case LLM_ARCH_GEMMA2:
            {
                result.push_back(llm.build_gemma2());
            } break;
        case LLM_ARCH_GEMMA3:
            {
                result = llm.build_gemma3();
            } break;
        case LLM_ARCH_GEMMA4:
            {
                result = llm.build_gemma4();
            } break;
        case LLM_ARCH_STARCODER2:
            {
                result.push_back(llm.build_starcoder2());
            } break;
        case LLM_ARCH_MAMBA:
            {
                result.push_back(llm.build_mamba());
            } break;
        case LLM_ARCH_XVERSE:
            {
                result.push_back(llm.build_xverse());
            } break;
        case LLM_ARCH_COMMAND_R:
            {
                result.push_back(llm.build_command_r());
            } break;
        case LLM_ARCH_DBRX:
            {
                result.push_back(llm.build_dbrx());
            } break;
        case LLM_ARCH_OLMO:
            {
                result.push_back(llm.build_olmo());
            } break;
        case LLM_ARCH_OLMOE:
            {
                result.push_back(llm.build_olmoe());
            } break;
        case LLM_ARCH_OPENELM:
            {
                result.push_back(llm.build_openelm());
            } break;
        case LLM_ARCH_GPTNEOX:
            {
                result.push_back(llm.build_gptneox());
            } break;
        case LLM_ARCH_ARCTIC:
            {
                result.push_back(llm.build_arctic());
            } break;
        case LLM_ARCH_DEEPSEEK2:
            {
                result.push_back(llm.build_deepseek2());
            } break;
        case LLM_ARCH_CHATGLM:
            {
                result.push_back(llm.build_chatglm());
            } break;
        case LLM_ARCH_BITNET:
            {
                result.push_back(llm.build_bitnet());
            } break;
        case LLM_ARCH_T5:
            {
                if (lctx.is_encoding) {
                    result.push_back(llm.build_t5_encoder());
                } else {
                    result.push_back(llm.build_t5_decoder());
                }
            } break;
        case LLM_ARCH_T5ENCODER:
            {
                result.push_back(llm.build_t5_encoder());
            } break;
        case LLM_ARCH_JAIS:
            {
                result.push_back(llm.build_jais());
            } break;
        case LLM_ARCH_NEMOTRON:
            {
                result.push_back(llm.build_nemotron());
            } break;
        case LLM_ARCH_EXAONE:
            {
                result.push_back(llm.build_exaone());
            } break;
        case LLM_ARCH_RWKV6:
            {
                result.push_back(llm.build_rwkv6());
            } break;
        case LLM_ARCH_RWKV6QWEN2:
            {
                result = llm.build_rwkv6qwen2();
            } break;
        case LLM_ARCH_QWEN35:
            {
                result = llm.build_qwen35();
            } break;
        case LLM_ARCH_QWEN35MOE:
            {
                result = llm.build_qwen35moe();
            } break;
        case LLM_ARCH_CHAMELEON:
            {
                result.push_back(llm.build_chameleon());
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    // add on pooling layer
    if (lctx.cparams.embeddings) {
        struct ggml_cgraph * pooled_sub_gf = llm.append_pooling(result.back());
        result.back() = pooled_sub_gf; 
    }

    llm.free();

    return result;
}

static void llama_set_k_shift(llama_context & lctx) {
    const int64_t kv_size = lctx.kv_self.size;

    assert(ggml_backend_buffer_is_host(lctx.inp_K_shift->buffer));

    int32_t * data = (int32_t *) lctx.inp_K_shift->data;

    for (int i = 0; i < kv_size; ++i) {
        data[i] = lctx.kv_self.cells[i].delta;
    }
}

static void llama_set_s_copy(llama_context & lctx) {
    const int64_t kv_size = lctx.kv_self.size;

    assert(ggml_backend_buffer_is_host(lctx.inp_s_copy->buffer));

    int32_t * data = (int32_t *) lctx.inp_s_copy->data;

    for (int i = 0; i < kv_size; ++i) {
        data[i] = lctx.kv_self.cells[i].src;
    }
}

static int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;
    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }
    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);
    return relative_bucket;
}

static void llama_view_data(float * data, int n=10) {
    if (data != nullptr && n > 0) {
        for (int i = 0; i < n; i++) LLAMA_LOG_INFO("%f ", data[i]);
        LLAMA_LOG_INFO("\n");
        fflush(stdout);
    }
}

static void llama_view_tensor(struct ggml_tensor * tensor, int n=10, bool is_int32 = false) {
    if (tensor != nullptr && tensor->data != nullptr && n > 0) {
        LLAMA_LOG_INFO("[%s] ", tensor->name);
        if (is_int32) {
            int32_t *data = (int32_t*) tensor->data;
            for (int i = 0; i < n; i++) LLAMA_LOG_INFO("%i ", data[i]);
        } else {
            float *data = (float*) tensor->data;
            for (int i = 0; i < n; i++) LLAMA_LOG_INFO("%f ", data[i]);
        }
        LLAMA_LOG_INFO("\n");
        fflush(stdout);
    }
}

static void llama_set_inputs(llama_context & lctx, const llama_ubatch & batch) {
    //
    // set input data
    //

    const auto & hparams = lctx.model.hparams;
    const auto & cparams = lctx.cparams;
    const auto & kv_self = lctx.kv_self;

    if (batch.activate_input) {
        const int64_t n_tokens = batch.n_tokens;

        if (batch.token) {
            const int64_t size_ = n_tokens * ggml_element_size(lctx.inp_tokens);
            ggml_backend_tensor_set(lctx.inp_tokens, batch.token, 0, size_);
        }

        if (batch.embd) {
            const int64_t n_embd = hparams.n_embd;
            const int64_t size_  = n_tokens * n_embd * ggml_element_size(lctx.inp_embd);
            ggml_backend_tensor_set(lctx.inp_embd, batch.embd, 0, size_);
        }
    } else if (batch.activate_output) {
        if (batch.out_embd && lctx.out_embd) {
            const int64_t n_embd   = lctx.out_embd->ne[0];
            const int64_t n_output = lctx.out_embd->ne[1];
            const int64_t size_    = n_output * n_embd * ggml_element_size(lctx.out_embd);
            ggml_backend_tensor_set(lctx.out_embd, batch.out_embd, 0, size_);
        }
    } else {
        GGML_ASSERT(batch.backend_embd && lctx.backend_embd && lctx.backend_embd->data != nullptr);
        const int64_t n_embd   = lctx.backend_embd->ne[0];
        const int64_t n_tokens = lctx.backend_embd->ne[1];
        const int64_t size_    = n_tokens * n_embd * ggml_element_size(lctx.backend_embd);
        ggml_backend_tensor_set(lctx.backend_embd, batch.backend_embd, 0, size_);
    }

    // NOTE: workers may own subgraphs that do not use some of the shared
    // input tensors (e.g. a window of only gated delta net layers has no
    // positions); such tensors stay unallocated (NULL buffer), skip them
    if (batch.pos && lctx.inp_pos && lctx.inp_pos->buffer) {
        const int64_t n_tokens = batch.n_tokens;

        ggml_backend_tensor_set(lctx.inp_pos, batch.pos, 0, n_tokens*ggml_element_size(lctx.inp_pos));
    }

    if (lctx.inp_out_ids && lctx.inp_out_ids->buffer && (hparams.causal_attn || cparams.pooling_type == LLAMA_POOLING_TYPE_NONE)) {
        GGML_ASSERT(lctx.inp_out_ids && "every model that can must skip unused outputs");
        const int64_t n_tokens = batch.n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_out_ids->buffer));
        int32_t * data = (int32_t *) lctx.inp_out_ids->data;

        if (lctx.n_outputs == n_tokens) {
            for (int i = 0; i < n_tokens; ++i) {
                data[i] = i;
            }
        } else if (batch.output) {
            int32_t n_outputs = 0;
            for (int i = 0; i < n_tokens; ++i) {
                if (batch.output[i]) {
                    data[n_outputs++] = i;
                }
            }
            // the graph needs to have been passed the correct number of outputs
            GGML_ASSERT(lctx.n_outputs == n_outputs);
        } else if (lctx.n_outputs == 1) {
            // only keep last output
            data[0] = n_tokens - 1;
        } else {
            GGML_ASSERT(lctx.n_outputs == 0);
        }
    }

    GGML_ASSERT(
        // (!a || b) is a logical implication (a -> b)
        // !hparams.causal_attn -> !cparams.causal_attn
        (hparams.causal_attn || !cparams.causal_attn) &&
        "causal attention is not supported by this model"
    );

    if (lctx.inp_KQ_mask || lctx.inp_KQ_mask_swa) {
        // NOTE: hparams.causal_attn indicates the model is capable of generation and uses the kv cache.
        if (cparams.causal_attn && !lctx.is_encoding) {
            const int64_t n_kv         = kv_self.n;
            const int64_t n_tokens     = batch.n_tokens;
            const int64_t n_seq_tokens = batch.n_seq_tokens;
            const int64_t n_seqs       = batch.n_seqs;


            float * data     = nullptr;
            float * data_swa = nullptr;

            // NOTE: the inp tensors may exist but not be allocated when none
            // of the layers owned by this rank uses them (windowed world>1)
            if (lctx.inp_KQ_mask && lctx.inp_KQ_mask->buffer) {
                GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_KQ_mask->buffer));
                data = (float *) lctx.inp_KQ_mask->data;
            }

            if (lctx.inp_KQ_mask_swa && lctx.inp_KQ_mask_swa->buffer) {
                GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_KQ_mask_swa->buffer));
                data_swa = (float *) lctx.inp_KQ_mask_swa->data;
            }

            // For causal attention, use only the previous KV cells
            // of the correct sequence for each token of the batch.
            // It's assumed that if a token in the batch has multiple sequences, they are equivalent.
            for (int h = 0; h < 1; ++h) {
                for (int s = 0; s < n_seqs; ++s) {
                    const llama_seq_id seq_id = batch.seq_id[s][0];

                    for (int j = 0; j < n_seq_tokens; ++j) {
                        const llama_pos pos = batch.pos[s*n_seq_tokens + j];

                        for (int i = 0; i < n_kv; ++i) {
                            float f;
                            if (!kv_self.cells[i].has_seq_id(seq_id) || kv_self.cells[i].pos > pos) {
                                f = -INFINITY;
                            } else {
                                if (hparams.use_alibi) {
                                    f = -std::abs(kv_self.cells[i].pos - pos);
                                } else {
                                    f = 0.0f;
                                }
                            }

                            if (data) {
                                data[h*(n_kv*n_tokens) + s*(n_kv*n_seq_tokens) + j*n_kv + i] = f;
                            }

                            // may need to cut off old tokens for sliding window
                            if (data_swa) {
                                if (pos - kv_self.cells[i].pos >= (int32_t)hparams.n_swa) {
                                    f = -INFINITY;
                                }
                                data_swa[h*(n_kv*n_tokens) + s*(n_kv*n_seq_tokens) + j*n_kv + i] = f;
                            }
                        }
                    }
                }

                if (data) {
                    for (int i = n_tokens; i < GGML_PAD(n_tokens, GGML_KQ_MASK_PAD); ++i) {
                        for (int j = 0; j < n_kv; ++j) {
                            data[h*(n_kv*n_tokens) + i*n_kv + j] = -INFINITY;
                        }
                    }
                }

                if (data_swa) {
                    for (int i = n_tokens; i < GGML_PAD(n_tokens, GGML_KQ_MASK_PAD); ++i) {
                        for (int j = 0; j < n_kv; ++j) {
                            data_swa[h*(n_kv*n_tokens) + i*n_kv + j] = -INFINITY;
                        }
                    }
                }
            }
        } else {
            const int64_t n_tokens     = batch.n_tokens;
            const int64_t n_seq_tokens = batch.n_seq_tokens;
            const int64_t n_seqs       = batch.n_seqs;
            // when using kv cache, the mask needs to match the kv cache size
            const int64_t n_stride = hparams.causal_attn && !lctx.is_encoding ? kv_self.n : n_tokens;

            GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_KQ_mask->buffer));

            float * data = (float *) lctx.inp_KQ_mask->data;

            for (int h = 0; h < 1; ++h) {
                for (int s1 = 0; s1 < n_seqs; ++s1) {
                    const llama_seq_id seq_id = batch.seq_id[s1][0];

                    for (int j = 0; j < n_seq_tokens; ++j) {
                        const int32_t tj = s1*n_seq_tokens + j;

                        for (int s0 = 0; s0 < n_seqs; ++s0) {
                            for (int i = 0; i < n_seq_tokens; ++i) {
                                const int32_t ti = s0*n_seq_tokens + i;
                                float f = -INFINITY;

                                for (int s = 0; s < batch.n_seq_id[s0]; ++s) {
                                    if (batch.seq_id[s0][s] == seq_id) {
                                        if (hparams.use_alibi) {
                                            f = -std::abs(batch.pos[ti] - batch.pos[tj]);
                                        } else {
                                            f = 0.0f;
                                        }
                                        break;
                                    }
                                }

                                data[h*(n_tokens*n_tokens) + tj*n_stride + ti] = f;
                            }
                        }

                        for (int i = n_tokens; i < n_stride; ++i) {
                            data[h*(n_tokens*n_tokens) + tj*n_stride + i] = -INFINITY;
                        }
                    }
                }
            }
        }
    }

    if (cparams.embeddings && cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN) {
        const int64_t n_tokens     = batch.n_tokens;
        const int64_t n_seq_tokens = batch.n_seq_tokens;
        const int64_t n_seqs       = batch.n_seqs;

        GGML_ASSERT(lctx.inp_mean);
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_mean->buffer));

        float * data = (float *) lctx.inp_mean->data;
        memset(lctx.inp_mean->data, 0, n_tokens * n_tokens * ggml_element_size(lctx.inp_mean));

        std::vector<uint64_t> sum(n_tokens, 0);

        for (int s = 0; s < n_seqs; ++s) {
            const llama_seq_id seq_id = batch.seq_id[s][0];

            // TODO: adapt limits to n_seqs when batch.equal_seqs is true
            GGML_ASSERT(seq_id < n_tokens && "seq_id cannot be larger than n_tokens with pooling_type == MEAN");

            sum[seq_id] += batch.n_seq_tokens;
        }

        std::vector<float> div(n_tokens, 0.0f);
        for (int i = 0; i < n_tokens; ++i) {
            const uint64_t s = sum[i];
            if (s > 0) {
                div[i] = 1.0f/float(s);
            }
        }

        for (int s = 0; s < n_seqs; ++s) {
            const llama_seq_id seq_id = batch.seq_id[s][0];

            for (int i = 0; i < n_seq_tokens; ++i) {
                data[seq_id*n_tokens + s*n_seq_tokens + i] = div[seq_id];
            }
        }
    }

    if (cparams.embeddings && (
                cparams.pooling_type == LLAMA_POOLING_TYPE_CLS ||
                cparams.pooling_type == LLAMA_POOLING_TYPE_RANK)) {
        const int64_t n_tokens     = batch.n_tokens;
        const int64_t n_seq_tokens = batch.n_seq_tokens;
        const int64_t n_seqs       = batch.n_seqs;

        GGML_ASSERT(lctx.inp_cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_cls->buffer));

        uint32_t * data = (uint32_t *) lctx.inp_cls->data;
        memset(lctx.inp_cls->data, 0, n_tokens * ggml_element_size(lctx.inp_cls));

        for (int s = 0; s < n_seqs; ++s) {
            const llama_seq_id seq_id = batch.seq_id[s][0];

            // TODO: adapt limits to n_seqs when batch.equal_seqs is true
            GGML_ASSERT(seq_id < n_tokens && "seq_id cannot be larger than n_tokens with pooling_type == CLS or RANK");

            for (int i = 0; i < n_seq_tokens; ++i) {
                const llama_pos pos = batch.pos[s*n_seq_tokens + i];

                if (pos == 0) {
                    data[seq_id] = s*n_seq_tokens + i;
                }
            }
        }
    }

    if (cparams.embeddings && cparams.pooling_type == LLAMA_POOLING_TYPE_LAST) {
        const int64_t n_tokens     = batch.n_tokens;
        const int64_t n_seq_tokens = batch.n_seq_tokens;
        const int64_t n_seqs       = batch.n_seqs;

        GGML_ASSERT(lctx.inp_cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_cls->buffer));

        uint32_t * data = (uint32_t *) lctx.inp_cls->data;
        memset(lctx.inp_cls->data, 0, n_tokens * ggml_element_size(lctx.inp_cls));

        std::vector<int> last_pos(n_tokens, -1);
        std::vector<int> last_row(n_tokens, -1);

        for (int s = 0; s < n_seqs; ++s) {
            const llama_seq_id seq_id = batch.seq_id[s][0];

            // TODO: adapt limits to n_seqs when batch.equal_seqs is true
            GGML_ASSERT(seq_id < n_tokens && "seq_id cannot be larger than n_tokens with pooling_type == LAST");

            for (int i = 0; i < n_seq_tokens; ++i) {
                const llama_pos pos = batch.pos[s*n_seq_tokens + i];

                if (pos >= last_pos[seq_id]) {
                    last_pos[seq_id] = pos;
                    last_row[seq_id] = s*n_seq_tokens + i;
                }
            }
        }

        for (int i = 0; i < n_tokens; ++i) {
            if (last_row[i] >= 0) {
                data[i] = last_row[i];
            }
        }
    }

    // dynamic KV store indices (graph reuse) - see llm_build_kv_store / build_inp_k_idxs
    if (lctx.inp_k_idxs && lctx.inp_k_idxs->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_k_idxs->buffer));
        int32_t * data = (int32_t *) lctx.inp_k_idxs->data;
        const int32_t head = kv_self.head;
        const int32_t n_tok = batch.n_tokens;
        for (int32_t i = 0; i < n_tok; ++i) {
            data[i] = head + i;
        }
    }

    if (lctx.inp_v_idxs && lctx.inp_v_idxs->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_v_idxs->buffer));
        int32_t * data = (int32_t *) lctx.inp_v_idxs->data;
        const int32_t head = kv_self.head;
        const int32_t kvs  = kv_self.size;
        const int32_t n_tok = batch.n_tokens;
        if (cparams.flash_attn) {
            for (int32_t i = 0; i < n_tok; ++i) {
                data[i] = head + i;
            }
        } else {
            // the V cache is transposed: memory [n_embd_v_gqa][n_ctx]; flat row
            // j = e + t*n_embd_v_gqa (v_cur is [n_embd_v_gqa, n_tokens])
            int64_t nev = -1;
            for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                if (hparams.is_recr(il)) {
                    continue;
                }
                const int64_t vg = hparams.n_embd_v_gqa(il);
                if (nev < 0) {
                    nev = vg;
                } else {
                    GGML_ASSERT(nev == vg);
                }
            }
            GGML_ASSERT(nev > 0);
            for (int32_t t = 0; t < n_tok; ++t) {
                for (int64_t e = 0; e < nev; ++e) {
                    data[t*nev + e] = (int32_t) (e*kvs + head + t);
                }
            }
        }
    }

    if (kv_self.recurrent || kv_self.hybrid) {
        // hybrid models keep the recurrent states in the separate kv_recur cache
        llama_kv_cache & kv_recr = kv_self.hybrid ? lctx.kv_recur : lctx.kv_self;
        const int64_t n_kv = kv_recr.n;

        if (lctx.inp_s_mask && lctx.inp_s_mask->buffer) {
            GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_s_mask->buffer));
            float * data = (float *) lctx.inp_s_mask->data;

            // clear unused states
            for (int i = 0; i < n_kv; ++i) {
                const uint32_t  cell_id = i + kv_recr.head;
                llama_kv_cell & kv_cell = kv_recr.cells[cell_id];

                data[i] = (float) (kv_cell.src >= 0);

                // only clear once
                if (kv_cell.src < 0) {
                    kv_cell.src = cell_id;
                }
            }
        }

        if (lctx.inp_s_copy && lctx.inp_s_copy->buffer) {
            GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_s_copy->buffer));
            int32_t * data = (int32_t *) lctx.inp_s_copy->data;

            // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
            for (uint32_t i = 0; i < n_kv; ++i) {
                const uint32_t  cell_id = i + kv_recr.head;
                llama_kv_cell & kv_cell = kv_recr.cells[cell_id];

                // prevent out-of-bound sources
                if (kv_cell.src < 0 || (uint32_t) kv_cell.src >= kv_recr.size) {
                    kv_cell.src = cell_id;
                }

                data[i] = kv_cell.src;

                // ensure copy only happens once
                if (kv_cell.src != (int32_t) cell_id) {
                    kv_cell.src = cell_id;
                }
            }
        }
    }

    if (lctx.inp_pos_bucket) {
        const int64_t n_tokens = batch.n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_pos_bucket->buffer));
        GGML_ASSERT(!batch.equal_seqs); // TODO: use batch.n_seqs instead of failing

        int32_t * data = (int32_t *) lctx.inp_pos_bucket->data;

        if (!lctx.is_encoding) {
            const int64_t n_kv = kv_self.n;
            for (int h = 0; h < 1; ++h) {
                for (int j = 0; j < n_tokens; ++j) {
                    for (int i = 0; i < n_kv; ++i) {
                        data[h*(n_kv*n_tokens) + j*n_kv + i] = llama_relative_position_bucket(lctx.kv_self.cells[i].pos, batch.pos[j], hparams.n_rel_attn_bkts, lctx.is_encoding);
                    }
                }
            }
        } else {
            for (int h = 0; h < 1; ++h) {
                for (int j = 0; j < n_tokens; ++j) {
                    for (int i = 0; i < n_tokens; ++i) {
                        data[h*(n_tokens*n_tokens) + j*n_tokens + i] = llama_relative_position_bucket(batch.pos[i], batch.pos[j], hparams.n_rel_attn_bkts, lctx.is_encoding);
                    }
                }
            }
        }
    }

    if (!lctx.is_encoding && lctx.inp_embd_enc) {
        assert(lctx.inp_embd_enc->type == GGML_TYPE_F32);
        assert((size_t) ggml_nelements(lctx.inp_embd_enc) == lctx.embd_enc.size());

        ggml_backend_tensor_set(lctx.inp_embd_enc, lctx.embd_enc.data(), 0, ggml_nbytes(lctx.inp_embd_enc));
    }

    if (!lctx.is_encoding && lctx.inp_KQ_mask_cross) {
        const int64_t n_output_enc = lctx.embd_enc.size() / hparams.n_embd;
        const int64_t n_tokens = batch.n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_KQ_mask_cross->buffer));
        GGML_ASSERT(!batch.equal_seqs); // TODO: use batch.n_seqs instead of failing

        float * data = (float *) lctx.inp_KQ_mask_cross->data;

        for (int h = 0; h < 1; ++h) {
            for (int j = 0; j < n_tokens; ++j) {
                for (int i = 0; i < n_output_enc; ++i) {
                    float f = -INFINITY;
                    for (int s = 0; s < batch.n_seq_id[j]; ++s) {
                        const llama_seq_id seq_id = batch.seq_id[j][s];
                        if (lctx.seq_ids_enc[i].find(seq_id) != lctx.seq_ids_enc[i].end()) {
                            f = 0.0f;
                        }
                    }
                    data[h*(n_output_enc*n_tokens) + j*n_output_enc + i] = f;
                }
            }

            for (int i = n_tokens; i < GGML_PAD(n_tokens, GGML_KQ_MASK_PAD); ++i) {
                for (int j = 0; j < n_output_enc; ++j) {
                    data[h*(n_output_enc*n_tokens) + i*n_output_enc + j] = -INFINITY;
                }
            }
        }
    }
}

// Make sure enough space is available for outputs.
// Returns max number of outputs for which space was reserved.
size_t llama_output_reserve(llama_context & lctx, size_t n_outputs) {
    const auto & cparams = lctx.cparams;
    const auto & hparams = lctx.model.hparams;

    const size_t n_outputs_max = std::max(n_outputs, (size_t) cparams.n_seq_max);

    const auto n_batch = cparams.n_batch;
    const auto n_vocab = hparams.n_vocab;
    const auto n_embd  = hparams.n_embd;

    // TODO: use a per-batch flag for logits presence instead
    const bool has_logits = !cparams.embeddings;
    const bool has_embd   =  cparams.embeddings && (cparams.pooling_type == LLAMA_POOLING_TYPE_NONE);

    const size_t logits_size = has_logits ? n_vocab * n_outputs_max : 0;
    const size_t embd_size   = has_embd   ?  n_embd * n_outputs_max : 0;

    if (lctx.output_ids.empty()) {
        // init, never resized afterwards
        lctx.output_ids.resize(n_batch);
    }

    const size_t prev_size = lctx.buf_output ? ggml_backend_buffer_get_size(lctx.buf_output) : 0;
    const size_t new_size  = (logits_size + embd_size) * sizeof(float);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!lctx.buf_output || prev_size < new_size) {
        if (lctx.buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_INFO("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            ggml_backend_buffer_free(lctx.buf_output);
            lctx.buf_output = nullptr;
            lctx.logits = nullptr;
            lctx.embd = nullptr;
        }

        lctx.buf_output = ggml_backend_buft_alloc_buffer(llama_default_buffer_type_cpu(lctx.model, true), new_size);
        if (lctx.buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(lctx.buf_output);

    lctx.logits              = has_logits ? output_base : nullptr;
    lctx.embd                = has_embd   ? output_base + logits_size : nullptr;

    lctx.output_size         = n_outputs_max;
    lctx.logits_size         = logits_size;
    lctx.embd_size           = embd_size;

    // set all ids as invalid (negative)
    std::fill(lctx.output_ids.begin(), lctx.output_ids.end(), -1);

    ggml_backend_buffer_clear(lctx.buf_output, 0);

    lctx.n_outputs = 0;

    return n_outputs_max;
}

// make the outputs have the same order they had in the user-provided batch
void llama_output_reorder(struct llama_context * ctx) {
    std::vector<size_t> & out_ids = ctx->sbatch.out_ids;
    if (!out_ids.empty()) {
        uint32_t n_vocab = ctx->model.hparams.n_vocab;
        uint32_t n_embd  = ctx->model.hparams.n_embd;
        int32_t n_outputs = ctx->n_outputs;
        GGML_ASSERT((size_t) n_outputs == out_ids.size());
        // TODO: is there something more efficient which also minimizes swaps?
        // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
        for (int32_t i = 0; i < n_outputs - 1; ++i) {
            int32_t j_min = i;
            for (int32_t j = i + 1; j < n_outputs; ++j) {
                if (out_ids[j] < out_ids[j_min]) {
                    j_min = j;
                }
            }
            if (j_min == i) { continue; }
            std::swap(out_ids[i], out_ids[j_min]);
            if (ctx->logits_size > 0) {
                for (uint32_t k = 0; k < n_vocab; k++) {
                    std::swap(ctx->logits[i*n_vocab + k], ctx->logits[j_min*n_vocab + k]);
                }
            }
            if (ctx->embd_size > 0) {
                for (uint32_t k = 0; k < n_embd; k++) {
                    std::swap(ctx->embd[i*n_embd + k], ctx->embd[j_min*n_embd + k]);
                }
            }
        }
        std::fill(ctx->output_ids.begin(), ctx->output_ids.end(), -1);
        for (int32_t i = 0; i < n_outputs; ++i) {
            ctx->output_ids[out_ids[i]] = i;
        }
        out_ids.clear();
    }
}

static void llama_graph_compute(
          llama_context & lctx,
            ggml_cgraph * gf,
   ggml_backend_sched_t   sched,
                    int   n_threads,
        ggml_threadpool * threadpool) {
    if (lctx.backend_cpu != nullptr) {
        ggml_backend_cpu_set_threadpool(lctx.backend_cpu, threadpool);
        ggml_backend_cpu_set_abort_callback(lctx.backend_cpu, lctx.abort_callback, lctx.abort_callback_data);
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : lctx.set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    auto err = ggml_backend_sched_graph_compute_async(sched, gf);
    if (err != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, err);
    }
}

// distributed wire protocol (sync_meta, input_tensors, send/recv meta and
// tensors) is in llama-dist.h / llama-dist.cpp

static bool is_tensor_loaded(struct ggml_tensor * tensor) {
    void * addr = (void *)tensor->data;
    size_t size = ggml_nbytes(tensor);

    #ifdef _WIN32
        MEMORY_BASIC_INFORMATION mbi;
        size_t bytes_checked = 0;
        while (bytes_checked < size) {
            if (VirtualQuery((char *)addr + bytes_checked, &mbi, sizeof(mbi)) == 0) {
                LLAMA_LOG_ERROR("VirtualQuery failed\n");
                return false;
            }
            if (mbi.State != MEM_COMMIT) {
                return false;  // memory not loaded
            }
            bytes_checked += mbi.RegionSize;
        }
        return true;
    #else
        size_t first     = (size_t)addr;
        size_t last      = first + size;
        long   page_size = sysconf(_SC_PAGESIZE);

        // align addr
        llama_mmap::align_range(&first, &last, page_size);
        size_t len = std::max(last - first, static_cast<size_t>(page_size));
        size_t page_count = len / page_size;

        #ifdef __APPLE__
            char * mincore_res = new char[page_count];
        #else
            unsigned char * mincore_res = new unsigned char[page_count]; // use 'unsigned char' for Linux
        #endif

        // call mincore to check if pages are resident in memory
        if (mincore((void *)first, len, mincore_res) == 0) {
            for (size_t i = 0; i < page_count; ++i) {
                if (!(mincore_res[i] & 1)) {
                    delete[] mincore_res;
                    return false; // page not loaded
                }
            }
            delete[] mincore_res;
            return true; // page loaded
        } else {
            LLAMA_LOG_ERROR("mincore failed\n");
            delete[] mincore_res;
            return false;
        }
    #endif
}

static float is_graph_loaded(struct ggml_cgraph * cgraph) {
    uint32_t n_loaded = 0;
    uint32_t n_total  = 0;
    for (int i = 0; i < ggml_graph_n_leafs(cgraph); i++) {
        struct ggml_tensor * cur = ggml_graph_leaf(cgraph, i); 
        if (strstr(cur->name, "weight") == nullptr || cur->data == nullptr) {
            continue;
        }
        const char * backend_name = ggml_backend_buffer_name(cur->buffer);
        if (backend_name) {
            std::string lower_name(backend_name);
            std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(), 
                           [](unsigned char c) { return std::tolower(c); });
            if (lower_name.find("cuda") != std::string::npos) continue;
        }
        if (is_tensor_loaded(cur)) n_loaded++;
        n_total++;
    }
    return float(n_loaded) / float(n_total) * 100.0f;
}

static void manage_graph_tensors(struct ggml_cgraph * cgraph, int advice, bool force) {
    long page_size = sysconf(_SC_PAGESIZE);

    struct Segment {
        size_t start;
        size_t end;
    };
    std::vector<Segment> segments;

    for (int i = 0; i < ggml_graph_n_leafs(cgraph); i++) {
        struct ggml_tensor * cur = ggml_graph_leaf(cgraph, i);

        if (strstr(cur->name, "weight") == nullptr || cur->data == nullptr) {
            continue;
        }

        const char * backend_name = ggml_backend_buffer_name(cur->buffer);
        if (backend_name) {
            std::string lower_name(backend_name);
            std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(), 
                           [](unsigned char c) { return std::tolower(c); });
            if (lower_name.find("cuda") != std::string::npos) continue;
        }

        size_t size  = ggml_nbytes(cur);
        size_t first = reinterpret_cast<size_t>(cur->data);
        size_t last  = first + size;
        
        first = first - (first % page_size);
        if (last % page_size != 0) {
            last = last + (page_size - (last % page_size));
        }
        segments.push_back({first, last});
    }

    if (segments.empty()) return;

    std::sort(segments.begin(), segments.end(), [](const Segment & a, const Segment & b) { 
        return a.start < b.start; 
    });

    std::vector<Segment> merged_segments;
    merged_segments.push_back(segments[0]);
    for (size_t i = 1; i < segments.size(); i++) {
        Segment & last = merged_segments.back();
        if (segments[i].start <= last.end) {
            last.end = std::max(last.end, segments[i].end);
        } else {
            merged_segments.push_back(segments[i]);
        }
    }

    for (const auto & segment : merged_segments) {
        size_t prefetch_dense = 4;
        size_t len = std::max(segment.end - segment.start, static_cast<size_t>(page_size));
        posix_madvise(reinterpret_cast<void *>(segment.start), len, advice); // hint to load into memory
        // force to prefetch data, disabled by default
        if (advice == POSIX_MADV_WILLNEED && force) {
            volatile char * ptr = reinterpret_cast<volatile char *>(segment.start);
            for (size_t off = 0; off < len; off += prefetch_dense * page_size) {
                for (size_t i = 0; i < prefetch_dense; i++) {
                    if (off + i * page_size < len) (void)ptr[off + i * page_size];
                }
            }
        }
    }
}

// decode a batch of tokens by evaluating the transformer
//
//   - lctx:      llama context
//   - batch:     batch to evaluate
//
// return 0 on success
// return positive int on warning
// return negative int on error
//
// hash of everything the decode graph topology depends on (see graph_reuse_state)
static uint64_t llama_graph_reuse_key(const llama_context & lctx, const llama_ubatch & ubatch) {
    auto mix = [](uint64_t h, uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    };

    const auto & cparams  = lctx.cparams;
    const auto & hparams  = lctx.model.hparams;
    const auto & kv_self  = lctx.kv_self;
    const auto & kv_recur = lctx.kv_recur;

    uint64_t h = 0xcbf29ce484222325ull;
    h = mix(h, ubatch.n_tokens);
    h = mix(h, ubatch.n_seqs);
    h = mix(h, ubatch.n_seq_tokens);
    h = mix(h, ubatch.equal_seqs);
    h = mix(h, ubatch.embd != nullptr);
    h = mix(h, ubatch.pos  != nullptr);
    h = mix(h, lctx.n_outputs);
    h = mix(h, kv_self.n);           // KQ_mask / kqv view widths
    h = mix(h, kv_recur.head);       // baked GDN state-row offsets
    h = mix(h, kv_recur.n);          // inp_s_copy / inp_s_mask widths
    h = mix(h, cparams.flash_attn);
    h = mix(h, cparams.embeddings);
    h = mix(h, (uint64_t) (int64_t) lctx.cvec.layer_start);
    h = mix(h, (uint64_t) (int64_t) lctx.cvec.layer_end);
    h = mix(h, lctx.lora_version);
    h = mix(h, hparams.n_layer);
    h = mix(h, cparams.n_ctx);
    return h;
}

int llama_decode_internal(
         llama_context & lctx,
           llama_batch   batch_all,
                  bool   server_mode) {
    const auto   & model   = lctx.model;
    const auto   & hparams = model.hparams;
    const auto   & cparams = lctx.cparams;
    const uint32_t n_world = cparams.n_world;
    const uint32_t my_rank = cparams.rank;

    const uint32_t n_worker    = cparams.n_worker;
    const uint32_t worker_rank = cparams.worker_rank;

    lctx.is_encoding = false;
    const uint32_t n_tokens_all = batch_all.n_tokens;
    if (my_rank != 0) {
        batch_all.token = nullptr;
    }

    GGML_ASSERT(!(my_rank == 0 && n_tokens_all == 0) && "n_tokens == 0 on master node");

    if (batch_all.token) {
        for (uint32_t i = 0; i < n_tokens_all; ++i) {
            if (batch_all.token[i] < 0 || (uint32_t)batch_all.token[i] >= model.vocab.n_vocab) {
                LLAMA_LOG_ERROR("%s: invalid token[%d] = %d\n", __func__, i, batch_all.token[i]);
                return -1;
            }
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    if (lctx.t_compute_start_us == 0) {
        lctx.t_compute_start_us = ggml_time_us();
    }
    lctx.n_queued_tokens += n_tokens_all;

    auto & kv_self = lctx.kv_self;

    const int64_t n_embd  = hparams.n_embd;
    const int64_t n_vocab = hparams.n_vocab;

    uint32_t n_outputs = 0;
    uint32_t n_outputs_prev = 0;

    const auto n_ubatch = cparams.n_ubatch;

    // this indicates we are doing pooled embedding, so we ignore batch.logits and output all tokens
    const bool embd_pooled = cparams.embeddings && cparams.pooling_type != LLAMA_POOLING_TYPE_NONE;

    lctx.embd_seq.clear();

    // count outputs
    if (batch_all.logits && !embd_pooled) {
        for (uint32_t i = 0; i < n_tokens_all; ++i) {
            n_outputs += batch_all.logits[i] != 0;
        }
    } else if (lctx.logits_all || embd_pooled) {
        n_outputs = n_tokens_all;
    } else {
        // keep last output only
        n_outputs = 1;
    }

    sync_meta meta;
    meta.n_ctx = cparams.n_ctx;
    bool is_last_dev = (worker_rank == n_worker - 1);

    if (my_rank != 0) {
        if (llama_recv_meta(*lctx.recv_socket, &meta) == -1) {
            return -1;
        }

        if (meta.n_tokens > 0) {
            batch_all.n_tokens = meta.n_tokens;
            if (meta.pos != nullptr) {
                batch_all.pos = (llama_pos *) malloc(meta.n_tokens * sizeof(llama_pos));
                std::memcpy(batch_all.pos, meta.pos, meta.n_tokens * sizeof(llama_pos));
            }
            if (meta.n_seq_id != nullptr) {
                batch_all.n_seq_id = (int32_t *) malloc(meta.n_tokens * sizeof(int32_t));
                std::memcpy(batch_all.n_seq_id, meta.n_seq_id, meta.n_tokens * sizeof(int32_t));
            }
            if (meta.seq_id != nullptr) {
                batch_all.seq_id = (llama_seq_id **) malloc(meta.n_tokens * sizeof(llama_seq_id *));
                for (int32_t i = 0; i < meta.n_tokens; ++i) {
                    batch_all.seq_id[i] = (llama_seq_id *) malloc(sizeof(llama_seq_id));
                    batch_all.seq_id[i][0] = meta.seq_id[i][0];
                }
            }
            if (meta.logits != nullptr) {
                batch_all.logits = (int8_t *) malloc(meta.n_tokens * sizeof(int8_t));
                std::memcpy(batch_all.logits, meta.logits, meta.n_tokens * sizeof(int8_t));
            }
            batch_all.all_pos_0 = meta.all_pos_0;
            batch_all.all_pos_1 = meta.all_pos_1;
        }

        if (kv_cache_op(meta.clear_kv_cache,
                    [&]{ llama_kv_cache_clear       (&lctx); },
                    [&]{ llama_send_kv_cache_clear  (&lctx); },
                    is_last_dev)) {
            LLAMA_LOG_DEBUG("%s: received signal kv_cache_clear\n", __func__);
            return -1;
        }

        if (kv_cache_op(meta.kv_seq_rm,
                    [&]{ llama_kv_cache_seq_rm      (&lctx, meta.rm_seq_id, meta.rm_p0, meta.rm_p1); },
                    [&]{ llama_send_kv_cache_seq_rm (&lctx, meta.rm_seq_id, meta.rm_p0, meta.rm_p1); },
                    is_last_dev)) {
            LLAMA_LOG_DEBUG("%s: received signal kv_cache_seq_rm\n", __func__);
            return -1;
        }

        if (kv_cache_op(meta.kv_seq_add,
                    [&]{ llama_kv_cache_seq_add     (&lctx, meta.add_seq_id, meta.add_p0, meta.add_p1, meta.add_delta); },
                    [&]{ llama_send_kv_cache_seq_add(&lctx, meta.add_seq_id, meta.add_p0, meta.add_p1, meta.add_delta); },
                    is_last_dev)) {
            LLAMA_LOG_DEBUG("%s: received signal kv_cache_seq_add\n", __func__);
            return -1;
        }

        if (kv_cache_op(meta.kv_seq_cp,
                    [&]{ llama_kv_cache_seq_cp      (&lctx, meta.cp_src_seq_id, meta.cp_dst_seq_id, meta.cp_p0, meta.cp_p1); },
                    [&]{ llama_send_kv_cache_seq_cp (&lctx, meta.cp_src_seq_id, meta.cp_dst_seq_id, meta.cp_p0, meta.cp_p1); },
                    is_last_dev)) {
            LLAMA_LOG_DEBUG("%s: received signal kv_cache_seq_cp\n", __func__);
            return -1;
        }

        if (kv_cache_op(meta.kv_seq_keep,
                    [&]{ llama_kv_cache_seq_keep     (&lctx, meta.keep_seq_id); },
                    [&]{ llama_send_kv_cache_seq_keep(&lctx, meta.keep_seq_id); },
                    is_last_dev)) {
            LLAMA_LOG_DEBUG("%s: received signal kv_cache_seq_keep\n", __func__);
            return -1;
        }

        if (kv_cache_op(meta.kv_seq_div,
                    [&]{ llama_kv_cache_seq_div     (&lctx, meta.div_seq_id, meta.div_p0, meta.div_p1, meta.div_factor); },
                    [&]{ llama_send_kv_cache_seq_div(&lctx, meta.div_seq_id, meta.div_p0, meta.div_p1, meta.div_factor); },
                    is_last_dev)) {
            LLAMA_LOG_DEBUG("%s: received signal kv_cache_seq_div\n", __func__);
            return -1;
        }
    }

    if (!is_last_dev) {
        meta.n_tokens  = batch_all.n_tokens;
        meta.pos       = batch_all.pos;
        meta.n_seq_id  = batch_all.n_seq_id;
        meta.seq_id    = batch_all.seq_id;
        meta.logits    = batch_all.logits;
        meta.all_pos_0 = batch_all.all_pos_0;
        meta.all_pos_1 = batch_all.all_pos_1;
        llama_send_meta(*lctx.send_socket, &meta, server_mode);
    } 
    
    // hybrid models also need equal-length sequences (the recurrent-state
    // cache is addressed per sequence)
    const bool recurrent_batch = kv_self.recurrent || kv_self.hybrid;

    lctx.sbatch.from_batch(batch_all, n_embd,
        /* simple_split */ !recurrent_batch,
        /* logits_all   */ n_outputs == n_tokens_all);

    // reserve output buffer
    if (my_rank == 0 && llama_output_reserve(lctx, n_outputs) < n_outputs) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs);
        return -2;
    };

    while (lctx.sbatch.n_tokens > 0) { // handle multiple batches
        llama_ubatch ubatch;
        if (recurrent_batch) {
            if (embd_pooled) {
                // Pooled embeddings cannot be split across ubatches (yet)
                ubatch = lctx.sbatch.split_seq(n_ubatch);
            } else {
                // recurrent model architectures are easier to implement
                // with equal-length sequences
                ubatch = lctx.sbatch.split_equal(n_ubatch);
            }
        } else {
            ubatch = lctx.sbatch.split_simple(n_ubatch);
        }
        const uint32_t n_tokens = ubatch.n_tokens;

        // count the outputs in this u_batch
        int32_t n_outputs_new = 0;
        if (n_outputs == n_tokens_all) {
            n_outputs_new = n_tokens;
        } else {
            GGML_ASSERT(ubatch.output);
            for (uint32_t i = 0; i < n_tokens; i++) {
                n_outputs_new += (int32_t) (ubatch.output[i] != 0);
            }
        }
        // needs to happen before the graph is built
        lctx.n_outputs = n_outputs_new;

        int n_threads = n_tokens == 1 ? cparams.n_threads : cparams.n_threads_batch;
        ggml_threadpool_t threadpool = n_tokens == 1 ? lctx.threadpool : lctx.threadpool_batch;
        GGML_ASSERT(n_threads > 0);

        // non-causal masks do not use the KV cache
        if (hparams.causal_attn) {
            llama_kv_cache_update(&lctx);

            // if we have enough unused cells before the current head ->
            //   better to start searching from the beginning of the cache, hoping to fill it
            if (kv_self.head > kv_self.used + 2 * n_tokens) {
                kv_self.head = 0;
            }

            if (!llama_kv_cache_find_slot(kv_self, ubatch)) {
                return 1;
            }

            // hybrid models: allocate the state cell for the recurrent layers too
            if (kv_self.hybrid && !llama_kv_cache_find_slot(lctx.kv_recur, ubatch)) {
                return 1;
            }

            if (!kv_self.recurrent) {
                // a heuristic, to avoid attending the full cache if it is not yet utilized
                // after enough generations, the benefit from this heuristic disappears
                // if we start defragmenting the cache, the benefit from this will be more important
                const uint32_t pad = llama_kv_cache_get_padding(cparams);
                kv_self.n = std::min(kv_self.size, std::max(pad, GGML_PAD(llama_kv_cache_cell_max(kv_self), pad)));
            }
        }

        // graph reuse: replay the previous decode graph when its topology key
        // matches, skipping llama_build_graph + sched_reset + sched_alloc_graph.
        // The dynamic KV store (set_rows index inputs) makes the graph
        // independent of kv_self.head, which is what allows the replay. On the
        // real qwen35-0.8B this measured ~1 ms/token of build+alloc removed
        // (and pp512 216 -> 258 t/s, because every prefill chunk rebuilds).
        // Works for any rank/world: the cached subgraphs/sched allocations are
        // per-context, and the ZMQ meta/tensor exchange happens outside this
        // path.
        static const bool reuse_disabled = getenv("PRIMA_GRAPH_REUSE_DISABLE") != nullptr;
        const bool can_reuse = llama_dyn_kv_store_supported(lctx.model, kv_self) &&
            !reuse_disabled;

        uint64_t reuse_key = 0;
        if (can_reuse) {
            reuse_key = llama_graph_reuse_key(lctx, ubatch);
        }

        std::vector<ggml_cgraph *> gf;
        bool gf_reused = false;

        if (can_reuse && lctx.graph_reuse.valid && lctx.graph_reuse.key == reuse_key) {
            gf = lctx.graph_reuse.gf;
            gf_reused = true;
            ++lctx.n_graphs_reused;
        }

        if (!gf_reused) {
            for (size_t i = 0; i < lctx.sched.size(); i++) {
                ggml_backend_sched_reset(lctx.sched[i]);
                ggml_backend_sched_set_eval_callback(lctx.sched[i], lctx.cparams.cb_eval, lctx.cparams.cb_eval_user_data);
            }

            gf = llama_build_graph(lctx, ubatch, false);

            GGML_ASSERT(lctx.sched.size() == gf.size());
            for (size_t i = 0; i < (size_t)lctx.sched.size(); ++i) {
                ggml_backend_sched_alloc_graph(lctx.sched[i], gf[i]);
            }

            if (can_reuse) {
                lctx.graph_reuse.valid = true;
                lctx.graph_reuse.key   = reuse_key;
                lctx.graph_reuse.gf    = gf;
            } else {
                lctx.graph_reuse.valid = false;
            }
        }

        // the output is always the last tensor in the graph
        struct ggml_tensor * res        = nullptr;
        struct ggml_tensor * embd       = nullptr;
        struct ggml_tensor * sub_gf_out = nullptr;
        const  int64_t       n_embd     = hparams.n_embd;
        if (my_rank == 0) {
            res  = ggml_graph_node(gf.back(), -1);
            embd = ggml_graph_node(gf.back(), -2);
        }
        
        if (lctx.n_outputs == 0) {
            // no output
            res  = nullptr;
            embd = nullptr;
        } else if (cparams.embeddings) {
            res  = nullptr; // do not extract logits for embedding case
            embd = nullptr;
            for (int i = ggml_graph_n_nodes(gf.back()) - 1; i >= 0; --i) {
                if (strcmp(ggml_graph_node(gf.back(), i)->name, "result_embd_pooled") == 0) {
                    embd = ggml_graph_node(gf.back(), i);
                    break;
                }
            }
            GGML_ASSERT(embd != nullptr && "missing embeddings tensor");
        } else {
            embd = nullptr; // do not extract embeddings when not needed
        }

        ggml_cgraph  * sub_gf    = nullptr;
        const uint32_t n_layer   = hparams.n_layer;
        const char   * layer_str = nullptr;
        int            cur_l     = -1;
        bool           is_output = false;
        bool           is_last_l = false;
        GGML_ASSERT(my_rank == 0 || n_world > 1);
        
        for (size_t i = 0; i < (size_t)gf.size(); ++i) {
            const bool is_out_embd = my_rank == 0 && i == (size_t)gf.size() - 1;
            sub_gf = gf[i];

            // receive data from other nodes
            if (n_world > 1 && !(my_rank == 0 && i == 0) && !(my_rank == 0 && is_last_l)) {
                llama_recv_tensors(*lctx.recv_socket, &ubatch, is_out_embd);
            }

            // ensure ggml_backend_tensor_get_async of the previous subgraph has finished
            if (i > 0 && (n_world == 1 || (my_rank == 0 && is_last_l))) {
                ggml_backend_sched_synchronize(lctx.sched[i - 1]);
            }

            ubatch.activate_input  = (my_rank == 0 && i == 0);
            ubatch.activate_output = (my_rank == 0 && is_out_embd);
            GGML_ASSERT(!(ubatch.activate_input && ubatch.activate_output));
            
            llama_set_inputs(lctx, ubatch);

            {   // compute graph
                timer(llama_graph_compute);
                llama_graph_compute(lctx, sub_gf, lctx.sched[i], n_threads, threadpool); 
            }

            sub_gf_out = ggml_graph_node(sub_gf, -1);
            is_output  = strcmp(sub_gf_out->name, "result_output") == 0;
            if (is_output) {
                break;
            }

            if (strcmp(sub_gf_out->name, "inp_embd") == 0) {
                is_last_l = false;
            } else {
                layer_str = strchr(sub_gf_out->name, '-') + 1;
                cur_l = std::atoi(layer_str);
                is_last_l = (cur_l == static_cast<int>(n_layer) - 1);
            }

            float * embd_buf;
            if (n_world == 1 || (my_rank == 0 && is_last_l)) {
                embd_buf = is_last_l ? ubatch.out_embd : ubatch.backend_embd;
            } else {
                embd_buf = ubatch.backend_embd;
            }
            GGML_ASSERT(embd_buf != nullptr);

            // copy device data to cpu memory
            size_t         buf_size = sub_gf_out->ne[0] * sub_gf_out->ne[1] * sizeof(float);
            ggml_backend_t backend  = ggml_backend_sched_get_tensor_backend(lctx.sched[i], sub_gf_out);
            GGML_ASSERT(buf_size <= ggml_nbytes(sub_gf_out));
            GGML_ASSERT(backend  != nullptr);
            ggml_backend_tensor_get_async(backend, sub_gf_out, embd_buf, 0, buf_size);
            ggml_backend_sched_synchronize(lctx.sched[i]);

            // send the result to the next node or the master
            if (!(n_world == 1 || (my_rank == 0 && is_last_l))) {
                struct input_tensors tensors = {sub_gf_out, lctx.inp_pos};
                const bool is_to_master = my_rank != 0 && is_last_l;
                zmq::socket_t * s = is_to_master ? lctx.master_socket : lctx.send_socket;
                llama_send_tensors(*s, &ubatch, &tensors);
            }

            // overlap memory scheduling with other nodes' communication and computing
            if (cparams.prefetch && n_world > 1) {
                timer(manage_graph_tensors);
                
                int next_gf_id = (i + 1) % gf.size();
                manage_graph_tensors(gf[next_gf_id], POSIX_MADV_WILLNEED, cparams.force);
                if (my_rank == 0 && (is_last_l || (next_gf_id == (int)gf.size() - 1))) {
                    manage_graph_tensors(gf[0], POSIX_MADV_WILLNEED, cparams.force);
                }
            }
        }

        // update the kv ring buffer
        {
            kv_self.head += n_tokens;

            // Ensure kv cache head points to a valid index.
            if (kv_self.head >= kv_self.size) {
                kv_self.head = 0;
            }
        }

        // extract logits
        if (res) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(lctx.sched.back(), res);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(lctx.logits != nullptr);

            float * logits_out = lctx.logits + n_outputs_prev * n_vocab;
            const int32_t n_outputs_new = lctx.n_outputs;

            if (n_outputs_new) {
                GGML_ASSERT( n_outputs_prev + n_outputs_new <= n_outputs);
                GGML_ASSERT((n_outputs_prev + n_outputs_new) * n_vocab <= (int64_t) lctx.logits_size);
                ggml_backend_tensor_get_async(backend_res, res, logits_out, 0, n_outputs_new * n_vocab * sizeof(float));
            }
        }

        // extract embeddings
        if (embd) {
            throw std::runtime_error("embd is currently not supported");

            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(lctx.sched.back(), embd); // todo.
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(lctx.embd != nullptr);
                        float * embd_out = lctx.embd + n_outputs_prev*n_embd;
                        const int32_t n_outputs_new = lctx.n_outputs;

                        if (n_outputs_new) {
                            GGML_ASSERT( n_outputs_prev + n_outputs_new <= n_outputs);
                            GGML_ASSERT((n_outputs_prev + n_outputs_new)*n_embd <= (int64_t) lctx.embd_size);
                            ggml_backend_tensor_get_async(backend_embd, embd, embd_out, 0, n_outputs_new*n_embd*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = lctx.embd_seq;

                        for (uint32_t s = 0; s < ubatch.n_seqs; ++s) {
                            const llama_seq_id seq_id = ubatch.seq_id[s][0];
                            if (embd_seq_out.find(seq_id) != embd_seq_out.end()) {
                                continue;
                            }
                            embd_seq_out[seq_id].resize(n_embd);
                            ggml_backend_tensor_get_async(backend_embd, embd, embd_seq_out[seq_id].data(), (n_embd*seq_id)*sizeof(float), n_embd*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - a single float per sequence
                        auto & embd_seq_out = lctx.embd_seq;

                        for (uint32_t s = 0; s < ubatch.n_seqs; ++s) {
                            const llama_seq_id seq_id = ubatch.seq_id[s][0];
                            if (embd_seq_out.find(seq_id) != embd_seq_out.end()) {
                                continue;
                            }
                            embd_seq_out[seq_id].resize(1);
                            ggml_backend_tensor_get_async(backend_embd, embd, embd_seq_out[seq_id].data(), (seq_id)*sizeof(float), sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }
        n_outputs_prev += lctx.n_outputs;
    }

    if (my_rank == 0) {
        // set output mappings
        bool sorted_output = true;
        GGML_ASSERT(lctx.sbatch.out_ids.size() == n_outputs);

        for (size_t i = 0; i < n_outputs; ++i) {
            size_t out_id = lctx.sbatch.out_ids[i];
            lctx.output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        if (sorted_output) {
            lctx.sbatch.out_ids.clear();
        }

        // set to total number of outputs in the batch, for use in llama_get_logits_ith
        lctx.n_outputs = n_outputs;
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    // llama_synchronize(&lctx);

    // decide if we need to defrag the kv cache
    if (cparams.causal_attn && cparams.defrag_thold >= 0.0f) {
        const float fragmentation = kv_self.n >= 128 ? 1.0f - float(kv_self.used)/float(kv_self.n) : 0.0f;
        // queue defragmentation for next llama_kv_cache_update
        if (fragmentation > cparams.defrag_thold) {
            llama_kv_cache_defrag(kv_self);
        }
    }

    // Reset state for the next token before backend sync, to allow the CPU activities in the reset to
    // overlap with device computation.
    for (size_t i = 0; i < (size_t)lctx.sched.size(); ++i) {
        ggml_backend_sched_reset(lctx.sched[i]);
    }

    return 0;
}

// encode a batch of tokens by evaluating the encoder part of the transformer
//
//   - lctx:      llama context
//   - batch:     batch to evaluate
//
// return 0 on success
// return positive int on warning
// return negative int on error
//
int llama_encode_internal(
         llama_context & lctx,
           llama_batch   batch) {

    lctx.is_encoding = true;

    const uint32_t n_tokens = batch.n_tokens;

    if (n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & model   = lctx.model;
    const auto & hparams = model.hparams;
    const auto & cparams = lctx.cparams;

    GGML_ASSERT((!batch.token && batch.embd) || (batch.token && !batch.embd)); // NOLINT

    if (batch.token) {
        for (uint32_t i = 0; i < n_tokens; ++i) {
            if (batch.token[i] < 0 || (uint32_t)batch.token[i] >= model.vocab.n_vocab) {
                LLAMA_LOG_ERROR("%s: invalid token[%d] = %d\n", __func__, i, batch.token[i]);
                return -1;
            }
        }
    }

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    if (lctx.t_compute_start_us == 0) {
        lctx.t_compute_start_us = ggml_time_us();
    }

    lctx.n_queued_tokens += n_tokens;

    const int64_t n_embd = hparams.n_embd;

    lctx.sbatch.from_batch(batch, n_embd, /* simple_split */ true, /* logits_all */ true);

    const llama_ubatch ubatch = lctx.sbatch.split_simple(n_tokens);

    // reserve output buffer
    if (llama_output_reserve(lctx, n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        lctx.output_ids[i] = i;
    }

    lctx.inp_embd_enc = NULL;
    lctx.n_outputs = n_tokens;

    int n_threads = n_tokens == 1 ? cparams.n_threads : cparams.n_threads_batch;
    ggml_threadpool_t threadpool = n_tokens == 1 ? lctx.threadpool : lctx.threadpool_batch;

    GGML_ASSERT(n_threads > 0);

    ggml_backend_sched_reset(lctx.sched.at(0)); // todo.
    ggml_backend_sched_set_eval_callback(lctx.sched.at(0), lctx.cparams.cb_eval, lctx.cparams.cb_eval_user_data); // todo.

    std::vector<ggml_cgraph *> gf = llama_build_graph(lctx, ubatch, false);

    // the output embeddings after the final encoder normalization
    struct ggml_tensor * embd = nullptr;

    // there are two cases here
    if (llama_model_has_decoder(&lctx.model)) {
        // first case is an encoder-decoder T5 model where embeddings are passed to decoder
        embd = ggml_graph_node(gf.back(), -1); // todo.
        GGML_ASSERT(strcmp(embd->name, "result_norm") == 0 && "missing result_output tensor");
    } else {
        // second case is an encoder-only T5 model
        if (cparams.embeddings) {
            // only output embeddings if required
            embd = ggml_graph_node(gf.back(), -1);  // todo.
            if (strcmp(embd->name, "result_embd_pooled") != 0) {
                embd = ggml_graph_node(gf.back(), -2);  // todo.
            }
            GGML_ASSERT(strcmp(embd->name, "result_embd_pooled") == 0 && "missing embeddings tensor");
        }
    }

    ggml_backend_sched_alloc_graph(lctx.sched.at(0), gf.at(0)); // todo.

    llama_set_inputs(lctx, ubatch);

    llama_graph_compute(lctx, gf.at(0), lctx.sched.at(0), n_threads, threadpool); // todo.

    // extract embeddings
    if (embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(lctx.sched.at(0), embd); // todo.
        GGML_ASSERT(backend_embd != nullptr);

        if (llama_model_has_decoder(&lctx.model)) {
            lctx.embd_enc.resize(n_tokens*n_embd);
            float * embd_out = lctx.embd_enc.data();

            ggml_backend_tensor_get_async(backend_embd, embd, embd_out, 0, n_tokens*n_embd*sizeof(float));
            GGML_ASSERT(!ubatch.equal_seqs); // TODO: handle equal splits

            // remember the sequence ids used during the encoding - needed for cross attention later
            lctx.seq_ids_enc.resize(n_tokens);
            for (uint32_t i = 0; i < n_tokens; i++) {
                for (int s = 0; s < ubatch.n_seq_id[i]; s++) {
                    llama_seq_id seq_id = ubatch.seq_id[i][s];
                    lctx.seq_ids_enc[i].insert(seq_id);
                }
            }
        } else {
            GGML_ASSERT(lctx.embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(lctx.embd != nullptr);
                        float * embd_out = lctx.embd;

                        GGML_ASSERT(n_tokens*n_embd <= (int64_t) lctx.embd_size);
                        ggml_backend_tensor_get_async(backend_embd, embd, embd_out, 0, n_tokens*n_embd*sizeof(float));
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings
                        auto & embd_seq_out = lctx.embd_seq;
                        embd_seq_out.clear();

                        GGML_ASSERT(!ubatch.equal_seqs); // TODO: handle equal splits

                        for (uint32_t i = 0; i < n_tokens; i++) {
                            const llama_seq_id seq_id = ubatch.seq_id[i][0];
                            if (embd_seq_out.find(seq_id) != embd_seq_out.end()) {
                                continue;
                            }
                            embd_seq_out[seq_id].resize(n_embd);
                            ggml_backend_tensor_get_async(backend_embd, embd, embd_seq_out[seq_id].data(), (n_embd*seq_id)*sizeof(float), n_embd*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // TODO: this likely should be the same logic as in llama_decoder_internal, but better to
                        //       wait for an encoder model that requires this pooling type in order to test it
                        //       https://github.com/ggerganov/llama.cpp/pull/9510
                        GGML_ABORT("RANK pooling not implemented yet");
                    }
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }
    }

    // Reset state for the next token before backend sync, to allow the CPU activities in the reset to
    // overlap with device computation.
    ggml_backend_sched_reset(lctx.sched.at(0)); // todo.

    return 0;
}

// find holes from the beginning of the KV cache and fill them by moving data from the end of the cache
void llama_kv_cache_defrag_internal(struct llama_context & lctx) {
    auto & kv_self = lctx.kv_self;

    const auto & hparams = lctx.model.hparams;

    const uint32_t n_layer = hparams.n_layer;

    const uint32_t n_kv   = llama_kv_cache_cell_max(kv_self);
    const uint32_t n_used = kv_self.used;

    assert(n_used <= n_kv);

    //const int64_t t_start = ggml_time_us();

    // number of cells moved
    uint32_t n_moves = 0;

    // each move requires 6*n_layer tensors (see build_defrag)
    //   - source view, destination view, copy operation
    //   - x2 for keys and values
    //const uint32_t max_moves = llama_model_max_nodes(model)/(6*n_layer);
    // TODO: tmp fix https://github.com/ggerganov/llama.cpp/issues/6685#issuecomment-2057579516
    const uint32_t max_moves = (llama_model_max_nodes(lctx.model) - 2*n_layer)/(6*n_layer);

    // determine which KV cells to move where
    //
    //  cell i moves to ids[i]
    //
    //  if ids[i] == i || ids[i] == n_kv, then cell i is not moved
    //
    std::vector<uint32_t> ids(n_kv, n_kv);

    for (uint32_t i0 = 0; i0 < n_used; ++i0) {
        const auto & cell0 = kv_self.cells[i0];

        if (!cell0.is_empty()) {
            ids[i0] = i0;

            continue;
        }

        // found a hole - fill it with data from the end of the cache

        uint32_t nh = 1;

        // determine the size of the hole
        while (i0 + nh < n_used && kv_self.cells[i0 + nh].is_empty()) {
            nh++;
        }

        uint32_t nf = 0;
        uint32_t is = n_kv - 1;

        // starting from the end, find nh non-empty cells
        for (; is > i0; --is) {
            const auto & cell1 = kv_self.cells[is];

            if (cell1.is_empty() || ids[is] != n_kv) {
                continue;
            }

            // non-empty cell which is not yet moved
            nf++;

            if (nf == nh) {
                break;
            }
        }

        // this can only happen if `n_used` is not accurate, which would be a bug
        GGML_ASSERT(nf == nh && "KV defrag bug: nf != nh");

        nf = 0;

        uint32_t i1 = is;

        // are we moving a continuous block of memory?
        bool cont = false;

        // should we stop searching for the next move?
        bool stop = false;

        // go back and move the nf cells to the hole
        for (; i1 < n_kv; ++i1) {
            auto & cell1 = kv_self.cells[i1];

            if (cell1.is_empty() || ids[i1] != n_kv) {
                if (n_moves == max_moves) {
                    stop = true;
                    break;
                }

                cont = false;
                continue;
            }

            // this cell goes to (i0 + nf)
            ids[i1] = i0 + nf;

            // move the cell meta data
            kv_self.cells[i0 + nf] = cell1;

            // clear the old cell and move the head there
            cell1 = llama_kv_cell();
            kv_self.head = n_used;

            if (!cont) {
                n_moves++;
                cont = true;
            }

            nf++;

            if (nf == nh) {
                break;
            }
        }

        if (stop || n_moves == max_moves) {
            break;
        }

        //LLAMA_LOG_INFO("(tmp log) KV defrag: move [%u, %u) to [%u, %u)\n", is, i1 + 1, i0, i0 + nh);

        i0 += nh - 1;
    }

    if (n_moves == 0) {
        return;
    }

    //LLAMA_LOG_INFO("(tmp log) KV defrag cell moves: %u\n", n_moves);

    //LLAMA_LOG_INFO("expected gf nodes: %u\n", 6*n_moves*n_layer);

#if 0
    // CPU defrag
    //
    // TODO: optimizations are possible:
    //       - multiple threads
    //       - avoid copying to the host memory when already there
    //
    // likely not worth the effort, as we have ggml_graph based defrag
    //

    const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa();
    const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa();

    const uint32_t kv_size = kv_self.size;

    std::vector<uint8_t> buf_k;
    std::vector<uint8_t> buf_v;

    for (uint32_t il = 0; il < n_layer; ++il) {
        const size_t k_size_row = ggml_row_size(kv_self.k_l[il]->type, n_embd_k_gqa);
        const size_t k_size     = ggml_row_size(kv_self.k_l[il]->type, n_embd_k_gqa*kv_size);

        const size_t v_size_el = ggml_type_size(kv_self.v_l[il]->type);
        const size_t v_size    = ggml_row_size (kv_self.v_l[il]->type, n_embd_v_gqa*kv_size);

        buf_k.resize(k_size);
        buf_v.resize(v_size);

        ggml_backend_tensor_get(kv_self.k_l[il], buf_k.data(), 0, buf_k.size());
        ggml_backend_tensor_get(kv_self.v_l[il], buf_v.data(), 0, buf_v.size());

        // batch move [i, i+nm) to [id, id+nm)
        // note: cells can move only to a lower index
        for (uint32_t i = 0; i < n_kv; ++i) {
            const uint32_t id = ids[i];

            if (i == id || id == n_kv) {
                continue;
            }

            uint32_t nm = 1;

            while (i + nm < n_kv && ids[i + nm] == id + nm) {
                nm++;
            }

            // move keys
            {
                const int64_t os =  i*k_size_row;
                const int64_t od = id*k_size_row;

                memcpy(buf_k.data() + od, buf_k.data() + os, nm*k_size_row);
            }

            // move values (note: they are transposed)
            {
                const int64_t os =  i;
                const int64_t od = id;

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    memcpy(buf_v.data() + (od + j*kv_size)*v_size_el, buf_v.data() + (os + j*kv_size)*v_size_el, nm*v_size_el);
                }
            }

            i += nm - 1;
        }

        ggml_backend_tensor_set(kv_self.k_l[il], buf_k.data(), 0, buf_k.size());
        ggml_backend_tensor_set(kv_self.v_l[il], buf_v.data(), 0, buf_v.size());
    }
#else
    // ggml_graph defrag

    ggml_backend_sched_reset(lctx.sched.at(0)); // todo.

    ggml_cgraph * gf = llama_build_graph_defrag(lctx, ids);

    llama_graph_compute(lctx, gf, lctx.sched.at(0), lctx.cparams.n_threads, lctx.threadpool); // todo.
#endif

    //const int64_t t_end = ggml_time_us();

    //LLAMA_LOG_INFO("(tmp log) KV defrag time: %.3f ms\n", (t_end - t_start)/1000.0);
}

void llama_kv_cache_update_internal(struct llama_context & lctx) {
    bool need_reserve = false;

    // apply K-shift if needed
    if (lctx.model.hparams.rope_type != LLAMA_ROPE_TYPE_NONE && lctx.kv_self.has_shift) {
        if (lctx.model.arch == LLM_ARCH_DEEPSEEK2) { // not supported due to MLA
            GGML_ABORT("Deepseek2 does not support K-shift");
        }

        auto * sched = lctx.sched.at(0);

        ggml_backend_sched_reset(sched);

        ggml_cgraph * gf = llama_build_graph_k_shift(lctx);

        ggml_backend_sched_alloc_graph(sched, gf);

        llama_set_k_shift(lctx);

        llama_graph_compute(lctx, gf, sched, lctx.cparams.n_threads, lctx.threadpool);
        
        need_reserve = true;

        {
            auto & kv_self = lctx.kv_self;

            kv_self.has_shift = false;

            for (uint32_t i = 0; i < kv_self.size; ++i) {
                kv_self.cells[i].delta = 0;
            }
        }
    }

    // defragment the KV cache if needed
    if (lctx.kv_self.do_defrag) {
        llama_kv_cache_defrag_internal(lctx);

        need_reserve = true;

        lctx.kv_self.do_defrag = false;
    }

    // reserve a worst case graph again
    if (need_reserve) {
        // TODO: extract to a function
        // build worst-case graph
        uint32_t n_seqs = 1; // TODO: worst-case number of sequences
        uint32_t n_tokens = std::min(lctx.cparams.n_ctx, lctx.cparams.n_ubatch);
        llama_token token = llama_token_bos(&lctx.model); // not actually used by llama_build_graph, but required to choose between token and embedding inputs graph
        llama_ubatch ubatch = { true, n_tokens, n_tokens / n_seqs, n_seqs, &token, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true, false};
        std::vector<ggml_cgraph *> gf = llama_build_graph(lctx, ubatch, true);
        GGML_ASSERT(lctx.sched.size() == gf.size());

        bool ok = true;
        for (size_t i = 0; i < gf.size(); ++i) {
            ggml_backend_sched_reset(lctx.sched[i]);
            ok = ok & ggml_backend_sched_reserve(lctx.sched[i], gf[i]);
        }
        if (!ok) {
            LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        }
    }
}
struct llama_context * llama_context_alloc(
                 struct llama_model * model,
        struct llama_context_params   params) {

    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    llama_context * ctx  = new llama_context(*model);

    ctx->master_ip       = params.master_ip       != nullptr ? params.master_ip       : "127.0.0.1";
    ctx->next_node_ip    = params.next_node_ip    != nullptr ? params.next_node_ip    : "127.0.0.1";
    ctx->data_port       = params.data_port;
    ctx->signal_port     = params.signal_port;
    ctx->cparams.n_world = params.n_world;
    ctx->cparams.rank    = params.rank;
    ctx->cparams.force   = params.force;
    ctx->cparams.original_next_rank = (params.rank + 1) % params.n_world;

    if (ctx->cparams.n_world <= 1) {
        // single-process defaults for the distributed decode path: with
        // worker_rank == n_worker - 1 the send/recv-meta steps are skipped
        // (old upstream examples never call llama_update_context_with_rankworld)
        ctx->cparams.worker_rank = 0;
        ctx->cparams.n_worker    = 1;
        ctx->cparams.rank        = 0;
    }
    
    auto &hparams = model->hparams;
    auto &cparams = ctx->cparams;
    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    ctx->logits_all = params.logits_all;

    return ctx;
}

// Full constructor (upstream semantics): allocate the context shell and set up
// the backends (KV cache, compute buffers). Old upstream examples rely on it.
struct llama_context * llama_new_context_with_model(
                 struct llama_model * model,
        struct llama_context_params   params) {

    llama_context * ctx = llama_context_alloc(model, params);
    if (ctx == nullptr) {
        return nullptr;
    }

    if (llama_context_setup_backend(model, params, ctx) == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to setup context with model\n", __func__);
        llama_free(ctx);
        return nullptr;
    }

    return ctx;
}

void * llama_context_setup_backend(
                    struct llama_model * model,
           struct llama_context_params   params,
                  struct llama_context * ctx) {

    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn = false;
    }

    if (params.flash_attn && model->hparams.n_embd_head_k != model->hparams.n_embd_head_v) {
        LLAMA_LOG_WARN("%s: flash_attn requires n_embd_head_k == n_embd_head_v - forcing off\n", __func__);
        params.flash_attn = false;
    }

    if (params.type_v != GGML_TYPE_F16 && !params.flash_attn) {
        LLAMA_LOG_ERROR("%s: V cache quantization requires flash_attn\n", __func__);
        return nullptr;
    }

    const auto & hparams = model->hparams;
    auto       & cparams = ctx->cparams;

    std::copy(std::begin(params.n_layer_window), std::end(params.n_layer_window), cparams.n_layer_window);

    // validate the layer window against the world size (must run after the
    // copy above, right before the KV cache / layer assignment):
    // - a single-process run must own every layer (a stray -lw without
    //   --world would otherwise index the per-rank KV cache out of bounds)
    // - a distributed run needs a non-empty window, otherwise a worker
    //   started without -lw would loop forever in layer assignment
    if (cparams.n_world == 1) {
        cparams.n_layer_window[0] = hparams.n_layer;
        for (uint32_t i = 1; i < 32; ++i) {
            cparams.n_layer_window[i] = 0;
        }
    } else {
        uint32_t window_total = 0;
        for (uint32_t i = 0; i < cparams.n_world; ++i) {
            window_total += cparams.n_layer_window[i];
        }
        if (window_total == 0) {
            LLAMA_LOG_ERROR("%s: -lw/--n-layer-window "
                            "(llama_context_params::n_layer_window) is empty for a "
                            "%u-rank world; pass -lw on every rank (manual mode)\n",
                            __func__, cparams.n_world);
            return nullptr;
        }
    }

    cparams.prefetch         = params.prefetch;
    cparams.n_seq_max        = std::max(1u, params.n_seq_max);
    cparams.n_threads        = params.n_threads;
    cparams.n_threads_batch  = params.n_threads_batch;
    cparams.yarn_ext_factor  = params.yarn_ext_factor;
    cparams.yarn_attn_factor = params.yarn_attn_factor;
    cparams.yarn_beta_fast   = params.yarn_beta_fast;
    cparams.yarn_beta_slow   = params.yarn_beta_slow;
    cparams.defrag_thold     = params.defrag_thold;
    cparams.embeddings       = params.embeddings;
    cparams.offload_kqv      = params.offload_kqv;
    cparams.flash_attn       = params.flash_attn;
    cparams.no_perf          = params.no_perf;
    cparams.pooling_type     = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;   
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    // this is necessary due to kv_self.n being padded later during inference
    cparams.n_ctx            = GGML_PAD(cparams.n_ctx, llama_kv_cache_get_padding(cparams));

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch          = hparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    // the batch has to be at least GGML_KQ_MASK_PAD because we will be padding the KQ_mask
    // this is required by GPU kernels in order to avoid out-of-bounds accesses (e.g. ggml_flash_attn_ext)
    // ref: https://github.com/ggerganov/llama.cpp/pull/5021
    if (cparams.n_batch < GGML_KQ_MASK_PAD) {
        LLAMA_LOG_WARN("%s: n_batch is less than GGML_KQ_MASK_PAD - increasing to %d\n", __func__, GGML_KQ_MASK_PAD);
        cparams.n_batch = GGML_KQ_MASK_PAD;
    }

    cparams.n_ubatch         = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    auto rope_scaling_type = params.rope_scaling_type;
    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    LLAMA_LOG_INFO("%s: n_world      = %u\n",     __func__, cparams.n_world);
    LLAMA_LOG_INFO("%s: rank         = %u\n",     __func__, cparams.rank);
    LLAMA_LOG_INFO("%s: win_size     = %u\n",     __func__, cparams.n_layer_window[cparams.rank]);
    LLAMA_LOG_INFO("%s: n_ctx        = %u\n",     __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_batch      = %u\n",     __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch     = %u\n",     __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: flash_attn   = %d\n",     __func__, cparams.flash_attn);
    LLAMA_LOG_INFO("%s: freq_base    = %.1f\n",   __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale   = %g\n",     __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: master_ip    = %s\n",     __func__, ctx->master_ip.c_str());
    LLAMA_LOG_INFO("%s: next_node_ip = %s\n",     __func__, ctx->next_node_ip.c_str());

    ctx->abort_callback      = params.abort_callback;
    ctx->abort_callback_data = params.abort_callback_data;

    ctx->logits_all = params.logits_all;

    // build worst-case graph for encoder if a model contains encoder
    ctx->is_encoding = llama_model_has_encoder(model);

    uint32_t kv_size = cparams.n_ctx;
    ggml_type type_k = params.type_k;
    ggml_type type_v = params.type_v;

    const bool hybrid = llama_model_is_hybrid(model);

    // pure recurrent models only need a constant number of KV cache cells per
    // sequence; hybrid models (qwen35) keep a regular cache for the attention
    // layers and get a second, state-only cache (kv_recur) below
    if (llama_model_is_recurrent(model) && !hybrid) {
        // Mamba needs at least as many KV cells as there are sequences kept at any time
        kv_size = std::max((uint32_t) 1, cparams.n_seq_max);
        // it's probably best to keep as much precision as possible for the states
        type_k  = GGML_TYPE_F32; // required by ggml_ssm_conv for Mamba's conv_states
        type_v  = GGML_TYPE_F32; // required by ggml_ssm_scan for Mamba's ssm_states
    }
    GGML_ASSERT(hparams.n_embd_head_k % ggml_blck_size(type_k) == 0);
    GGML_ASSERT(hparams.n_embd_head_v % ggml_blck_size(type_v) == 0);

    if (!hparams.vocab_only) {
        // initialize backends
        int main_gpu = model->main_gpu;

        // with registry
        if (model->split_mode == LLAMA_SPLIT_MODE_NONE || model->split_mode == LLAMA_SPLIT_MODE_ROW) {
            throw std::runtime_error("only LLAMA_SPLIT_MODE_LAYER is supported\n");
            if (main_gpu >= 0 && main_gpu < (int)model->devices.size()) {
                ggml_backend_dev_t main_dev = model->devices[main_gpu];
                ggml_backend_t backend = ggml_backend_dev_init(main_dev, nullptr);
                if (backend == nullptr) {
                    LLAMA_LOG_ERROR("%s: failed to initialize %s backend\n", __func__, ggml_backend_dev_name(main_dev));
                    llama_free(ctx);
                    return nullptr;
                }
                ctx->backends.push_back(backend);
            }
        } else {
            // LLAMA_SPLIT_MODE_LAYER requires a backend for each GPU
            for (auto * dev : model->devices) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    LLAMA_LOG_ERROR("%s: failed to initialize %s backend\n", __func__, ggml_backend_dev_name(dev));
                    llama_free(ctx);
                    return nullptr;
                }
                ctx->backends.push_back(backend);
            }
        }
        if (main_gpu >= (int)model->devices.size()) {
            main_gpu -= (int)model->devices.size();
        }

#if defined(GGML_USE_RPC)
        if (model->n_gpu_layers > 0) {
            for (const auto & endpoint : model->rpc_servers) {
                ggml_backend_t backend = ggml_backend_rpc_init(endpoint.c_str());
                if (backend == nullptr) {
                    LLAMA_LOG_ERROR("%s: failed to initialize RPC to '%s'\n", __func__, endpoint.c_str());
                    llama_free(ctx);
                    return nullptr;
                }
                ctx->backends.push_back(backend);
            }
        }
        if (main_gpu >= (int)model->rpc_servers.size()) {
            main_gpu -= (int)model->rpc_servers.size();
        }
#endif

        // Vulkan backends are created through the ggml backend registry above:
        // Vulkan devices are part of model->devices (GGML_BACKEND_DEVICE_TYPE_GPU),
        // so the generic loop initializes them via ggml_backend_dev_init().
        // Note: only LLAMA_SPLIT_MODE_LAYER is supported (checked above).

#if defined(GGML_USE_SYCL)
        // with split_mode LLAMA_SPLIT_MODE_NONE or LLAMA_SPLIT_MODE_ROW, only the main GPU backend is used
        if (model->split_mode == LLAMA_SPLIT_MODE_NONE || model->split_mode == LLAMA_SPLIT_MODE_ROW) {
            ggml_backend_t backend = ggml_backend_sycl_init(main_gpu);
            if (backend == nullptr) {
                LLAMA_LOG_ERROR("%s: failed to initialize SYCL%d backend\n", __func__, main_gpu);
                llama_free(ctx);
                return nullptr;
            }
            ctx->backends.push_back(backend);
        } else {
            // LLAMA_SPLIT_LAYER requires a backend for each GPU
            for (int i = 0; i < ggml_backend_sycl_get_device_count(); ++i) {
                ggml_backend_t backend = ggml_backend_sycl_init(i);
                if (backend == nullptr) {
                    LLAMA_LOG_ERROR("%s: failed to initialize SYCL%d for No.%d backend\n", __func__, i, i);
                    llama_free(ctx);
                    return nullptr;
                }
                ctx->backends.push_back(backend);
            }
        }
#elif defined(GGML_USE_KOMPUTE)
        if (model->n_gpu_layers > 0) {
            auto * backend = ggml_backend_kompute_init(main_gpu);
            if (backend == nullptr) {
                LLAMA_LOG_ERROR("%s: failed to initialize Kompute backend\n", __func__);
                llama_free(ctx);
                return nullptr;
            }
            ctx->backends.push_back(backend);
        }
#elif defined(GGML_USE_CANN)
        // with split_mode LLAMA_SPLIT_MODE_NONE or LLAMA_SPLIT_MODE_ROW, only the main GPU backend is used
        // TODO: ggml_backend_cann is not support split tensor now, just leave code here.
        if (model->split_mode == LLAMA_SPLIT_MODE_NONE || model->split_mode == LLAMA_SPLIT_MODE_ROW) {
            ggml_backend_t backend = ggml_backend_cann_init(main_gpu);
            if (backend == nullptr) {
                LLAMA_LOG_ERROR("%s: failed to initialize CANN%d backend\n", __func__, main_gpu);
                llama_free(ctx);
                return nullptr;
            }
            ctx->backends.push_back(backend);
        } else {
            // LLAMA_SPLIT_MODE_LAYER requires a backend for each GPU
            // TODO: currently, CANN can't use multi-gpus, just leave code here for further cann version.
            for (int32_t device = 0; device < ggml_backend_cann_get_device_count(); ++device) {
                ggml_backend_t backend = ggml_backend_cann_init(device);
                if (backend == nullptr) {
                    LLAMA_LOG_ERROR("%s: failed to initialize CANN%d backend\n", __func__, device);
                    llama_free(ctx);
                    return nullptr;
                }
                ctx->backends.push_back(backend);
            }
        }
#endif

        // add other backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    LLAMA_LOG_ERROR("%s: failed to initialize %s backend\n", __func__, ggml_backend_dev_name(dev));
                    llama_free(ctx);
                    return nullptr;
                }
                ctx->backends.push_back(backend);
            }
        }

        ctx->backend_cpu = ggml_backend_cpu_init();
        if (ctx->backend_cpu == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to initialize CPU backend\n", __func__);
            llama_free(ctx);
            return nullptr;
        }
        ctx->backends.push_back(ctx->backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto * backend : ctx->backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    ctx->set_n_threads_fns.emplace_back(backend, ggml_backend_set_n_threads_fn);
                }
            }
        }

        if (!llama_kv_cache_init(ctx->kv_self, ctx, type_k, type_v, kv_size, cparams.offload_kqv, hybrid ? 1 : 0)) {
            LLAMA_LOG_ERROR("%s: llama_kv_cache_init() failed for self-attention cache\n", __func__);
            llama_free(ctx);
            return nullptr;
        }

        // hybrid models (qwen35): second cache with the conv/ssm states of the
        // recurrent layers, one fixed-size cell per sequence, always F32
        if (hybrid && !llama_kv_cache_init(ctx->kv_recur, ctx, GGML_TYPE_F32, GGML_TYPE_F32,
                    std::max((uint32_t) 1, cparams.n_seq_max), cparams.offload_kqv, 2)) {
            LLAMA_LOG_ERROR("%s: llama_kv_cache_init() failed for recurrent-state cache\n", __func__);
            llama_free(ctx);
            return nullptr;
        }

        {
            size_t memory_size_k = 0;
            size_t memory_size_v = 0;

            for (auto & k : ctx->kv_self.k_l) {
                if (k) memory_size_k += ggml_nbytes(k);
            }

            for (auto & v : ctx->kv_self.v_l) {
                if (v) memory_size_v += ggml_nbytes(v);
            }

            LLAMA_LOG_INFO("%s: KV self size  = %7.2f MiB, K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f),
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));

            if (hybrid) {
                size_t memory_size_k_r = 0;
                size_t memory_size_v_r = 0;
                for (auto & k : ctx->kv_recur.k_l) {
                    if (k) memory_size_k_r += ggml_nbytes(k);
                }
                for (auto & v : ctx->kv_recur.v_l) {
                    if (v) memory_size_v_r += ggml_nbytes(v);
                }
                LLAMA_LOG_INFO("%s: KV recurrent-state size = %7.2f MiB, conv: %7.2f MiB, ssm: %7.2f MiB\n", __func__,
                    (float)(memory_size_k_r + memory_size_v_r) / (1024.0f * 1024.0f),
                    (float)memory_size_k_r / (1024.0f * 1024.0f),
                    (float)memory_size_v_r / (1024.0f * 1024.0f));
            }
        }

        // graph outputs buffer, reserve for rank 0 only
        if (cparams.rank == 0) {
            // resized during inference when a batch uses more outputs
            if (llama_output_reserve(*ctx, cparams.n_seq_max) < cparams.n_seq_max) {
                LLAMA_LOG_ERROR("%s: failed to reserve initial output buffer\n", __func__);
                llama_free(ctx);
                return nullptr;
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name(ctx->buf_output),
                    ggml_backend_buffer_get_size(ctx->buf_output) / 1024.0 / 1024.0);
        }

        // scheduler and compute buffers
        {
            // buffer types used for the compute buffer of each backend
            std::vector<ggml_backend_buffer_type_t> backend_buft;
            for (auto * backend : ctx->backends) {
                if (ggml_backend_is_cpu(backend)) {
                    // use host buffers for the CPU backend compute buffer
                    backend_buft.push_back(llama_default_buffer_type_cpu(*model, true));
                } else {
                    backend_buft.push_back(ggml_backend_get_default_buffer_type(backend));
                }
            }

            const size_t max_nodes    = llama_model_max_nodes(*model);
            const size_t n_window_sum = std::accumulate(cparams.n_layer_window, cparams.n_layer_window + 32, 0u);
            const size_t n_graphs     = static_cast<size_t>(std::ceil(llama_n_layer(model) / n_window_sum));

            // buffer used to store the computation graph and the tensor meta data
            ctx->buf_compute_meta.resize(ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false)*n_graphs);

            // TODO: move these checks to ggml_backend_sched
            // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
            bool pipeline_parallel =
                llama_get_device_count(*model) > 1 &&
                model->n_gpu_layers > (int)model->hparams.n_layer &&
                model->split_mode == LLAMA_SPLIT_MODE_LAYER &&
                cparams.offload_kqv;

            // pipeline parallelism requires support for async compute and events in all devices
            if (pipeline_parallel) {
                for (auto * backend : ctx->backends) {
                    if (ggml_backend_is_cpu(backend)) {
                        // ignore CPU backend
                        continue;
                    }
                    auto * dev = ggml_backend_get_device(backend);
                    if (!dev) {
                        // backend is using old interface, not supported
                        pipeline_parallel = false;
                        break;
                    }
                    ggml_backend_dev_props props;
                    ggml_backend_dev_get_props(dev, &props);
                    if (!props.caps.async || !props.caps.events) {
                        // device does not support async compute or events
                        pipeline_parallel = false;
                        break;
                    }
                }
            }

            for (int i = 0; i < MAX_SCHEDULERS; ++i) {
                ctx->sched.push_back(ggml_backend_sched_new(ctx->backends.data(), backend_buft.data(), ctx->backends.size(), max_nodes, pipeline_parallel));
            }
            
            // build worst-case graph
            uint32_t n_seqs     = 1; // TODO: worst-case number of sequences
            uint32_t n_tokens   = std::min(cparams.n_ctx, cparams.n_ubatch);
            llama_token token   = llama_token_bos(&ctx->model); // not actually used by llama_build_graph, but required to choose between token and embedding inputs graph
            llama_ubatch ubatch = { true, n_tokens, n_tokens / n_seqs, n_seqs, &token, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true, false};
            std::vector<ggml_cgraph *> gf = llama_build_graph(*ctx, ubatch, true);

            GGML_ASSERT(gf.size() <= MAX_SCHEDULERS && "Number of subgraphs exceeds the maximum number of schedulers\n");
            for (size_t i = gf.size(); i < ctx->sched.size(); ++i) {
                ggml_backend_sched_free(ctx->sched[i]);
            }
            ctx->sched.resize(gf.size());

            // initialize scheduler with the worst-case graph
            bool ok = true;
            GGML_ASSERT(ctx->sched.size() == gf.size());
            for (size_t i = 0; i < gf.size(); ++i) {

#if defined(GGML_USE_CUDA) || defined(GGML_USE_VULKAN)
                // output layer
                if (!params.keep_out_in_cuda && cparams.rank == 0 && i == gf.size() - 1) {
                    continue;
                }

                // input layer
                if (cparams.rank == 0 && i == 0) {
                    continue;
                }

                // ignore all backend layers if n_gpu_layers is 0
                if (model->n_gpu_layers == 0) {
                    continue;
                }

                // don't reserve for repeated backend layers
                if ((cparams.rank == 0 && i > 1 && i < gf.size() - 1) 
                    || (cparams.rank > 0 && i > 0)) {
                    continue;
                }
#endif

                ok = ok & ggml_backend_sched_reserve(ctx->sched[i], gf[i]);
            }
            
            if (!ok) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
                llama_free(ctx);
                return nullptr;
            }

            for (size_t i = 0; i < ctx->backends.size(); i++) {
                ggml_backend_t backend = ctx->backends[i];
                ggml_backend_buffer_type_t buft = backend_buft[i];

                size_t total_size = 0;
                for (size_t j = 0; j < ctx->sched.size(); j++) {
                    total_size += ggml_backend_sched_get_buffer_size(ctx->sched[j], backend);
                }
                if (total_size > 1) {
                    LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB (in total)\n", __func__,
                            ggml_backend_buft_name(buft),
                            total_size / 1024.0 / 1024.0);
                }
            }
        }
    }

    return ctx;
}
