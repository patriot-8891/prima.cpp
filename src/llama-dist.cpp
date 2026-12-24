#include "llama-dist.h"
#include "llama-dist-wire.h"

#include "llama-impl.h"

#include "zmq_addon.hpp"
#include "profiler.h"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

//
// layer-window mapping
//

bool this_layer_is_mine(
                         uint32_t layer_id,
                         uint32_t n_world,
                         uint32_t my_rank,
                 const uint32_t * n_layer_window) {
    uint32_t total_layers = 0;
    for (uint32_t i = 0; i < n_world; ++i) {
        total_layers += n_layer_window[i];
    }
    if (total_layers == 0) {
        // empty window (e.g. a worker started without -lw): nothing is mine
        return false;
    }
    uint32_t cumulative_layers = 0;
    uint32_t rank = 1;
    while (true) {
        cumulative_layers += n_layer_window[rank];
        if (layer_id < cumulative_layers) {
            return rank == my_rank;
        }
        rank = (rank + 1) % n_world;
    }
}

int32_t map_layer_to_local_id(
    uint32_t layer_id,
    uint32_t n_world,
    uint32_t my_rank,
    const uint32_t* n_layer_window) {
    if (!this_layer_is_mine(layer_id, n_world, my_rank, n_layer_window)) {
        return -1;
    }

    uint32_t cycle_size = 0;
    for (uint32_t i = 0; i < n_world; ++i) {
        cycle_size += n_layer_window[i];
    }

    uint32_t cycle_offset = layer_id % cycle_size;
    uint32_t cumulative_layers = 0;
    uint32_t local_offset = (layer_id / cycle_size) * n_layer_window[my_rank];

    for (uint32_t rank = 1; rank < n_world; ++rank) {
        uint32_t window_size = n_layer_window[rank];
        if (cycle_offset < cumulative_layers + window_size) {
            if (rank == my_rank) {
                return cycle_offset - cumulative_layers + local_offset;
            }
        }
        cumulative_layers += window_size;
    }

    return cycle_offset - cumulative_layers + local_offset;
}

int32_t map_layer_to_subgf_id(uint32_t il, uint32_t my_rank, uint32_t n_world, const uint32_t * n_layer_window) {
    if (!this_layer_is_mine(il, n_world, my_rank, n_layer_window)) {
        return -1;
    }

    uint32_t total_window_size = 0;
    for (uint32_t rank = 0; rank < n_world; ++rank) {
        total_window_size += n_layer_window[rank];
    }
    return my_rank == 0 ? il / total_window_size + 1 : il / total_window_size;
}

//
// wire protocol
//

std::vector<zmq::message_t> topohelper_to_messages(const TopoRebuildHelperInfo* infos,
                                                                uint32_t n_world){
    std::vector<zmq::message_t> res;
    for (uint32_t i = 0; i < n_world; ++i) {
        char * buffer = nullptr;
        size_t buffer_size = infos[i].serialize(&buffer);
        res.emplace_back(buffer, buffer_size);
        free(buffer);
    }
    return res;
}

void llama_send_meta(zmq::socket_t & socket, struct sync_meta * meta, bool align_seq_ids) {
    GGML_ASSERT(meta != nullptr);
    try {
        std::vector<zmq::message_t> send_msgs;

        GGML_ASSERT(meta->n_tokens != 0);
        send_msgs.emplace_back("n_tokens", strlen("n_tokens"));
        send_msgs.emplace_back(&(meta->n_tokens), sizeof(meta->n_tokens));

        if (meta->pos != nullptr) {
            send_msgs.emplace_back("pos", strlen("pos"));
            send_msgs.emplace_back(meta->pos, meta->n_tokens * sizeof(llama_pos));
        }

        if (meta->n_seq_id != nullptr) {
            GGML_ASSERT(meta->n_tokens > 0);
            send_msgs.emplace_back("n_seq_id", strlen("n_seq_id"));
            send_msgs.emplace_back(meta->n_seq_id, meta->n_tokens * sizeof(int32_t));

            // here we assume only a single seq_id per token is needed
            // pack all single seq_id values into a contiguous array
            llama_seq_id * all_seq_ids = (llama_seq_id *) malloc(meta->n_tokens * sizeof(llama_seq_id));
            int seq_id_offset = align_seq_ids ? 1 : 0;
            for (int32_t i = 0; i < meta->n_tokens; ++i) {
                all_seq_ids[i] = meta->seq_id[i][0] - seq_id_offset;
            }

            send_msgs.emplace_back("seq_id", strlen("seq_id"));
            send_msgs.emplace_back(all_seq_ids, meta->n_tokens * sizeof(llama_seq_id));
            free(all_seq_ids);
        }

        if (meta->logits != nullptr) {
            GGML_ASSERT(meta->n_tokens > 0);
            send_msgs.emplace_back("logits", strlen("logits"));
            send_msgs.emplace_back(meta->logits, meta->n_tokens * sizeof(int8_t));
        }

        send_msgs.emplace_back("all_pos_0", strlen("all_pos_0"));
        send_msgs.emplace_back(&(meta->all_pos_0), sizeof(meta->all_pos_0));

        send_msgs.emplace_back("all_pos_1", strlen("all_pos_1"));
        send_msgs.emplace_back(&(meta->all_pos_1), sizeof(meta->all_pos_1));

        zmq::send_multipart(socket, send_msgs);
    } catch (const zmq::error_t& e) {
        LLAMA_LOG_INFO("Failed to send meta data: %s\n", e.what());
    }
}

int llama_recv_meta(zmq::socket_t & socket, struct sync_meta * meta) {
    socket.set(zmq::sockopt::rcvtimeo, 1000);

    std::vector<zmq::message_t> recv_msgs;
    if (!zmq::recv_multipart(socket, std::back_inserter(recv_msgs))) {
        return -1;
    }

    socket.set(zmq::sockopt::rcvtimeo, -1);

    const std::string cmd = recv_msgs[0].to_string();
    size_t idx = 1;

    if (cmd == "clear_kv_cache" && recv_msgs.size() == 1) {
        meta->clear_kv_cache = true;
        return 0;
    }

    if (cmd == "kv_seq_rm" && recv_msgs.size() == 4) {
        meta->kv_seq_rm = true;
        std::memcpy(&meta->rm_seq_id,     recv_msgs[idx++].data(), sizeof(meta->rm_seq_id));
        std::memcpy(&meta->rm_p0,         recv_msgs[idx++].data(), sizeof(meta->rm_p0));
        std::memcpy(&meta->rm_p1,         recv_msgs[idx++].data(), sizeof(meta->rm_p1));
        return 0;
    }

    if (cmd == "kv_seq_add" && recv_msgs.size() == 5) {
        meta->kv_seq_add = true;
        std::memcpy(&meta->add_seq_id,    recv_msgs[idx++].data(), sizeof(meta->add_seq_id));
        std::memcpy(&meta->add_p0,        recv_msgs[idx++].data(), sizeof(meta->add_p0));
        std::memcpy(&meta->add_p1,        recv_msgs[idx++].data(), sizeof(meta->add_p1));
        std::memcpy(&meta->add_delta,     recv_msgs[idx++].data(), sizeof(meta->add_delta));
        return 0;
    }

    if (cmd == "kv_seq_cp" && recv_msgs.size() == 5) {
        meta->kv_seq_cp = true;
        std::memcpy(&meta->cp_src_seq_id, recv_msgs[idx++].data(), sizeof(meta->cp_src_seq_id));
        std::memcpy(&meta->cp_dst_seq_id, recv_msgs[idx++].data(), sizeof(meta->cp_dst_seq_id));
        std::memcpy(&meta->cp_p0,         recv_msgs[idx++].data(), sizeof(meta->cp_p0));
        std::memcpy(&meta->cp_p1,         recv_msgs[idx++].data(), sizeof(meta->cp_p1));
        return 0;
    }

    if (cmd == "kv_seq_keep" && recv_msgs.size() == 2) {
        meta->kv_seq_keep = true;
        std::memcpy(&meta->keep_seq_id,   recv_msgs[idx++].data(), sizeof(meta->keep_seq_id));
        return 0;
    }

    if (cmd == "kv_seq_div" && recv_msgs.size() == 5) {
        meta->kv_seq_div = true;
        std::memcpy(&meta->div_seq_id,    recv_msgs[idx++].data(), sizeof(meta->div_seq_id));
        std::memcpy(&meta->div_p0,        recv_msgs[idx++].data(), sizeof(meta->div_p0));
        std::memcpy(&meta->div_p1,        recv_msgs[idx++].data(), sizeof(meta->div_p1));
        std::memcpy(&meta->div_factor,    recv_msgs[idx++].data(), sizeof(meta->div_factor));
        return 0;
    }

    for (size_t i = 0; i < recv_msgs.size(); i += 2) {
        std::string key           = recv_msgs[i].to_string();
        zmq::message_t & data_msg = recv_msgs[i + 1];

        if (key == "n_tokens") {
            GGML_ASSERT(data_msg.size() == sizeof(meta->n_tokens));
            std::memcpy(&(meta->n_tokens), data_msg.data(), sizeof(meta->n_tokens));
        }

        if (key == "pos") {
            meta->pos = (llama_pos *) malloc(meta->n_tokens * sizeof(llama_pos));
            std::memcpy(meta->pos, data_msg.data(), meta->n_tokens * sizeof(llama_pos));
        }

        if (key == "n_seq_id") {
            GGML_ASSERT(meta->n_tokens > 0);
            GGML_ASSERT(data_msg.size() == meta->n_tokens * sizeof(int32_t));
            meta->n_seq_id = (int32_t *) malloc(meta->n_tokens * sizeof(int32_t));
            std::memcpy(meta->n_seq_id, data_msg.data(), meta->n_tokens * sizeof(int32_t));
        }

        if (key == "seq_id") {
            GGML_ASSERT(meta->n_tokens > 0);
            GGML_ASSERT(data_msg.size() == meta->n_tokens * sizeof(llama_seq_id));
            const llama_seq_id * all_seq_ids = (llama_seq_id *) data_msg.data();
            meta->seq_id = (llama_seq_id **) malloc(meta->n_tokens * sizeof(llama_seq_id *));
            for (int32_t i = 0; i < meta->n_tokens; ++i) {
                meta->seq_id[i] = (llama_seq_id *) malloc(sizeof(llama_seq_id));
                meta->seq_id[i][0] = all_seq_ids[i];
            }
        }

        if (key == "logits") {
            GGML_ASSERT(meta->n_tokens > 0);
            GGML_ASSERT(data_msg.size() == meta->n_tokens * sizeof(int8_t));
            meta->logits = (int8_t *) malloc(meta->n_tokens * sizeof(int8_t));
            std::memcpy(meta->logits, data_msg.data(), meta->n_tokens * sizeof(int8_t));
        }

        if (key == "all_pos_0") {
            GGML_ASSERT(data_msg.size() == sizeof(meta->all_pos_0));
            std::memcpy(&(meta->all_pos_0), data_msg.data(), sizeof(meta->all_pos_0));
        }

        if (key == "all_pos_1") {
            GGML_ASSERT(data_msg.size() == sizeof(meta->all_pos_1));
            std::memcpy(&(meta->all_pos_1), data_msg.data(), sizeof(meta->all_pos_1));
        }
    }
    return 0;
}

void llama_send_tensors(zmq::socket_t & socket, struct llama_ubatch * ubatch, struct input_tensors * tensors) {
    try {
        std::vector<zmq::message_t> send_msgs;
        size_t buf_size = 0;

        send_msgs.emplace_back("sub_gf_out", strlen("sub_gf_out"));
        send_msgs.emplace_back(tensors->sub_gf_out->ne, sizeof(tensors->sub_gf_out->ne));
        buf_size = tensors->sub_gf_out->ne[0] * tensors->sub_gf_out->ne[1] * sizeof(float);
        send_msgs.emplace_back(ubatch->backend_embd, buf_size);

        if (tensors->inp_pos) {
            send_msgs.emplace_back("inp_pos", strlen("inp_pos"));
            send_msgs.emplace_back(tensors->inp_pos->ne, sizeof(tensors->inp_pos->ne[0]));
            buf_size = tensors->inp_pos->ne[0] * sizeof(int32_t);
            send_msgs.emplace_back(ubatch->pos, buf_size);
        }

        zmq::send_multipart(socket, send_msgs);
    } catch (const zmq::error_t& e) {
        LLAMA_LOG_INFO("Failed to send tensor data: %s\n", e.what());
    }
}

void llama_recv_tensors(zmq::socket_t & socket, struct llama_ubatch * ubatch, const bool is_out_embd) {
    std::vector<zmq::message_t> recv_msgs;
    if (!zmq::recv_multipart(socket, std::back_inserter(recv_msgs))) {
        LLAMA_LOG_INFO("Failed to receive tensor data.\n");
        return;
    }

    for (size_t i = 0; i < recv_msgs.size(); i += 3) {
        std::string key = recv_msgs[i].to_string();
        zmq::message_t &dims_msg = recv_msgs[i + 1];
        zmq::message_t &data_msg = recv_msgs[i + 2];

        if (key == "sub_gf_out") {
            int64_t * dims       = static_cast<int64_t *>(dims_msg.data());
            size_t    buf_size   = dims[0] * dims[1] * sizeof(float);
            float   * batch_embd = is_out_embd ? ubatch->out_embd : ubatch->backend_embd;
            std::memcpy(batch_embd, data_msg.data(), buf_size);
        } else if (key == "inp_pos") {
            int64_t * dims  = static_cast<int64_t *>(dims_msg.data());
            size_t buf_size = dims[0] * sizeof(int32_t);
            std::memcpy(ubatch->pos, data_msg.data(), buf_size);
        }
    }
}

