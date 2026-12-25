#include "llama-dist.h"
#include "llama-dist-wire.h"

#include "llama-impl.h"
#include "llama-context.h"

#include "zmq_addon.hpp"
#include "profiler.h"
#include "network-utils.h"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <string>
#include <thread>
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


//
// socket lifecycle
//
// the master and each worker keep one push/pull pair per neighbour, plus a signal
// socket used to broadcast the STOP message at teardown. everything below talks
// through llama_context members (see llama-context.h); the wire format lives in
// llama-dist-wire.h
//

static uint32_t map_rank_to_port(uint32_t rank, uint32_t data_port) {
    return data_port + rank;
}

static std::string try_connect(llama_context * ctx, uint32_t rank, TopoRebuildHelperInfo * infos, uint32_t n_world, zmq::socket_t ** socket){
    auto prev_rank = (rank - 1 + n_world) % n_world;
    std::string ip = infos[prev_rank].dev_info.next_ip;
    auto port = map_rank_to_port(rank, ctx->data_port);
    
    if (!is_port_open(ip, port)) {
        *socket = nullptr;
        return "";
    }
    std::string send_endp = "tcp://" + ip + ":" + std::to_string(port);
    *socket = new zmq::socket_t(*ctx->sock_context, zmq::socket_type::push);
    try {
        (*socket)->connect(send_endp);
    } catch (const zmq::error_t& e) {
        delete *socket;
        *socket = nullptr;
        return "";
    }
    return ip;
}

void llama_init_sockets(struct llama_context * ctx, uint32_t n_world, uint32_t my_rank) {
    if (n_world == 1) {
        return; 
    }

    ctx->sock_context  = new zmq::context_t(2); 
    ctx->send_socket   = new zmq::socket_t(*ctx->sock_context, zmq::socket_type::push);
    ctx->recv_socket   = new zmq::socket_t(*ctx->sock_context, zmq::socket_type::pull);
    ctx->signal_socket = new zmq::socket_t(*ctx->sock_context, zmq::socket_type::pull);

    if (my_rank != 0 && my_rank != (n_world - 1)) {
        ctx->master_socket = new zmq::socket_t(*ctx->sock_context, zmq::socket_type::push);
    } else if (my_rank == (n_world - 1)) {
        ctx->master_socket = ctx->send_socket; // No need for master_socket in the last rank, reuse send_socket for communication
    }

    const uint32_t next_rank = (my_rank + 1) % n_world;
    std::string recv_endp   = "tcp://*:"                         + std::to_string(map_rank_to_port(my_rank,   ctx->data_port));
    std::string send_endp   = "tcp://" + ctx->next_node_ip + ":" + std::to_string(map_rank_to_port(next_rank, ctx->data_port));
    std::string master_endp = "tcp://" + ctx->master_ip    + ":" + std::to_string(map_rank_to_port(0,         ctx->data_port));
    std::string signal_endp = "tcp://*:"                         + std::to_string(map_rank_to_port(my_rank,   ctx->signal_port));

    try {
        ctx->recv_socket->bind(recv_endp);
        ctx->signal_socket->bind(signal_endp);
        ctx->send_socket->connect(send_endp);
        if (ctx->master_socket && my_rank != (n_world - 1)) {
            ctx->master_socket->connect(master_endp);
        }
    } catch (const zmq::error_t &e) {
        LLAMA_LOG_INFO("Error binding/connecting recv socket to endpoint: %s", e.what());
        exit(1);
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

int llama_gather_device_info(struct llama_context * ctx, struct device_info * dev_info_set) {
    uint32_t n_world = ctx->cparams.n_world;
    if (n_world == 1) return 0;
    GGML_ASSERT(dev_info_set != nullptr);
    GGML_ASSERT(ctx != nullptr && ctx->send_socket != nullptr);

    // master rank sends its device info to its next rank
    try {
        char * buffer = nullptr;
        size_t buffer_size = serialize(&dev_info_set[0], &buffer);

        std::vector<zmq::message_t> send_msgs;
        send_msgs.emplace_back(buffer, buffer_size);
        zmq::send_multipart(*ctx->send_socket, send_msgs);

        free(buffer);
    } catch (const zmq::error_t& e) {
        LLAMA_LOG_INFO("Failed to send data: %s\n", e.what());
        return -1;
    }

    // master rank receives aggregated device info from its previous rank (a barrier op)
    std::vector<zmq::message_t> recv_msgs;
    if (!zmq::recv_multipart(*ctx->recv_socket, std::back_inserter(recv_msgs))) {
        return -1;
    }
    GGML_ASSERT(recv_msgs.size() == n_world);

    for (size_t i = 0; i < recv_msgs.size(); i++) {
        deserialize((const char *)recv_msgs[i].data(), &dev_info_set[i]);
    }
    return 0;
}

int llama_send_device_info(struct llama_context * ctx, struct device_info * dev_info) {
    // non-master ranks receive device info from their previous rank
    std::vector<zmq::message_t> recv_msgs;
    if (!zmq::recv_multipart(*ctx->recv_socket, std::back_inserter(recv_msgs))) {
        return -1;
    }

    GGML_ASSERT(dev_info != nullptr);
    GGML_ASSERT(ctx != nullptr && ctx->send_socket != nullptr);

    // non-master ranks aggregate their device info and forward it to their next rank
    try {
        char * buffer = nullptr;
        size_t buffer_size = serialize(dev_info, &buffer);

        recv_msgs.emplace_back(buffer, buffer_size);
        zmq::send_multipart(*ctx->send_socket, recv_msgs);

        free(buffer);
    } catch (const zmq::error_t& e) {
        LLAMA_LOG_INFO("Failed to send data: %s\n", e.what());
        return -1;
    }

    return 0;
}

int llama_bcast_startup_args(llama_context * ctx, uint32_t rank, startup_args * args) {
    int32_t n_world = ctx->cparams.n_world;
    if (n_world == 1) return 0;
    GGML_ASSERT(ctx != nullptr && ctx->send_socket != nullptr);

    std::vector<zmq::message_t> msgs;

    if (rank == 0){
        // master rank sends its startup args to its next rank
        try {
            msgs.emplace_back("should_profile", strlen("should_profile"));
            msgs.emplace_back(&args->should_profile, sizeof(args->should_profile));
            msgs.emplace_back("n_ctx", strlen("n_ctx"));
            msgs.emplace_back(&args->n_ctx, sizeof(args->n_ctx));
            zmq::send_multipart(*ctx->send_socket, msgs);
        } catch (const zmq::error_t& e) {
            LLAMA_LOG_INFO("Failed to send data: %s\n", e.what());
            return -1;
        }

        // master rank receives ack from its previous rank (a barrier op)
        msgs.clear();
        if (!zmq::recv_multipart(*ctx->recv_socket, std::back_inserter(msgs))) {
            return -1;
        }

        GGML_ASSERT(msgs.size() == 1);
        GGML_ASSERT(msgs[0].to_string() == "ACK");
    } else {
        // non-master ranks receive startup args from their previous rank
        if (!zmq::recv_multipart(*ctx->recv_socket, std::back_inserter(msgs))) {
            return -1;
        }

        GGML_ASSERT(msgs[0].to_string() == "should_profile");
        GGML_ASSERT(msgs[1].size() == sizeof(bool));
        GGML_ASSERT(msgs[2].to_string() == "n_ctx");
        GGML_ASSERT(msgs[3].size() == sizeof(uint32_t));

        args->should_profile = *static_cast<bool*>(msgs[1].data());      
        args->n_ctx = *static_cast<uint32_t*>(msgs[3].data());

        // non-master ranks forward the startup args to their next rank
        try {
            // last rank just sends an ack to pass the barrier
            if ((int)rank == (int)n_world - 1) {
                msgs.clear();
                msgs.emplace_back("ACK", strlen("ACK"));
            }
            zmq::send_multipart(*ctx->send_socket, msgs);
        } catch (const zmq::error_t & e) {
            LLAMA_LOG_INFO("Failed to send data: %s\n", e.what());
            return -1;
        }
    }

    return 0;
}

int llama_bcast_layer_setup(struct llama_context * ctx, uint32_t * n_layer_window, uint32_t * n_gpu_layers) {
    uint32_t n_world = ctx->cparams.n_world;
    if (n_world == 1) return 0;
    GGML_ASSERT(ctx != nullptr && ctx->send_socket != nullptr);

    std::vector<zmq::message_t> msgs;

    // master rank sends its layer setup to its next rank
    try {
        msgs.emplace_back("n_layer_window", strlen("n_layer_window"));
        msgs.emplace_back(n_layer_window, sizeof(uint32_t) * 32);

        if (n_gpu_layers != nullptr) {
            msgs.emplace_back("n_gpu_layers", strlen("n_gpu_layers"));
            msgs.emplace_back(n_gpu_layers, sizeof(uint32_t) * 32);
        }

        zmq::send_multipart(*ctx->send_socket, msgs);
    } catch (const zmq::error_t & e) {
        LLAMA_LOG_INFO("Failed to send data: %s\n", e.what());
        return -1;
    }

    // master rank receives ack from its previous rank (a barrier op)
    msgs.clear();
    if (!zmq::recv_multipart(*ctx->recv_socket, std::back_inserter(msgs))) {
        return -1;
    }

    GGML_ASSERT(msgs.size() == 1);
    GGML_ASSERT(msgs[0].to_string() == "ACK");

    return 0;
}

int llama_rebuild_topo(llama_context * ctx,
                            uint32_t * n_layer_window,
                         device_info * dev_info_set,
                            NodeType * node_type,
                            char     * is_forwarder) {
    uint32_t n_world = ctx->cparams.n_world;
    uint32_t my_rank = ctx->cparams.rank;
    TopoRebuildHelperInfo* topo_helper = new TopoRebuildHelperInfo[n_world];

    if (dev_info_set == nullptr) {
        // for non-master ranks, receive devices info from their previous rank
        std::vector<zmq::message_t> msgs;
        if (!zmq::recv_multipart(*ctx->recv_socket, std::back_inserter(msgs))) {
            return -1;
        }
        for (size_t i = 0; i < msgs.size(); i++) {
            topo_helper[i].deserialize((char *)msgs[i].data());
        }
        GGML_ASSERT(msgs.size() == n_world);
    } else {
        for (size_t i = 0; i < n_world; i++) {
            topo_helper[i].dev_info = dev_info_set[i];
            topo_helper[i].is_forwarder = 0;
        }
    }

    GGML_ASSERT(ctx != nullptr && ctx->send_socket != nullptr);

    auto next_rank = (my_rank + 1) % n_world;
    auto next_connect_rank = (my_rank + 1) % n_world;
    zmq::socket_t * socket_to_close = nullptr;
    bool is_not_exit = n_layer_window[my_rank] > 0 || topo_helper[my_rank].is_forwarder == 1;
    
    if (is_not_exit) {
        // reconstruct socket to the next valid rank
        auto current_rank = my_rank;
        std::vector<uint32_t> nodes;
        auto next_rank_ = next_rank;

        while (next_rank_ != my_rank) {
            nodes.push_back(next_rank_);
            if (n_layer_window[next_rank_] > 0) {
                break;
            }
            next_rank_   = (next_rank_   + 1) % n_world;
            current_rank = (current_rank + 1) % n_world;
        }

        if (next_rank_ == my_rank) {
            // only one node
            ctx->next_node_ip = "";
            socket_to_close   = ctx->send_socket;
            ctx->send_socket  = nullptr;
        } else {
            // iterate node reverse
            zmq::socket_t * socket = nullptr;
            std::string ip;
            for (int i = nodes.size() - 1; i > 0; --i) {
                auto rank = nodes[i];
                ip = try_connect(ctx, rank, topo_helper, n_world, &socket);
                if (!ip.empty()) {
                    next_connect_rank = rank;
                    break;
                }
            }
            topo_helper[next_connect_rank].is_forwarder = 1;
            if (next_connect_rank != next_rank) {
                // reset socket
                GGML_ASSERT(socket != nullptr);
                GGML_ASSERT(!ip.empty());
                socket_to_close   = ctx->send_socket;
                ctx->send_socket  = socket;
                ctx->next_node_ip = ip;
                ctx->cparams.original_next_rank = next_connect_rank;
            }
        }
    } else if (n_layer_window[next_rank] <= 0 && topo_helper[next_rank].is_forwarder == 0) {
        socket_to_close = ctx->send_socket;
    }

    // notify next exiting node
    if (socket_to_close != nullptr) {
        GGML_ASSERT(n_layer_window[next_rank] <= 0 && topo_helper[next_rank].is_forwarder == 0);
        try {
            auto msgs = topohelper_to_messages(topo_helper, n_world);
            socket_to_close->set(zmq::sockopt::linger, 3500);
            zmq::send_multipart(*socket_to_close, msgs);
        } catch (const zmq::error_t & e) {
            LLAMA_LOG_INFO("Failed to send data: %s\n", e.what());
            return -1;
        }
    }
    
    // notify next connect node
    if (!ctx->next_node_ip.empty() && is_not_exit) {
        GGML_ASSERT(ctx->send_socket != nullptr);
        try {
            auto msgs = topohelper_to_messages(topo_helper, n_world);
            zmq::send_multipart(*ctx->send_socket, msgs);
        } catch (const zmq::error_t & e) {
            LLAMA_LOG_INFO("Failed to send data: %s\n", e.what());
            return -1;
        }
    }
    
    if (n_layer_window[my_rank] > 0) {
        *node_type = NodeType::NODE_TYPE_WORKER;
    } else if (topo_helper[my_rank].is_forwarder == 1) {
        *node_type = NodeType::NODE_TYPE_FORWARDER;
    } else {
        *node_type = NodeType::NODE_TYPE_EXIT;
    }

    if (ctx->send_socket != nullptr && *node_type != NodeType::NODE_TYPE_EXIT) {
        // recv the whole view of all nodes
        std::vector<zmq::message_t> msgs;
        if (!zmq::recv_multipart(*ctx->recv_socket, std::back_inserter(msgs))) {
            return -1;
        }
        GGML_ASSERT(msgs.size() == n_world);
        for (size_t i = 0; i < msgs.size(); i++) {
            topo_helper[i].deserialize((char *)msgs[i].data());
        }
        // broadcast the whole view
        if (next_connect_rank != 0) {
            try {
                zmq::send_multipart(*ctx->send_socket, msgs);
            } catch (const zmq::error_t & e) {
                LLAMA_LOG_INFO("Failed to send data: %s\n", e.what());
                return -1;
            }
        }
    }

    for (size_t i = 0; i < n_world; i++) {
        is_forwarder[i] = topo_helper[i].is_forwarder;
    }

    ctx->cparams.node_type = *node_type;

    if (socket_to_close != nullptr) {
        socket_to_close->close();
        delete socket_to_close;
    }
    delete [] topo_helper;
    return 0;
}

int llama_forward_messages(llama_context *ctx) {
    zmq::message_t message;
    int more = true;
    int timeout_ms = 10;
    ctx->recv_socket->setsockopt(ZMQ_RCVTIMEO, &timeout_ms, sizeof(timeout_ms));
    while (more) {
        auto recv_result = ctx->recv_socket->recv(message, zmq::recv_flags::none);
        if (!recv_result) {
            return -1;
        }
        size_t more_size = sizeof(more);
        ctx->recv_socket->getsockopt(ZMQ_RCVMORE, &more, &more_size);
        
        ctx->send_socket->send(message, 
            more ? zmq::send_flags::sndmore : zmq::send_flags::none);
    }
    return 0;
}

int llama_recv_layer_setup(struct llama_context * ctx, uint32_t * n_layer_window, uint32_t * n_gpu_layers) {
    uint32_t n_world = ctx->cparams.n_world;
    uint32_t my_rank = ctx->cparams.rank;

    // non-master ranks receive data from their previous rank
    std::vector<zmq::message_t> msgs;
    if (!zmq::recv_multipart(*ctx->recv_socket, std::back_inserter(msgs))) {
        return -1;
    }

    GGML_ASSERT(msgs[0].to_string() == "n_layer_window");
    GGML_ASSERT(msgs[1].size() == sizeof(uint32_t) * 32);
    memcpy(n_layer_window, msgs[1].data(), sizeof(uint32_t) * 32);

    if (msgs.size() > 2) {
        GGML_ASSERT(msgs[2].to_string() == "n_gpu_layers");
        GGML_ASSERT(msgs[3].size() == sizeof(uint32_t) * 32);
        memcpy(n_gpu_layers, msgs[3].data(), sizeof(uint32_t) * 32);
    }

    // non-master ranks forward the received message to their next rank
    try {
        if (my_rank == n_world - 1) {
            // last rank just sends an ack to pass the barrier
            msgs.clear();
            msgs.emplace_back("ACK", strlen("ACK"));
        }
        zmq::send_multipart(*ctx->send_socket, msgs);
    } catch (const zmq::error_t& e) {
        LLAMA_LOG_INFO("Failed to send data: %s\n", e.what());
        return -1;
    }
    
    return 0;
}

void llama_free_sockets(struct llama_context * ctx, char ** msg) {
    if (ctx == nullptr) {
        // error-path shutdown (e.g. the model failed to load): sockets were
        // never created, there is nothing to signal or poll
        return;
    }

    const uint32_t n_world   = ctx->cparams.n_world;
    const uint32_t my_rank   = ctx->cparams.rank;
    // to adapt to the new topology, use old next_rank
    const uint32_t next_rank = ctx->cparams.original_next_rank;

    if (n_world == 1) return;

    zmq::socket_t signal_sender(*ctx->sock_context, zmq::socket_type::push);
    signal_sender.set(zmq::sockopt::sndtimeo, 5000);
    std::string endp = "tcp://" + ctx->next_node_ip + ":" + std::to_string(map_rank_to_port(next_rank, ctx->signal_port));
    signal_sender.connect(endp);

    if (my_rank == 0) {
        // connect() is asynchronous: a dontwait send right after it is
        // silently dropped (EAGAIN) and the workers keep polling forever on
        // a normal master exit. Block instead (bounded by sndtimeo above).
        signal_sender.send(zmq::message_t("STOP", 4), zmq::send_flags::none);
    }

    // Wait for the STOP signal, but do not block forever: if the peer is
    // gone (e.g. SIGKILLed), a blocking recv would never return. On timeout
    // report "TIMEOUT" (NOT "STOP") and return — the caller decides whether
    // to keep waiting or to shut down.
    zmq::pollitem_t items[] = {{ctx->signal_socket->handle(), 0, ZMQ_POLLIN, 0}};
    zmq::poll(&items[0], 1, std::chrono::milliseconds(5000));
    if (items[0].revents & ZMQ_POLLIN) {
        zmq::message_t recv_msg;
        (void)ctx->signal_socket->recv(recv_msg, zmq::recv_flags::dontwait);
        std::string msg_str(static_cast<char*>(recv_msg.data()), recv_msg.size());
        if (msg_str == "STOP" && my_rank != 0) {
            signal_sender.send(recv_msg, zmq::send_flags::none);
        }
        if (msg == nullptr) {
            return;
        }
        delete[] *msg;  // clean up the old message if any
        *msg = new char[msg_str.size() + 1];
        std::strcpy(*msg, msg_str.c_str());
    } else {
        if (msg == nullptr) {
            return;
        }
        delete[] *msg;
        *msg = new char[8];
        std::strcpy(*msg, "TIMEOUT");
    }
}

void llama_update_context_with_rankworld(struct llama_context * ctx, 
                                                       uint32_t rank, 
                                                       uint32_t n_world, 
                                                       uint32_t worker_rank, 
                                                       uint32_t n_worker) {
    if (ctx) {
        ctx->cparams.rank    = rank;
        ctx->cparams.n_world = n_world;
        ctx->cparams.worker_rank = worker_rank;
        ctx->cparams.n_worker = n_worker;
    }
}
