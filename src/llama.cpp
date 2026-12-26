#include "zmq_addon.hpp"

#include "llama-impl.h"
#include "llama-ubatch.h"
#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-hparams.h"
#include "llama-cparams.h"
#include "llama-kv-cache.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-adapter.h"
#include "llama-context.h"
#include "llama-internal.h"
#include "llama-graph.h"
#include "llama-dist.h"
#include "llama-dist-wire.h"
#include "llama-vocab.h"
#include "llama-sampling.h"

#include "unicode.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "profiler.h"
#include "network-utils.h"

#ifdef GGML_USE_RPC
#  include "ggml-rpc.h"
#endif

#if defined(GGML_USE_VULKAN)
#  include "ggml-vulkan.h"
#elif defined(GGML_USE_SYCL)
#  include "ggml-sycl.h"
#elif defined(GGML_USE_KOMPUTE)
#   include "ggml-kompute.h"
#elif defined(GGML_USE_CANN)
#   include "ggml-cann.h"
#endif

// TODO: replace with ggml API call
#define QK_K 256

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cfloat>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <future>
#include <initializer_list>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <chrono>
#include <regex>
#include <inttypes.h>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif


//
// helpers
//

// zmq helpers are in llama-dist.h / llama-dist.cpp


//
// llama helpers
//


//
// globals
//

struct llama_logger_state {
    ggml_log_callback log_callback = llama_log_callback_default;
    void * log_callback_user_data = nullptr;
};

static llama_logger_state g_logger_state;


void llama_perf_context_sync(struct llama_context * ctx, const struct llama_model * model) {
    ctx->t_start_us = model->t_start_us;
    ctx->t_load_us  = model->t_load_us;
}

static bool is_dtype_exist(struct model_params * n_params, enum ggml_type dtype) {
    switch (dtype) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:    
            return true;
        case GGML_TYPE_Q2_K:
            return n_params->layer_q2k    > 0 || n_params->output_q2k    > 0;
        case GGML_TYPE_Q4_K:
            return n_params->layer_q4k    > 0 || n_params->output_q4k    > 0;
        case GGML_TYPE_Q5_K:
            return n_params->layer_q5k    > 0 || n_params->output_q5k    > 0;
        case GGML_TYPE_Q6_K:
            return n_params->layer_q6k    > 0 || n_params->output_q6k    > 0;
        case GGML_TYPE_IQ2_XXS:
            return n_params->layer_iq2xxs > 0 || n_params->output_iq2xxs > 0;
        case GGML_TYPE_Q5_0:
            return n_params->layer_q50    > 0 || n_params->output_q50    > 0;
        case GGML_TYPE_Q8_0:
            return n_params->layer_q80    > 0 || n_params->output_q80    > 0;
        case GGML_TYPE_IQ1_S:
            return n_params->layer_iq1s   > 0 || n_params->output_iq1s   > 0;
        case GGML_TYPE_IQ4_NL:
            return n_params->layer_iq4nl  > 0 || n_params->output_iq4nl  > 0;
        case GGML_TYPE_IQ1_M:
            return n_params->layer_iq1m   > 0 || n_params->output_iq1m   > 0;
        default:
            throw std::runtime_error("Unrecognized data type\n");
    }
}

void llama_profile_device(
                device_info * dev_info, 
         struct llama_model * model, 
         llama_model_loader * ml, 
                        int   gpu_mem,
                        int   n_predict,
                        int   n_ctx, 
                        int   n_threads,
                       bool   flash_attn,
                        int   gpu_device) {
    dev_info->device_name               = device_name();
    dev_info->device_os                 = device_os();
    dev_info->cpu_props.cores           = device_cpu_cores();

    dev_info->memory.total_physical     = round(device_physical_memory(false) / (double)(1 << 30) * 100) / 100;
    dev_info->memory.available_physical = round(device_physical_memory(true)  / (double)(1 << 30) * 100) / 100;

    GGML_ASSERT(dev_info->memory.total_physical     > 0 && "Failed to parse total physical memory\n");
    GGML_ASSERT(dev_info->memory.available_physical > 0 && "Failed to parse available physical memory\n");

    dev_info->memory.used_can_swap      = round(device_swappable_memory()     / (double)(1 << 30) * 100) / 100;
    dev_info->memory.total_swap         = round(device_swap_memory(false)     / (double)(1 << 30) * 100) / 100;
    dev_info->memory.available_swap     = round(device_swap_memory(true)      / (double)(1 << 30) * 100) / 100;
    dev_info->memory.cpu_read_ram_bw    = device_memory_bw(n_threads);
    dev_info->memory.mem_cpy_delay      = device_cpu_mem_copy(model, n_threads);

    struct model_flops  * n_flops  = &dev_info->model_flops;
    struct model_params * n_params = &dev_info->model_params;
    struct model_bytes  * n_bytes  = &dev_info->model_bytes;   

    enum ggml_type inp_embd_dtype  = GGML_TYPE_F32;
    llama_model_n_flops(model, ml, n_flops, n_params, n_bytes, n_predict, n_ctx, &inp_embd_dtype, flash_attn);
    n_flops->inp_embd_ms = device_inp_embd_delay(model, inp_embd_dtype, 1, n_threads);

    device_disk_seq_bw(&dev_info->disk.read_seq_bw, &dev_info->disk.write_seq_bw, n_threads);
    device_disk_rnd_bw(&dev_info->disk.read_rnd_bw, &dev_info->disk.write_rnd_bw, n_threads);

    dev_info->gpu_support.metal         = device_has_metal();
    dev_info->gpu_support.cuda          = device_has_cuda();
    dev_info->gpu_support.vulkan        = device_has_vulkan();
    dev_info->gpu_support.kompute       = device_has_kompute();
    dev_info->gpu_support.gpublas       = device_has_gpublas();
    dev_info->gpu_support.blas          = device_has_blas();
    dev_info->gpu_support.sycl          = device_has_sycl();

    ggml_backend_dev_props cpu_props;
    ggml_backend_dev_props gpu_props;
    device_get_props(model, -1, &cpu_props); // -1 for cpu
    device_get_props(model, gpu_device, &gpu_props); // gpu_device (main_gpu)

    dev_info->cpu_props.name                = cpu_props.name;
    dev_info->cpu_props.description         = cpu_props.description;

#if defined(GGML_USE_METAL) || defined(GGML_USE_CUDA)
    dev_info->gpu_props.name                = gpu_props.name;
    dev_info->gpu_props.description         = gpu_props.description;
    dev_info->gpu_props.memory_free         = round(gpu_props.memory_free / (double)(1 << 30) * 100) / 100;
    dev_info->gpu_props.memory_free         = std::min((float)gpu_mem, dev_info->gpu_props.memory_free);
    dev_info->gpu_props.memory_total        = round(gpu_props.memory_total / (double)(1 << 30) * 100) / 100;
    dev_info->gpu_props.metal_read_vram_bw  = device_metal_read_vram_bw();
    dev_info->gpu_props.cuda_read_vram_bw   = device_cuda_read_vram_bw();
    dev_info->gpu_props.metal_mem_cpy_delay = device_metal_mem_copy(model);
    dev_info->gpu_props.cuda_mem_cpy_delay  = device_cuda_mem_copy(model);
#elif defined(GGML_USE_VULKAN)
    dev_info->gpu_props.name                = gpu_props.name;
    dev_info->gpu_props.description         = gpu_props.description;
    dev_info->gpu_props.memory_free         = round(gpu_props.memory_free / (double)(1 << 30) * 100) / 100;
    dev_info->gpu_props.memory_free         = std::min((float)gpu_mem, dev_info->gpu_props.memory_free);
    dev_info->gpu_props.memory_total        = round(gpu_props.memory_total / (double)(1 << 30) * 100) / 100;
    dev_info->gpu_props.vulkan_read_vram_bw = device_vulkan_read_vram_bw(gpu_device);
    dev_info->gpu_props.vulkan_mem_cpy_delay = device_vulkan_mem_copy(model, gpu_device);
#else
    (void)gpu_mem;
#endif

    if (is_dtype_exist(n_params, GGML_TYPE_F32)) {
        dev_info->cpu_props.flops_f32_f32         = device_cpu_flops  (model, GGML_TYPE_F32,  GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_f32_f32   = device_metal_flops(model, GGML_TYPE_F32,  GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_f32_f32    = device_cuda_flops (model, GGML_TYPE_F32,  GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_f32_f32    = device_vulkan_flops (model, GGML_TYPE_F32,  GGML_TYPE_F32, gpu_device);
    }

    if (is_dtype_exist(n_params, GGML_TYPE_F16)) {
        dev_info->cpu_props.flops_f16_f32         = device_cpu_flops  (model, GGML_TYPE_F16,  GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_f16_f32   = device_metal_flops(model, GGML_TYPE_F16,  GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_f16_f32    = device_cuda_flops (model, GGML_TYPE_F16,  GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_f16_f32    = device_vulkan_flops (model, GGML_TYPE_F16,  GGML_TYPE_F32, gpu_device);
    }

    if (is_dtype_exist(n_params, GGML_TYPE_Q2_K)) {
        dev_info->cpu_props.flops_q2k_f32         = device_cpu_flops  (model, GGML_TYPE_Q2_K, GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_q2k_f32   = device_metal_flops(model, GGML_TYPE_Q2_K, GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_q2k_f32    = device_cuda_flops (model, GGML_TYPE_Q2_K, GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_q2k_f32    = device_vulkan_flops (model, GGML_TYPE_Q2_K, GGML_TYPE_F32, gpu_device);
    }

    if (is_dtype_exist(n_params, GGML_TYPE_Q4_K)) {
        dev_info->cpu_props.flops_q4k_f32         = device_cpu_flops  (model, GGML_TYPE_Q4_K, GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_q4k_f32   = device_metal_flops(model, GGML_TYPE_Q4_K, GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_q4k_f32    = device_cuda_flops (model, GGML_TYPE_Q4_K, GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_q4k_f32    = device_vulkan_flops (model, GGML_TYPE_Q4_K, GGML_TYPE_F32, gpu_device);
    }

    if (is_dtype_exist(n_params, GGML_TYPE_Q5_K)) {
        dev_info->cpu_props.flops_q5k_f32         = device_cpu_flops  (model, GGML_TYPE_Q5_K, GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_q5k_f32   = device_metal_flops(model, GGML_TYPE_Q5_K, GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_q5k_f32    = device_cuda_flops (model, GGML_TYPE_Q5_K, GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_q5k_f32    = device_vulkan_flops (model, GGML_TYPE_Q5_K, GGML_TYPE_F32, gpu_device);
    }

    if (is_dtype_exist(n_params, GGML_TYPE_Q6_K)) {
        dev_info->cpu_props.flops_q6k_f32         = device_cpu_flops  (model, GGML_TYPE_Q6_K, GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_q6k_f32   = device_metal_flops(model, GGML_TYPE_Q6_K, GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_q6k_f32    = device_cuda_flops (model, GGML_TYPE_Q6_K, GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_q6k_f32    = device_vulkan_flops (model, GGML_TYPE_Q6_K, GGML_TYPE_F32, gpu_device);
    }

    if (is_dtype_exist(n_params, GGML_TYPE_IQ2_XXS)) {
        dev_info->cpu_props.flops_iq2xxs_f32      = device_cpu_flops  (model, GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_iq2xxs_f32= device_metal_flops(model, GGML_TYPE_IQ2_XXS, GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_iq2xxs_f32 = device_cuda_flops (model, GGML_TYPE_IQ2_XXS, GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_iq2xxs_f32 = device_vulkan_flops (model, GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, gpu_device);
    }

    if (is_dtype_exist(n_params, GGML_TYPE_Q5_0)) {
        dev_info->cpu_props.flops_q50_f32         = device_cpu_flops  (model, GGML_TYPE_Q5_0, GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_q50_f32   = device_metal_flops(model, GGML_TYPE_Q5_0, GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_q50_f32    = device_cuda_flops (model, GGML_TYPE_Q5_0, GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_q50_f32    = device_vulkan_flops (model, GGML_TYPE_Q5_0, GGML_TYPE_F32, gpu_device);
    }


    if (is_dtype_exist(n_params, GGML_TYPE_Q8_0)) {
        dev_info->cpu_props.flops_q80_f32         = device_cpu_flops  (model, GGML_TYPE_Q8_0, GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_q80_f32   = device_metal_flops(model, GGML_TYPE_Q8_0, GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_q80_f32    = device_cuda_flops (model, GGML_TYPE_Q8_0, GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_q80_f32    = device_vulkan_flops (model, GGML_TYPE_Q8_0, GGML_TYPE_F32, gpu_device);
    }

    if (is_dtype_exist(n_params, GGML_TYPE_IQ1_S)) {
        dev_info->cpu_props.flops_iq1s_f32        = device_cpu_flops  (model, GGML_TYPE_IQ1_S, GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_iq1s_f32  = device_metal_flops(model, GGML_TYPE_IQ1_S, GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_iq1s_f32   = device_cuda_flops (model, GGML_TYPE_IQ1_S, GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_iq1s_f32   = device_vulkan_flops (model, GGML_TYPE_IQ1_S, GGML_TYPE_F32, gpu_device);
    }

    if (is_dtype_exist(n_params, GGML_TYPE_IQ4_NL)) {
        dev_info->cpu_props.flops_iq4nl_f32       = device_cpu_flops   (model, GGML_TYPE_IQ4_NL, GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_iq4nl_f32 = device_metal_flops(model, GGML_TYPE_IQ4_NL, GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_iq4nl_f32  = device_cuda_flops (model, GGML_TYPE_IQ4_NL, GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_iq4nl_f32  = device_vulkan_flops (model, GGML_TYPE_IQ4_NL, GGML_TYPE_F32, gpu_device);
    }

    if (is_dtype_exist(n_params, GGML_TYPE_IQ1_M)) {
        dev_info->cpu_props.flops_iq1m_f32        = device_cpu_flops  (model, GGML_TYPE_IQ1_M, GGML_TYPE_F32, n_threads);
        dev_info->gpu_props.metal_flops_iq1m_f32  = device_metal_flops(model, GGML_TYPE_IQ1_M, GGML_TYPE_F32);
        dev_info->gpu_props.cuda_flops_iq1m_f32   = device_cuda_flops (model, GGML_TYPE_IQ1_M, GGML_TYPE_F32);
        dev_info->gpu_props.vulkan_flops_iq1m_f32   = device_vulkan_flops (model, GGML_TYPE_IQ1_M, GGML_TYPE_F32, gpu_device);
    }
}

ggml_backend_buffer_type_t llama_dev_buffer_type(struct llama_model * model, int device) {
    return llama_default_buffer_type_offload(*model, device);
}

// layer-window mapping helpers are in llama-dist.h / llama-dist.cpp


size_t llama_model_max_nodes(const llama_model & model) {
    return std::max<size_t>(8192, model.tensors_by_name.size()*5);
}


static void llama_lora_adapter_init_internal(struct llama_model * model, const char * path_lora, struct llama_lora_adapter & adapter) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    ggml_context * ctx = nullptr;
    struct gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(path_lora, meta_gguf_params);
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter file from " + std::string(path_lora));
    }

    // check metadata
    {
        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(ctx_gguf, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(ctx_gguf, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(ctx_gguf, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(ctx_gguf, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            gguf_free(ctx_gguf);
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model->arch) {
            gguf_free(ctx_gguf);
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora") {
            gguf_free(ctx_gguf);
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf);

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto get_ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            struct ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            ctx_map[buft] = buft_ctx;
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };
    for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else {
            gguf_free(ctx_gguf);
            ggml_free(ctx);
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // add tensors
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_lora_weight & w = it.second;

        if (!w.a || !w.b) {
            gguf_free(ctx_gguf);
            ggml_free(ctx);
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        auto * model_tensor = llama_get_model_tensor(model, name.c_str());
        if (!model_tensor) {
            gguf_free(ctx_gguf);
            ggml_free(ctx);
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model");
        }
        struct ggml_context * dev_ctx = get_ctx_for_buft(ggml_backend_buffer_get_type(model_tensor->buffer));
        // validate tensor shape
        if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
            gguf_free(ctx_gguf);
            ggml_free(ctx);
            throw std::runtime_error("tensor '" + name + "' has incorrect shape");
        }
        if (w.a->ne[1] != w.b->ne[0]) {
            gguf_free(ctx_gguf);
            ggml_free(ctx);
            throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
        }
        // save tensor to adapter
        struct ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        struct ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft);
            if (!buf) {
                gguf_free(ctx_gguf);
                ggml_free(ctx);
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
            adapter.ctxs.push_back(ctx_dev);
            adapter.bufs.push_back(buf);
        }
    }

    // set tensor data
    {
        llama_file gguf_file(path_lora, "rb");
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](struct ggml_tensor * orig, struct ggml_tensor * dev) {
            size_t offs = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, gguf_find_tensor(ctx_gguf, orig->name));
            size_t size = ggml_nbytes(orig);
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto orig = ab_map[it.first];
            auto dev  = it.second;
            set_tensor(orig.a, dev.a);
            set_tensor(orig.b, dev.b);
        }
    }

    LLAMA_LOG_INFO("%s: loaded %ld tensors from lora file\n", __func__, adapter.ab_map.size()*2);

    // free ctx for reading gguf
    gguf_free(ctx_gguf);
    ggml_free(ctx);
}

int32_t llama_lora_adapter_set(
            struct llama_context * ctx,
            struct llama_lora_adapter * adapter,
            float scale) {
    if (ctx->cparams.flash_attn) {
        LLAMA_LOG_ERROR("%s: flash_attn is not compatible with LoRA\n", __func__);
        return -1;
    }
    ctx->lora_adapters[adapter] = scale;
    ++ctx->lora_version;
    return 0;
}

int32_t llama_lora_adapter_remove(
            struct llama_context * ctx,
            struct llama_lora_adapter * adapter) {
    auto pos = ctx->lora_adapters.find(adapter);
    if (pos != ctx->lora_adapters.end()) {
        ctx->lora_adapters.erase(pos);
        ++ctx->lora_version;
        return 0;
    }
    return -1;
}

void llama_lora_adapter_clear(struct llama_context * ctx) {
    ctx->lora_adapters.clear();
    ++ctx->lora_version;
}

void llama_lora_adapter_free(struct llama_lora_adapter * adapter) {
    delete adapter;
}

//
// interface implementation
//
struct llama_model_params llama_model_default_params() {
    struct llama_model_params result = {
        /*.n_world                     =*/ 1,
        /*.rank                        =*/ 0,
        /*.n_layer_window              =*/ {0},
        /*.n_gpu_layers                =*/ 0,
        /*.split_mode                  =*/ LLAMA_SPLIT_MODE_LAYER,
        /*.main_gpu                    =*/ 0,
        /*.tensor_split                =*/ nullptr,
        /*.rpc_servers                 =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.vocab_only                  =*/ false,
        /*.use_mmap                    =*/ true,
        /*.use_mlock                   =*/ false,
        /*.check_tensors               =*/ false,
        /*.keep_out_in_metal           =*/ true,
        /*.keep_out_in_cuda            =*/ false,
    };

#ifdef GGML_USE_METAL
    // note: we usually have plenty of VRAM, so by default offload all layers to the GPU
    result.n_gpu_layers = 999;
#endif

    return result;
}

struct llama_context_params llama_context_default_params() {
    struct llama_context_params result = {
        /*.n_world                     =*/ 1,
        /*.rank                        =*/ 0,
        /*.n_layer_window              =*/ {32},
        /*.n_gpu_layers                =*/ 0,
        /*.n_cycles                    =*/ 0,
        /*.prefetch                    =*/ false,
        /*.force                       =*/ false,
        /*.master_priority             =*/ 1.01,
        /*.keep_out_in_metal           =*/ true,
        /*.keep_out_in_cuda            =*/ false,
        /*.master_ip                   =*/ nullptr,
        /*.next_node_ip                =*/ nullptr,
        /*.data_port                   =*/ 9000,
        /*.signal_port                 =*/ 10000,
        /*.n_ctx                       =*/ 512,
        /*.n_predict                   =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ 1.0f,
        /*.yarn_beta_fast              =*/ 32.0f,
        /*.yarn_beta_slow              =*/ 1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.logits_all                  =*/ false,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.flash_attn                  =*/ false,
        /*.no_perf                     =*/ true,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
    };

    return result;
}

struct llama_sampler_chain_params llama_sampler_chain_default_params() {
    struct llama_sampler_chain_params result = {
        /*.no_perf                     =*/ true,
    };

    return result;
}

size_t llama_max_devices(void) {
    return 16;
}

bool llama_supports_mmap(void) {
    return llama_mmap::SUPPORTED;
}

bool llama_supports_mlock(void) {
    return llama_mlock::SUPPORTED;
}

bool llama_supports_gpu_offload(void) {
#if defined(GGML_USE_VULKAN) || \
    defined(GGML_USE_SYCL) || defined(GGML_USE_KOMPUTE) || defined(GGML_USE_RPC)
    // Defined when llama.cpp is compiled with support for offloading model layers to GPU.
    return true;
#else
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr ||
        ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU_FULL) != nullptr;
#endif
}

void llama_backend_init(void) {
    ggml_time_init();

    // needed to initialize f16 tables
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }
}

void llama_numa_init(enum ggml_numa_strategy numa) {
    if (numa != GGML_NUMA_STRATEGY_DISABLED) {
        ggml_numa_init(numa);
    }
}

void llama_attach_threadpool(
             struct llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->threadpool       = threadpool;
    ctx->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_detach_threadpool(struct llama_context * ctx) {
    ctx->threadpool       = nullptr;
    ctx->threadpool_batch = nullptr;
}

void llama_backend_free(void) {
    ggml_quantize_free();
}

int64_t llama_time_us(void) {
    return ggml_time_us();
}

    // Shell only: allocates the model, fills rpc_servers/devices. The actual
    // GGUF loading (arch/hparams/vocab/tensors) is done by
    // llama_load_model_from_file / llama_model_load + llm_load_tensors.
struct llama_model * llama_model_alloc(const char * path_model, struct llama_model_params params) {
    ggml_time_init();

    llama_model * model = new llama_model;

    unsigned cur_percentage = 0;
    if (params.progress_callback == NULL) {
        params.progress_callback_user_data = &cur_percentage;
        params.progress_callback = [](float progress, void * ctx) {
            unsigned * cur_percentage_p = (unsigned *) ctx;
            unsigned percentage = (unsigned) (100 * progress);
            while (percentage > *cur_percentage_p) {
                *cur_percentage_p = percentage;
                LLAMA_LOG_CONT(".");
                if (percentage >= 100) {
                    LLAMA_LOG_CONT("\n");
                }
            }
            return true;
        };
    }

    if (params.rpc_servers != nullptr && params.rpc_servers[0] != '\0') {
        // split the servers set them into model->rpc_servers
        std::string servers(params.rpc_servers);
        size_t pos = 0;
        while ((pos = servers.find(',')) != std::string::npos) {
            std::string server = servers.substr(0, pos);
            model->rpc_servers.push_back(server);
            servers.erase(0, pos + 1);
        }
        model->rpc_servers.push_back(servers);
    }

    // create list of devices to use with this model
    // currently, we use all available devices
    // TODO: rework API to give user more control over device selection
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        switch (ggml_backend_dev_type(dev)) {
            case GGML_BACKEND_DEVICE_TYPE_CPU:
            case GGML_BACKEND_DEVICE_TYPE_CPU_FULL:
                // skip CPU backends since they are `handled separately
                break;

            case GGML_BACKEND_DEVICE_TYPE_GPU:
            case GGML_BACKEND_DEVICE_TYPE_GPU_FULL:
                model->devices.push_back(dev);
                break;
        }
    }

    (void)path_model;

    return model;
}

// Full loader (upstream semantics): allocate the model shell, parse the GGUF
// (arch/hparams/vocab) and load the weights. Old upstream examples
// (llama-simple, llama-bench, tokenize, ...) rely on this.
struct llama_model * llama_load_model_from_file(const char * path_model, struct llama_model_params params) {
    if (path_model == nullptr) {
        LLAMA_LOG_ERROR("%s: path_model is NULL\n", __func__);
        return nullptr;
    }

    llama_model * model = llama_model_alloc(path_model, params);
    if (model == nullptr) {
        return nullptr;
    }

    llama_model_loader * ml = nullptr;
    try {
        ml = llama_model_load(path_model, model, &params);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to load model '%s': %s\n", __func__, path_model, err.what());
        llama_free_model(model);
        return nullptr;
    }

    if (!params.vocab_only) {
        if (params.n_world == 1) {
            // tensor loading distributes weights by n_layer_window; a
            // single-process run owns every layer (mirrors
            // llama_init_from_gpt_params_impl)
            params.n_layer_window[0] = llama_model_n_layers(model);
        }
        if (llm_load_tensors(ml, model, params) < 0) {
            LLAMA_LOG_ERROR("%s: failed to load tensors from '%s'\n", __func__, path_model);
            delete ml;
            llama_free_model(model);
            return nullptr;
        }
    }

    // the loader has moved its mmap mappings into the model and is not needed
    delete ml;
    return model;
}

void llama_free_model(struct llama_model * model) {
    delete model;
}


uint32_t * llama_context_n_layer_window(struct llama_context * ctx) {
    return ctx->cparams.n_layer_window;
}

void llama_free(struct llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const struct llama_context * ctx) {
    return ctx->cparams.n_ctx;
}

uint32_t llama_n_batch(const struct llama_context * ctx) {
    return ctx->cparams.n_batch;
}

uint32_t llama_n_ubatch(const struct llama_context * ctx) {
    return ctx->cparams.n_ubatch;
}

uint32_t llama_n_seq_max(const struct llama_context * ctx) {
    return ctx->kv_self.size;
}

enum llama_vocab_type llama_vocab_type(const struct llama_model * model) {
    return model->vocab.type;
}

int32_t llama_n_vocab(const struct llama_model * model) {
    return model->hparams.n_vocab;
}

int32_t llama_n_ctx_train(const struct llama_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t llama_n_embd(const struct llama_model * model) {
    return model->hparams.n_embd;
}

int32_t llama_n_layer(const struct llama_model * model) {
    return model->hparams.n_layer;
}

int32_t llama_n_head(const struct llama_model * model) {
    return model->hparams.n_head();
}

int32_t llama_n_ff_hidden(const struct llama_model * model) {
    return model->hparams.n_ff_arr[0];
}

const struct llama_model * llama_get_model(const struct llama_context * ctx) {
    return &ctx->model;
}

enum llama_pooling_type llama_pooling_type(const struct llama_context * ctx) {
    return ctx->cparams.pooling_type;
}

enum llama_rope_type llama_rope_type(const struct llama_model * model) {
    switch (model->arch) {
        // these models do not use RoPE
        case LLM_ARCH_GPT2:
        case LLM_ARCH_GPTJ:
        case LLM_ARCH_MPT:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_BLOOM:
        case LLM_ARCH_MAMBA:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_JAIS:
        case LLM_ARCH_RWKV6:
        case LLM_ARCH_RWKV6QWEN2:
            return LLAMA_ROPE_TYPE_NONE;

        // use what we call a normal RoPE, operating on pairs of consecutive head values
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_BAICHUAN:
        case LLM_ARCH_STARCODER:
        case LLM_ARCH_PLAMO:
        case LLM_ARCH_ORION:
        case LLM_ARCH_INTERNLM2:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_XVERSE:
        case LLM_ARCH_COMMAND_R:
        case LLM_ARCH_OLMO:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_CHATGLM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_CHAMELEON:
            return LLAMA_ROPE_TYPE_NORM;

        // the pairs of head values are offset by n_rot/2
        case LLM_ARCH_FALCON:
        case LLM_ARCH_GROK:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_BERT:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_STABLELM:
        case LLM_ARCH_BITNET:
        case LLM_ARCH_QWEN:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN35: // text-only: mrope with equal section positions == neox
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_PHI2:
        case LLM_ARCH_PHI3:
        case LLM_ARCH_GEMMA:
        case LLM_ARCH_GEMMA2:
        case LLM_ARCH_GEMMA3:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_STARCODER2:
        case LLM_ARCH_OPENELM:
        case LLM_ARCH_GPTNEOX:
        case LLM_ARCH_CODESHELL:
        case LLM_ARCH_NEMOTRON:
        case LLM_ARCH_EXAONE:
        case LLM_ARCH_MINICPM3:
            return LLAMA_ROPE_TYPE_NEOX;

        // all model arches should be listed explicitly here
        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");
    }

    return LLAMA_ROPE_TYPE_NONE;
}

float llama_rope_freq_scale_train(const struct llama_model * model) {
    return model->hparams.rope_freq_scale_train;
}

int32_t llama_model_meta_val_str(const struct llama_model * model, const char * key, char * buf, size_t buf_size) {
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_count(const struct llama_model * model) {
    return (int)model->gguf_kv.size();
}

int32_t llama_model_meta_key_by_index(const struct llama_model * model, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_model_meta_val_str_by_index(const struct llama_model * model, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_desc(const struct llama_model * model, char * buf, size_t buf_size) {
    return snprintf(buf, buf_size, "%s %s %s",
            llama_model_arch_name(model->arch),
            llama_model_type_name(model->type),
            llama_model_ftype_name(model->ftype).c_str());
}

uint64_t llama_model_size(const struct llama_model * model) {
    uint64_t size = 0;
    for (const auto & it : model->tensors_by_name) {
        size += ggml_nbytes(it.second);
    }
    return size;
}

uint32_t llama_model_n_layers(const struct llama_model * model) {
    return model->hparams.n_layer;
}

uint32_t llama_model_n_gpu_layers(const struct llama_model * model) {
    return model->n_gpu_layers;
}

void llama_model_set_n_gpu_layers(struct llama_model * model, uint32_t value) {
    model->n_gpu_layers = value;
}

uint64_t llama_model_n_params(const struct llama_model * model) {
    uint64_t nparams = 0;
    for (const auto & it : model->tensors_by_name) {
        nparams += ggml_nelements(it.second);
    }
    return nparams;
}

uint32_t llama_model_n_embd_k_gqa(struct llama_model * model) {
    return model->hparams.n_embd_k_gqa();
}

uint32_t llama_model_n_embd_v_gqa(struct llama_model * model) {
    return model->hparams.n_embd_v_gqa();
}

static void llama_model_reset_tensors(struct llama_model * model) {
    model->buft_input.buft         = nullptr;
    model->buft_input.buft_matrix  = nullptr;
    model->buft_output.buft        = nullptr;
    model->buft_output.buft_matrix = nullptr;
    for (int i = 0; i < (int)model->hparams.n_layer; ++i) {
        model->buft_layer[i].buft  = nullptr;
        model->buft_layer[i].buft_matrix = nullptr;
    }

    // layers
    model->buft_layer.resize(0);
    model->layers.resize(0);
    
    // input
    model->tok_embd   = nullptr;
    model->type_embd  = nullptr;
    model->pos_embd   = nullptr;
    model->tok_norm   = nullptr;
    model->tok_norm_b = nullptr;

    // output
    model->output_norm     = nullptr;
    model->output_norm_b   = nullptr;
    model->output          = nullptr;
    model->output_b        = nullptr;
    model->output_norm_enc = nullptr;

    // classifier
    model->cls = nullptr;
    model->cls_b = nullptr;
    model->cls_out = nullptr;
    model->cls_out_b = nullptr;
}

static void count_n_flops(struct model_flops * n_flops, enum ggml_type dtype, enum profiler_layer_type ltype, int64_t n) {
    switch (ltype) {
        case PROFILER_LAYER_OUTPUT:
            switch (dtype) {
                case GGML_TYPE_F32:
                    n_flops->output_f32_f32    += n;
                    break;
                case GGML_TYPE_F16:
                    n_flops->output_f16_f32    += n;
                    break;
                case GGML_TYPE_Q2_K:
                    n_flops->output_q2k_f32    += n;
                    break;
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q4_0: // Q4_0 shares the Q4_K scheduling bucket (both 4.5 bpw;
                                     // the fork has no dedicated q40 flops/params fields)
                    n_flops->output_q4k_f32    += n;
                    break;
                case GGML_TYPE_Q5_K:
                    n_flops->output_q5k_f32    += n;
                    break;
                case GGML_TYPE_Q6_K:
                    n_flops->output_q6k_f32    += n;
                    break;
                case GGML_TYPE_IQ2_XXS:
                    n_flops->output_iq2xxs_f32 += n;
                    break;
                case GGML_TYPE_Q5_0:
                    n_flops->output_q50_f32    += n;
                    break;
                case GGML_TYPE_Q8_0:
                    n_flops->output_q80_f32    += n;
                    break;
                case GGML_TYPE_IQ1_S:
                    n_flops->output_iq1s_f32   += n;
                    break;
                case GGML_TYPE_IQ4_NL:
                    n_flops->output_iq4nl_f32  += n;
                    break;
                case GGML_TYPE_IQ1_M:
                    n_flops->output_iq1m_f32   += n;
                    break;
                default:
                    throw std::runtime_error("Unrecognized weight type in PROFILER_LAYER_OUTPUT\n");
            }
            break;

        case PROFILER_LAYER_BACKEND:
              switch (dtype) {
                case GGML_TYPE_F32:
                    n_flops->layer_f32_f32    += n;
                    break;
                case GGML_TYPE_F16:
                    n_flops->layer_f16_f32    += n;
                    break;
                case GGML_TYPE_Q2_K:
                    n_flops->layer_q2k_f32    += n;
                    break;
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q4_0: // shared bucket with Q4_K (4.5 bpw)
                    n_flops->layer_q4k_f32    += n;
                    break;
                case GGML_TYPE_Q5_K:
                    n_flops->layer_q5k_f32    += n;
                    break;
                case GGML_TYPE_Q6_K:
                    n_flops->layer_q6k_f32    += n;
                    break;
                case GGML_TYPE_IQ2_XXS:
                    n_flops->layer_iq2xxs_f32 += n;
                    break;
                case GGML_TYPE_Q5_0:
                    n_flops->layer_q50_f32    += n;
                    break;
                case GGML_TYPE_Q8_0:
                    n_flops->layer_q80_f32    += n;
                    break;
                case GGML_TYPE_IQ1_S:
                    n_flops->layer_iq1s_f32   += n;
                    break;
                case GGML_TYPE_IQ4_NL:
                    n_flops->layer_iq4nl_f32  += n;
                    break;
                case GGML_TYPE_IQ1_M:
                    n_flops->layer_iq1m_f32   += n;
                    break;
                default:
                    throw std::runtime_error("Unrecognized weight type in PROFILER_LAYER_BACKEND\n");
            }
            break;

        default:
            throw std::runtime_error("Unrecognized profiler layer type\n");
    }
}

static void count_n_params(struct model_params * n_params, enum ggml_type dtype, enum profiler_layer_type ltype, size_t n) {
    int64_t n_i64t = static_cast<int64_t>(n);
    switch (ltype) {
        case PROFILER_LAYER_INPUT:
            switch (dtype) {
                case GGML_TYPE_F32:
                    n_params->input_f32    += n_i64t;
                    break;
                case GGML_TYPE_F16:
                    n_params->input_f16    += n_i64t;
                    break;
                case GGML_TYPE_Q2_K:
                    n_params->input_q2k    += n_i64t;
                    break;
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q4_0: // shared bucket with Q4_K (4.5 bpw)
                    n_params->input_q4k    += n_i64t;
                    break;
                case GGML_TYPE_Q5_K:
                    n_params->input_q5k    += n_i64t;
                    break;
                case GGML_TYPE_Q6_K:
                    n_params->input_q6k    += n_i64t;
                    break;
                case GGML_TYPE_IQ2_XXS:
                    n_params->input_iq2xxs += n_i64t;
                    break;
                case GGML_TYPE_Q5_0:
                    n_params->input_q50    += n_i64t;
                    break;
                case GGML_TYPE_Q8_0:
                    n_params->input_q80    += n_i64t;
                    break;
                case GGML_TYPE_IQ1_S:
                    n_params->input_iq1s   += n_i64t;
                    break;
                case GGML_TYPE_IQ4_NL:
                    n_params->input_iq4nl  += n_i64t;
                    break;
                case GGML_TYPE_IQ1_M:
                    n_params->input_iq1m   += n_i64t;
                    break;
                default:
                    throw std::runtime_error("Unrecognized weight type in PROFILER_LAYER_OUTPUT\n");
            }
            break;

        case PROFILER_LAYER_OUTPUT:
            switch (dtype) {
                case GGML_TYPE_F32:
                    n_params->output_f32    += n_i64t;
                    break;
                case GGML_TYPE_F16:
                    n_params->output_f16    += n_i64t;
                    break;
                case GGML_TYPE_Q2_K:
                    n_params->output_q2k    += n_i64t;
                    break;
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q4_0: // shared bucket with Q4_K (4.5 bpw)
                    n_params->output_q4k    += n_i64t;
                    break;
                case GGML_TYPE_Q5_K:
                    n_params->output_q5k    += n_i64t;
                    break;
                case GGML_TYPE_Q6_K:
                    n_params->output_q6k    += n_i64t;
                    break;
                case GGML_TYPE_IQ2_XXS:
                    n_params->output_iq2xxs += n_i64t;
                    break;
                case GGML_TYPE_Q5_0:
                    n_params->output_q50    += n_i64t;
                    break;
                case GGML_TYPE_Q8_0:
                    n_params->output_q80    += n_i64t;
                    break;
                case GGML_TYPE_IQ1_S:
                    n_params->output_iq1s   += n_i64t;
                    break;
                case GGML_TYPE_IQ4_NL:
                    n_params->output_iq4nl  += n_i64t;
                    break;
                case GGML_TYPE_IQ1_M:
                    n_params->output_iq1m   += n_i64t;
                    break;
                default:
                    throw std::runtime_error("Unrecognized weight type in PROFILER_LAYER_OUTPUT\n");
            }
            break;

        case PROFILER_LAYER_BACKEND:
            switch (dtype) {
                case GGML_TYPE_F32:
                    n_params->layer_f32     += n_i64t;
                    break;
                case GGML_TYPE_F16:
                    n_params->layer_f16     += n_i64t;
                    break;
                case GGML_TYPE_Q2_K:
                    n_params->layer_q2k     += n_i64t;
                    break;
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q4_0: // shared bucket with Q4_K (4.5 bpw)
                    n_params->layer_q4k     += n_i64t;
                    break;
                case GGML_TYPE_Q5_K:
                    n_params->layer_q5k     += n_i64t;
                    break;
                case GGML_TYPE_Q6_K:
                    n_params->layer_q6k     += n_i64t;
                    break;
                case GGML_TYPE_IQ2_XXS:
                    n_params->layer_iq2xxs  += n_i64t;
                    break;
                case GGML_TYPE_Q5_0:
                    n_params->layer_q50     += n_i64t;
                    break;
                case GGML_TYPE_Q8_0:
                    n_params->layer_q80     += n_i64t;
                    break;
                case GGML_TYPE_IQ1_S:
                    n_params->layer_iq1s    += n_i64t;
                    break;
                case GGML_TYPE_IQ4_NL:
                    n_params->layer_iq4nl   += n_i64t;
                    break;
                case GGML_TYPE_IQ1_M:
                    n_params->layer_iq1m    += n_i64t;
                    break;
                default:
                    throw std::runtime_error("Unrecognized weight type in PROFILER_LAYER_BACKEND\n");
            }
            break;

        default:
            throw std::runtime_error("Unrecognized profiler layer type\n");
    }
}

static void count_n_bytes(struct model_bytes * n_bytes, enum profiler_layer_type ltype, size_t n) {
    int64_t n_i64t = static_cast<int64_t>(n);
    switch (ltype) {
        case PROFILER_LAYER_INPUT:
            n_bytes->nb_input  += n_i64t;
            break;

        case PROFILER_LAYER_OUTPUT:
            n_bytes->nb_output += n_i64t;
            break;

        case PROFILER_LAYER_BACKEND:
            n_bytes->nb_layer  += n_i64t;
            break;

        default:
            throw std::runtime_error("Unrecognized profiler layer type\n");
    }
}

void llama_model_compute_buf_size(
                             int64_t * cpu_buf, 
                             int64_t * gpu_buf, 
            const struct llama_model * model, 
   const struct llama_context_params   cparams,
                   enum backend_type   backend,
                                 int   my_rank,
                  struct model_bytes   n_bytes,
                                bool   offload,
                                bool   has_gpu_layers) {
    const llama_hparams hparams = model->hparams;
    bool is_master = my_rank == 0;

    // input tensors
    const int64_t n_inp_toks = cparams.n_ubatch;
    const int64_t n_inp_embd = hparams.n_embd  * cparams.n_ubatch;

    // activations (see figures/memory-allocation-map-for-activations.png for detailed allocation)
    const int64_t n_bak_embd = hparams.n_embd  * cparams.n_ubatch;
    const int64_t n_inp_pos  = cparams.n_ubatch;
    const int64_t n_kq_mask  = cparams.n_ctx   * cparams.n_ubatch;
    const int64_t n_norm     = hparams.n_embd  * cparams.n_ubatch;
    const int64_t n_qcur     = hparams.n_embd  * cparams.n_ubatch;
    const int64_t n_ffn_gate = hparams.n_ff()  * cparams.n_ubatch;
    const int64_t n_ffn_up   = hparams.n_ff()  * cparams.n_ubatch;
    const int64_t n_ffn_out  = hparams.n_embd  * cparams.n_ubatch;
    const int64_t n_ffn_inp  = hparams.n_embd  * cparams.n_ubatch;
    const int64_t n_kq       = cparams.n_ctx   * cparams.n_ubatch * hparams.n_head();
    const int64_t n_k        = cparams.n_ctx   * hparams.n_embd_head_k * hparams.n_head_kv();
    const int64_t n_v        = cparams.n_ctx   * hparams.n_embd_head_v * hparams.n_head_kv();
    const int64_t n_inp_out_ids = cparams.n_ubatch;

    // outputs
    const int64_t n_out_embd = hparams.n_embd  * cparams.n_ubatch;
    const int64_t n_result   = hparams.n_vocab * cparams.n_ubatch;

    // weights
    const int64_t nb_attn_norm_w = n_bytes.nb_attn_norm_w;
    const int64_t nb_attn_q_w    = n_bytes.nb_attn_q_w;
    const int64_t nb_output_w    = n_bytes.nb_output_w;
    
    // format bytes
    const int64_t type_size_f32 = ggml_type_size(GGML_TYPE_F32);
    const int64_t type_size_f16 = ggml_type_size(GGML_TYPE_F16);

    bool use_gpu = backend != BACKEND_CPU && has_gpu_layers;
    *gpu_buf = 0;
    *cpu_buf = 0;
    int64_t gpu_host_buf = 0;

    // GPU compute buffer
    // estimate the GPU compute buffer, here we can only estimate the upper bound of various models,
    // but cannot estimate the exact value.
    // BACKEND_VULKAN reuses the CUDA estimation: both backends allocate the same buffers through
    // the scheduler, and the output layer is kept on CPU by default (same semantics).
    if (backend == BACKEND_CUDA || backend == BACKEND_VULKAN) {
        *gpu_buf = (n_bak_embd + n_norm) * type_size_f32;

        if (is_master) {
            if (has_gpu_layers) {
                if (offload) {
                    *gpu_buf += std::max<int64_t>({
                        (n_qcur + n_inp_pos + n_kq_mask + n_inp_out_ids) * type_size_f32 + nb_attn_norm_w,
                        (n_qcur + n_inp_pos + n_norm) * type_size_f32 + nb_attn_norm_w,
                        (n_qcur + n_qcur + n_kq_mask + n_inp_pos) * type_size_f32,
                        (n_qcur + n_qcur + n_inp_pos) * type_size_f32 + nb_attn_q_w,
                        n_inp_pos * type_size_f32 + (n_k + n_v) * type_size_f16 + nb_attn_q_w
                    });
                } else {
                    *gpu_buf += (n_qcur + n_inp_pos + n_kq_mask + n_inp_out_ids) * type_size_f32;
                }
                *gpu_buf += (n_qcur + n_kq) * type_size_f32;
            } else {
                *gpu_buf += (n_qcur + n_kq) * type_size_f32;
                *gpu_buf += std::max<int64_t>({
                    (n_kq_mask + n_qcur + n_inp_pos) * type_size_f32 + nb_attn_norm_w,
                    (n_inp_pos + n_kq_mask) * type_size_f32 + n_v * type_size_f16 + nb_attn_norm_w,
                });
            }
            // we run the output layer on CPU by default
            if (cparams.keep_out_in_cuda) { 
                *gpu_buf += (n_out_embd + n_result) * type_size_f32 + nb_output_w;
            }
            gpu_host_buf  = (n_inp_toks + n_inp_embd + n_bak_embd + n_inp_pos + n_kq_mask + n_inp_out_ids + n_out_embd) * type_size_f32;
        } else {
            if (has_gpu_layers) {
                if (offload) {
                    *gpu_buf += (n_kq + n_qcur) * type_size_f32;
                    *gpu_buf += std::max<int64_t>({
                        (n_inp_pos + n_norm + n_kq_mask) * type_size_f32 + nb_attn_norm_w,
                        (n_inp_pos + n_norm + n_qcur)    * type_size_f32 + nb_attn_norm_w,
                        n_inp_pos * type_size_f32 + (n_k + n_v) * type_size_f16 + nb_attn_q_w,
                    });
                } else {
                    *gpu_buf += (n_inp_pos + n_kq_mask + n_qcur + n_qcur + n_kq) * type_size_f32;
                }
            } else {
                *gpu_buf += (n_qcur + n_kq + n_kq_mask + n_qcur + n_inp_pos) * type_size_f32 + nb_attn_norm_w;
            }
            gpu_host_buf  = (n_bak_embd + n_inp_pos + n_kq_mask) * type_size_f32;
        }
    } 
    
    else if (backend == BACKEND_METAL) {
        const int64_t nb_act_buf_base = (n_inp_pos + n_kq_mask) * type_size_f32;
        *gpu_buf = nb_act_buf_base;
        *cpu_buf = nb_act_buf_base;

        if (use_gpu) {
            if (is_master) {
                *cpu_buf += (n_inp_toks + n_inp_embd + n_bak_embd + n_inp_out_ids + n_out_embd + n_result) * type_size_f32;

                if (offload) {
                    *gpu_buf += (n_ffn_out + n_ffn_inp + n_inp_out_ids) * type_size_f32;
                    *gpu_buf += std::max(n_ffn_up + n_ffn_gate, n_qcur + n_qcur + n_kq) * type_size_f32;
                    *cpu_buf += n_norm * type_size_f32;
                    *cpu_buf += std::max(n_ffn_up + n_ffn_gate, n_qcur + n_qcur + n_kq) * type_size_f32;
                } else {
                    *gpu_buf += (n_bak_embd + n_inp_out_ids + n_norm) * type_size_f32;
                    *gpu_buf += std::max(n_ffn_up + n_ffn_gate, n_qcur + n_qcur + n_kq) * type_size_f32;
                }
            } else {
                *gpu_buf += (n_ffn_out + n_ffn_inp) * type_size_f32;
                *gpu_buf += std::max(n_ffn_up + n_ffn_gate, n_qcur + n_qcur + n_kq) * type_size_f32;

                *cpu_buf += n_bak_embd * type_size_f32;
                if (offload) {
                    *cpu_buf += n_norm * type_size_f32;
                    *cpu_buf += std::max(n_ffn_up + n_ffn_gate, n_qcur + n_qcur + n_kq) * type_size_f32;
                }
            }
        } else {
            *gpu_buf = 0;
            *cpu_buf = 0;
        }
    }

    else if (backend != BACKEND_CPU) {
        GGML_ASSERT(false && "Unsupported backend type for compute buffer estimation.\n");
    }

    // CPU compute buffer for NUMA system or Metal with ngl=0
    if (*cpu_buf == 0) {
        if (is_master) {
            *cpu_buf += (n_inp_toks + n_inp_embd + n_inp_out_ids + n_out_embd + n_result) * type_size_f32;   
        }
        if (offload) {
            *cpu_buf = (n_inp_pos + n_kq_mask + n_bak_embd + n_norm) * type_size_f32;
            *cpu_buf += std::max(n_ffn_gate + n_ffn_up, n_qcur + n_qcur + n_kq) * type_size_f32;
        }
        *cpu_buf += gpu_host_buf;
    }

    LLAMA_LOG_INFO("\n");
    LLAMA_LOG_INFO("%s: here the compute buffer size is a predicted upper bound, not an exact value\n", __func__);
    LLAMA_LOG_INFO("%s: (rank %d) compute buffer size = %7.2f MiB (GPU) + %7.2f MiB (CPU & GPU-host buffer)\n", __func__,
            my_rank, *gpu_buf / (1024.0 * 1024.0), *cpu_buf / (1024.0 * 1024.0));
    
    if (backend == BACKEND_CUDA) {
        // context GPU memory usage, i.e. the initial memory cost of creating a CUDA context, 
        // even before you launch any kernels or allocate your own buffers.
        // this value may vary by GPU and CUDA version, but it's lower than 400 MiB in most cases,
        // another 300 MiB is used to prevent accidental OOM.
        *gpu_buf += 700 * 1024 * 1024;
    } else if (backend == BACKEND_METAL) {
        // 300 MiB is used to prevent accidental OOM, e.g., automatic quantization conversion.
        *gpu_buf += 300 * 1024 * 1024;
    }
}

// Per-layer KV-cache sizes, mirroring llama_kv_cache_init()
// (src/llama-context.cpp): layer i stores (n_embd_k_gqa(i) + n_embd_k_s())
// key and (n_embd_v_gqa(i) + n_embd_v_s()) value elements per cache cell,
// and a 1-D tensor of ne elements takes ggml_row_size(type, ne) bytes —
// ggml_type_size() is the whole quant *block* size, not per element
// (using it overestimated q8_0 caches by ~17x and gave recurrent models,
// whose per-layer attention dims are zero, a 0-byte estimate).
static void llama_kv_cache_layer_sizes(
             const struct llama_hparams & hparams,
                   ggml_type              type_k,
                   ggml_type              type_v,
                   int64_t                n_kv,
                   uint64_t             * nb_k,
                   uint64_t             * nb_v) {
    const int64_t n_embd_k_s = hparams.n_embd_k_s();
    const int64_t n_embd_v_s = hparams.n_embd_v_s();
    for (int il = 0; il < (int) hparams.n_layer; il++) {
        const int64_t ne_k = ((int64_t) hparams.n_embd_k_gqa(il) + n_embd_k_s) * n_kv;
        const int64_t ne_v = ((int64_t) hparams.n_embd_v_gqa(il) + n_embd_v_s) * n_kv;
        *nb_k += ggml_row_size(type_k, ne_k);
        *nb_v += ggml_row_size(type_v, ne_v);
    }
}

// hybrid models (qwen35) use two caches: attention layers keep a normal
// token-level K/V cache (kv_self), recurrent layers keep a fixed number of
// F32 state rows per sequence (kv_recur)
static void llama_kv_cache_layer_sizes_hybrid(
             const struct llama_hparams & hparams,
                   ggml_type              type_k,
                   ggml_type              type_v,
                   int64_t                n_kv_attn,
                   int64_t                n_kv_recr,
                   uint64_t             * nb_k,
                   uint64_t             * nb_v) {
    const int64_t n_embd_k_s = hparams.n_embd_k_s();
    const int64_t n_embd_v_s = hparams.n_embd_v_s();
    for (int il = 0; il < (int) hparams.n_layer; il++) {
        if (hparams.is_recr(il)) {
            // recurrent layer: state rows only, always F32
            *nb_k += ggml_row_size(GGML_TYPE_F32, n_embd_k_s * n_kv_recr);
            *nb_v += ggml_row_size(GGML_TYPE_F32, n_embd_v_s * n_kv_recr);
        } else {
            *nb_k += ggml_row_size(type_k, (int64_t) hparams.n_embd_k_gqa(il) * n_kv_attn);
            *nb_v += ggml_row_size(type_v, (int64_t) hparams.n_embd_v_gqa(il) * n_kv_attn);
        }
    }
}

void llama_total_kv_size(
                            uint64_t * cpu_cache,
                            uint64_t * gpu_cache,
            const struct llama_model * model,
   const struct llama_context_params   cparams,
                                bool   use_gpu) {
    const llama_hparams & hparams = model->hparams;
    const bool recurrent = llama_model_is_recurrent(model);
    const bool hybrid    = llama_model_is_hybrid(model);
    // pure-recurrent models keep a fixed number of cells per sequence and hold
    // the states in f32 (see llama_kv_cache_init() in llama-context.cpp);
    // hybrid models keep a regular cache for the attention layers
    const ggml_type type_k = (recurrent && !hybrid) ? GGML_TYPE_F32 : cparams.type_k;
    const ggml_type type_v = (recurrent && !hybrid) ? GGML_TYPE_F32 : cparams.type_v;
    const int64_t n_kv = (recurrent && !hybrid) ? std::max(1u, cparams.n_seq_max) : cparams.n_ctx;

    uint64_t nb_k = 0, nb_v = 0;
    if (hybrid) {
        llama_kv_cache_layer_sizes_hybrid(hparams, type_k, type_v, n_kv,
            std::max(1u, cparams.n_seq_max), &nb_k, &nb_v);
    } else {
        llama_kv_cache_layer_sizes(hparams, type_k, type_v, n_kv, &nb_k, &nb_v);
    }
    const uint64_t nb = nb_k + nb_v;

    if (use_gpu) {
        int n_gpu_layers = std::min(cparams.n_gpu_layers, hparams.n_layer);
        *gpu_cache = nb * n_gpu_layers;
        *cpu_cache = nb * (llama_model_n_layers(model) - n_gpu_layers);
    } else {
        *gpu_cache = 0;
        *cpu_cache = nb * llama_model_n_layers(model);
    }
}

void llama_kv_size(
                             int64_t * cpu_cache,
                             int64_t * gpu_cache,
            const struct llama_model * model,
   const struct llama_context_params   cparams,
                                bool   use_gpu) {
    const llama_hparams & hparams = model->hparams;
    const int64_t n_layer     = llama_model_n_layers(model);
    const int64_t n_ctx       = cparams.n_ctx;
    const int64_t n_history   = cparams.n_predict;
    const int64_t n_pad       = cparams.flash_attn ? 256u : 32u;
    const bool recurrent      = llama_model_is_recurrent(model);
    const bool hybrid         = llama_model_is_hybrid(model);
    const ggml_type type_k    = (recurrent && !hybrid) ? GGML_TYPE_F32 : cparams.type_k;
    const ggml_type type_v    = (recurrent && !hybrid) ? GGML_TYPE_F32 : cparams.type_v;
    // pure-recurrent models keep a fixed number of cells per sequence
    // (llama_kv_cache_init() in llama-context.cpp)
    const int64_t n_kv        = (recurrent && !hybrid) ? std::max(1u, cparams.n_seq_max)
                                          : std::min(n_ctx, std::max(n_pad, GGML_PAD(n_history, n_pad)));

    uint64_t nb_k = 0, nb_v = 0;
    if (hybrid) {
        llama_kv_cache_layer_sizes_hybrid(hparams, type_k, type_v, n_kv,
            std::max(1u, cparams.n_seq_max), &nb_k, &nb_v);
    } else {
        llama_kv_cache_layer_sizes(hparams, type_k, type_v, n_kv, &nb_k, &nb_v);
    }
    const int64_t nb = nb_k + nb_v;

    if (use_gpu) {
        const int64_t n_gpu_layers = std::min(n_layer, static_cast<int64_t>(cparams.n_gpu_layers));
        *gpu_cache = nb * n_gpu_layers;
        *cpu_cache = nb * (n_layer - n_gpu_layers);
    } else {
        *gpu_cache = 0;
        *cpu_cache = nb * n_layer;
    }
}

void llama_model_n_flops(
            struct llama_model * model, 
     struct llama_model_loader * ml, 
            struct model_flops * n_flops, 
           struct model_params * n_params, 
            struct model_bytes * n_bytes,
                 const int64_t   n_history,
                 const int64_t   n_ctx, 
                enum ggml_type * inp_embd_dtype,
                          bool   flash_attn) {
    const llama_hparams hparams  = model->hparams;
    const int64_t n_layer        = hparams.n_layer;
    const int64_t n_vocab        = hparams.n_vocab;
    const int64_t n_embd         = hparams.n_embd;
    const int64_t n_head         = hparams.n_head();
    const int64_t n_head_kv      = hparams.n_head_kv();
    const int64_t n_ff           = hparams.n_ff();
    const int64_t n_embd_head_k  = hparams.n_embd_head_k;
    const int64_t n_embd_head_v  = hparams.n_embd_head_v;
    const int64_t n_expert       = hparams.n_expert;
    const int64_t n_expert_used  = hparams.n_expert_used;
    const int64_t n_pad          = flash_attn ? 256u : 32u;
    const int64_t n_kv           = std::min(n_ctx, std::max(n_pad, GGML_PAD(n_history, n_pad)));

    // assign all the tensors on CPU by default
    model->buft_input  = llama_default_buffer_type_cpu(*model, true);
    model->buft_output = llama_default_buffer_type_cpu(*model, true);
    model->buft_layer.resize(n_layer);
    for (int i = 0; i < (int)n_layer; ++i) {
        model->buft_layer[i] = llama_default_buffer_type_cpu(*model, true);
    }

    // count used buffer types
    std::map<ggml_backend_buffer_type_t, int> buft_layer_count;
    buft_layer_count[model->buft_input.buft]++;
    buft_layer_count[model->buft_input.buft_matrix]++;
    buft_layer_count[model->buft_output.buft]++;
    buft_layer_count[model->buft_output.buft_matrix]++;
    for (int i = 0; i < (int)n_layer; ++i) {
        buft_layer_count[model->buft_layer[i].buft]++;
        buft_layer_count[model->buft_layer[i].buft_matrix]++;
    }
    GGML_ASSERT(buft_layer_count.size() == 1);

    // create one context per buffer type
    size_t ctx_size = ggml_tensor_overhead() * (ml->n_tensors + 1);

    // for moe merged tensors
    ctx_size += ggml_tensor_overhead() * n_layer * 3;

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    struct ggml_context * ctx = nullptr;
    for (auto & it : buft_layer_count) {
        struct ggml_init_params params = {
            /*.mem_size   =*/ ctx_size,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(params);
        if (!ctx) {
            throw std::runtime_error(format("failed to create context\n"));
        }
        ctx_map[it.first] = ctx;
    }

    const uint32_t n_layer_window[32] = {(uint32_t)n_layer};
    bool use_mmap_buffer = false;
    
    model->layers.resize(n_layer);

    switch (model->arch) {
            case LLM_ARCH_LLAMA:
            case LLM_ARCH_REFACT:
            case LLM_ARCH_MINICPM:
            case LLM_ARCH_GRANITE:
            case LLM_ARCH_GRANITE_MOE:
                llm_load_llama_tensors(*ml, *model, ctx_map, 1, 0, n_layer_window, &use_mmap_buffer, false);
                break;
            case LLM_ARCH_QWEN:
                llm_load_qwen_tensors(*ml, *model, ctx_map, 1, 0, n_layer_window, false);
                break;
            case LLM_ARCH_QWEN2:
                llm_load_qwen2_tensors(*ml, *model, ctx_map, 1, 0, n_layer_window, false);
                break;
            case LLM_ARCH_QWEN2MOE:
                llm_load_qwen2moe_tensors(*ml, *model, ctx_map, 1, 0, n_layer_window, false);
                break;
            case LLM_ARCH_QWEN3:
                llm_load_qwen3_tensors(*ml, *model, ctx_map, 1, 0, n_layer_window, false);
                break;
            case LLM_ARCH_QWEN3MOE:
                llm_load_qwen3moe_tensors(*ml, *model, ctx_map, 1, 0, n_layer_window, false);
                break;
            case LLM_ARCH_QWEN35:
                llm_load_qwen35_tensors(*ml, *model, ctx_map, 1, 0, n_layer_window, false);
                break;
            case LLM_ARCH_QWEN35MOE:
                llm_load_qwen35_tensors(*ml, *model, ctx_map, 1, 0, n_layer_window, false, true);
                break;
            case LLM_ARCH_GEMMA3:
                llm_load_gemma3_tensors(*ml, *model, ctx_map, 1, 0, n_layer_window, false);
                break;
            case LLM_ARCH_GEMMA4:
                llm_load_gemma4_tensors(*ml, *model, ctx_map, 1, 0, n_layer_window, false);
                break;
            case LLM_ARCH_RWKV6QWEN2:
                llm_load_rwkv6qwen2_tensors(*ml, *model, ctx_map, 1, 0, n_layer_window, false);
                break;
            default:
                throw std::runtime_error("unsupported architecture\n");
    }

    bool rope_used = false;

    for (auto * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
        std::string tensor_name(ggml_get_name(cur));
        std::regex blk_regex("blk\\.\\d+\\.(.+)");
        std::smatch match;

        if (std::regex_match(tensor_name, match, blk_regex) && match.size() > 1) {
            std::string blk_suffix = match[1].str();

            if (blk_suffix == "attn_norm.weight" || blk_suffix == "ffn_norm.weight" ||
                blk_suffix == "post_attention_norm.weight" || blk_suffix == "post_ffw_norm.weight") {
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 4 * n_embd + 1); // rms norm
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, n_embd); // norm weights
                n_bytes->nb_attn_norm_w = std::max(n_bytes->nb_attn_norm_w, (int64_t)ggml_nbytes(cur));
            } else if (blk_suffix == "attn_q.weight") {
                // qwen35: fused Q+gate projection, twice the usual width
                const int64_t q_width_mul = model->arch == LLM_ARCH_QWEN35 ? 2 : 1;
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_embd * q_width_mul);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 2.5 * n_embd);  // rope
                n_bytes->nb_attn_q_w = std::max(n_bytes->nb_attn_q_w, (int64_t)ggml_nbytes(cur));
            } else if (blk_suffix == "attn_k.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_head_kv * n_embd_head_k);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 2.5 * n_embd_head_k * n_head_kv); // rope
                count_n_flops (n_flops,  GGML_TYPE_F16, PROFILER_LAYER_BACKEND, 2 * n_embd_head_k * n_head * n_kv * n_head_kv); // compute kq with kvcache
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 7 * n_head * n_kv); // scale, mask, and softmax
            } else if (blk_suffix == "attn_v.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_head_kv * n_embd_head_v);
                count_n_flops (n_flops,  GGML_TYPE_F16, PROFILER_LAYER_BACKEND, 2 * n_embd_head_v * n_head * n_kv * n_head_kv); // compute kqv with kvcache
            } else if (blk_suffix == "attn_output.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_embd);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, n_embd); // shortcut
            } else if (blk_suffix == "ffn_gate.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_ff);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 8 * n_ff); // SiLU
                n_bytes->nb_ffn_gate_w = std::max(n_bytes->nb_ffn_gate_w, (int64_t)ggml_nbytes(cur));
            } else if (blk_suffix == "ffn_down.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_ff);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, n_embd); // shortcut
                n_bytes->nb_ffn_down_w = std::max(n_bytes->nb_ffn_down_w, (int64_t)ggml_nbytes(cur));
            } else if (blk_suffix == "ffn_up.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_ff);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, n_ff); // silu(gate(x)) * up(x)
            } else if (blk_suffix.compare(0, 9, "time_mix_") == 0 || blk_suffix.compare(0, 12, "channel_mix_") == 0) {
                // rwkv6 / rwkv6qwen2: the time-mix (token-shift attention) tensors.
                // Weight matrices cost 2 flops per element (matmul); elementwise
                // tensors (lerp_*, decay) are slightly overestimated, which is
                // acceptable for scheduling purposes
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * ggml_nelements(cur));
                if (blk_suffix == "time_mix_key.weight"    || blk_suffix == "time_mix_value.weight" ||
                    blk_suffix == "time_mix_receptance.weight" || blk_suffix == "time_mix_gate.weight" ||
                    blk_suffix == "time_mix_output.weight") {
                    // gated linear attention state update + read (recurrent, no KV cache):
                    // k^T v outer product and q @ state per token
                    count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 2 * n_embd * n_embd);
                    n_bytes->nb_attn_q_w = std::max(n_bytes->nb_attn_q_w, (int64_t)ggml_nbytes(cur));
                }
            } else if (blk_suffix.compare(0, 8, "attn_qkv") == 0 ||
                       blk_suffix.compare(0, 9, "attn_gate") == 0 ||
                       blk_suffix.compare(0, 4, "ssm_") == 0) {
                // qwen35: linear-attention (gated delta net) projections (attn_qkv,
                // attn_qkv_gate, attn_gate), conv1d (ssm_conv1d) and the elementwise /
                // normalization tensors (ssm_dt, ssm_a, ssm_beta, ssm_alpha,
                // ssm_beta_alpha, ssm_norm, ssm_out). Matmul-like tensors cost
                // 2 flops per element; the elementwise ones are slightly
                // overestimated, which is acceptable for scheduling purposes
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * ggml_nelements(cur));
                if (blk_suffix == "ssm_out.weight" && (model->arch == LLM_ARCH_QWEN35 || model->arch == LLM_ARCH_QWEN35MOE)) {
                    // the per-token cost of the recurrent op itself, once per
                    // gated delta net layer: state decay + delta dot + rank-1
                    // update + readout ~= 8 * S*S*H_v, plus the short conv
                    // 2 * d_conv * conv_channels (F32, like the rwkv GLA branch)
                    const int64_t ssm_state_flops = 8 * (int64_t) hparams.ssm_d_state * hparams.ssm_d_state * hparams.ssm_dt_rank;
                    const int64_t conv_channels   = hparams.ssm_d_inner + 2 * (int64_t) hparams.ssm_n_group * hparams.ssm_d_state;
                    const int64_t conv_flops      = 2 * (int64_t) hparams.ssm_d_conv * conv_channels;
                    count_n_flops (n_flops, GGML_TYPE_F32, PROFILER_LAYER_BACKEND, ssm_state_flops + conv_flops);
                }
            } else if (blk_suffix == "attn_q.bias" || blk_suffix == "attn_k.bias" || blk_suffix == "attn_v.bias" || blk_suffix == "blk.0.attn_output.bias" || blk_suffix == "ffn_down.bias") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, n_embd);
            } else if (blk_suffix == "ffn_gate.bias" || blk_suffix == "ffn_up.bias") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, n_ff);
            } else if (blk_suffix == "attn_q_norm.weight" || blk_suffix == "attn_k_norm.weight") {
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 4 * n_embd_head_k); // rms norm
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, n_embd_head_k); // norm weights
            } else if (blk_suffix == "ffn_gate_inp.weight") { // optional: expert tensors
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_expert);
            } else if (blk_suffix == "ffn_gate_inp_shexp.weight") { // shared-expert gate (qwen35moe)
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd);
            } else if (blk_suffix == "ffn_gate_shexp.weight" || blk_suffix == "ffn_up_shexp.weight") {
                // shared expert (qwen35moe): dense FFN half, width n_ff_shexp (or n_ff)
                const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_ff_shexp);
            } else if (blk_suffix == "ffn_down_shexp.weight") {
                const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_ff_shexp);
                n_bytes->nb_ffn_down_w = std::max(n_bytes->nb_ffn_down_w, (int64_t)ggml_nbytes(cur));
            } else if (blk_suffix == "ffn_gate_exps.weight" || blk_suffix == "ffn_down_exps.weight" || blk_suffix == "ffn_up_exps.weight") {
                // qwen35moe routes through n_ff_exp-wide experts; the other MoE
                // archs use n_ff as the expert width
                const int64_t n_ff_e = (model->arch == LLM_ARCH_QWEN35MOE)
                    ? (hparams.n_ff_exp ? hparams.n_ff_exp : n_ff / n_expert_used)
                    : n_ff;
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_ff_e * n_expert);
            } else {
                LLAMA_LOG_INFO("Uncaught tensor\n");
                return;
            }
            count_n_params(n_params, cur->type,         PROFILER_LAYER_BACKEND, ggml_nelements(cur));
            count_n_bytes (n_bytes,                     PROFILER_LAYER_BACKEND, ggml_nbytes(cur));
        } else {
            if (tensor_name == "token_embd.weight") {
                count_n_params(n_params, cur->type,     PROFILER_LAYER_INPUT, ggml_nelements(cur));
                count_n_bytes (n_bytes,                 PROFILER_LAYER_INPUT, ggml_nbytes(cur));
                *inp_embd_dtype = cur->type;
            } else if (tensor_name == "output_norm.weight") {
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_OUTPUT, 4 * n_embd + 1);
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_OUTPUT, n_embd);
                count_n_params(n_params, cur->type,     PROFILER_LAYER_OUTPUT, ggml_nelements(cur));
                count_n_bytes (n_bytes,                 PROFILER_LAYER_OUTPUT, ggml_nbytes(cur));
            } else if (tensor_name == "output.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_OUTPUT, 2 * n_embd * n_vocab);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_OUTPUT, 5 * n_vocab); // softmax
                count_n_params(n_params, cur->type,     PROFILER_LAYER_OUTPUT, ggml_nelements(cur));
                count_n_bytes (n_bytes,                 PROFILER_LAYER_OUTPUT, ggml_nbytes(cur));
                n_bytes->nb_output_w = std::max(n_bytes->nb_output_w, (int64_t)ggml_nbytes(cur));
            } else if (tensor_name == "rope_freqs.weight") {
                if (!rope_used) {
                    count_n_params(n_params, cur->type,     PROFILER_LAYER_BACKEND, ggml_nelements(cur));
                    count_n_bytes (n_bytes,                 PROFILER_LAYER_BACKEND, ggml_nbytes(cur));
                    rope_used = true;
                }
            } else {
                LLAMA_LOG_INFO("Uncaught tensor\n");
                return;
            }
        }
    }

    // use average values instead of total values
    n_flops->layer_f32_f32    = static_cast<int64_t>((double)n_flops->layer_f32_f32    / (double)n_layer);
    n_flops->layer_f16_f32    = static_cast<int64_t>((double)n_flops->layer_f16_f32    / (double)n_layer);
    n_flops->layer_q2k_f32    = static_cast<int64_t>((double)n_flops->layer_q2k_f32    / (double)n_layer);
    n_flops->layer_q4k_f32    = static_cast<int64_t>((double)n_flops->layer_q4k_f32    / (double)n_layer);
    n_flops->layer_q5k_f32    = static_cast<int64_t>((double)n_flops->layer_q5k_f32    / (double)n_layer);
    n_flops->layer_q6k_f32    = static_cast<int64_t>((double)n_flops->layer_q6k_f32    / (double)n_layer);
    n_flops->layer_iq2xxs_f32 = static_cast<int64_t>((double)n_flops->layer_iq2xxs_f32 / (double)n_layer);
    n_flops->layer_q50_f32    = static_cast<int64_t>((double)n_flops->layer_q50_f32    / (double)n_layer);
    n_flops->layer_q80_f32    = static_cast<int64_t>((double)n_flops->layer_q80_f32    / (double)n_layer);
    n_flops->layer_iq1s_f32   = static_cast<int64_t>((double)n_flops->layer_iq1s_f32   / (double)n_layer);
    n_flops->layer_iq4nl_f32  = static_cast<int64_t>((double)n_flops->layer_iq4nl_f32  / (double)n_layer);
    n_flops->layer_iq1m_f32   = static_cast<int64_t>((double)n_flops->layer_iq1m_f32   / (double)n_layer);
    
    n_params->layer_f32      = static_cast<int64_t>((double)n_params->layer_f32     / (double)n_layer);
    n_params->layer_f16      = static_cast<int64_t>((double)n_params->layer_f16     / (double)n_layer);
    n_params->layer_q2k      = static_cast<int64_t>((double)n_params->layer_q2k     / (double)n_layer);
    n_params->layer_q4k      = static_cast<int64_t>((double)n_params->layer_q4k     / (double)n_layer);
    n_params->layer_q5k      = static_cast<int64_t>((double)n_params->layer_q5k     / (double)n_layer);
    n_params->layer_q6k      = static_cast<int64_t>((double)n_params->layer_q6k     / (double)n_layer);
    n_params->layer_iq2xxs   = static_cast<int64_t>((double)n_params->layer_iq2xxs  / (double)n_layer);
    n_params->layer_q50      = static_cast<int64_t>((double)n_params->layer_q50     / (double)n_layer);
    n_params->layer_q80      = static_cast<int64_t>((double)n_params->layer_q80     / (double)n_layer);
    n_params->layer_iq1s     = static_cast<int64_t>((double)n_params->layer_iq1s    / (double)n_layer);
    n_params->layer_iq4nl    = static_cast<int64_t>((double)n_params->layer_iq4nl   / (double)n_layer);
    n_params->layer_iq1m     = static_cast<int64_t>((double)n_params->layer_iq1m    / (double)n_layer);
    
    n_bytes->nb_layer        = static_cast<int64_t>((double)n_bytes->nb_layer       / (double)n_layer);

    // reset ml, model, and clear contexts
    ml->n_created = 0;
    ml->size_data = 0;
    llama_model_reset_tensors(model);
    ggml_free(ctx);
    ctx_map.clear();
}

struct ggml_tensor * llama_get_model_tensor(struct llama_model * model, const char * name) {
    auto it = std::find_if(model->tensors_by_name.begin(), model->tensors_by_name.end(),
            [name](const std::pair<std::string, struct ggml_tensor *> & it) {
                return it.first == name;
            });
    if (it == model->tensors_by_name.end()) {
        return nullptr;
    }
    return it->second;
}

bool llama_model_has_encoder(const struct llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5:        return true;
        case LLM_ARCH_T5ENCODER: return true;
        default:                 return false;
    }
}

bool llama_model_has_decoder(const struct llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5ENCODER: return false;
        default:                 return true;
    }
}

llama_token llama_model_decoder_start_token(const struct llama_model * model) {
    return model->hparams.dec_start_token_id;
}

bool llama_model_is_recurrent(const struct llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_MAMBA:  return true;
        case LLM_ARCH_RWKV6:  return true;
        case LLM_ARCH_RWKV6QWEN2:  return true;
        case LLM_ARCH_QWEN35: return true; // hybrid: most layers are gated delta net (see llama_model_is_hybrid)
        case LLM_ARCH_QWEN35MOE: return true; // same hybrid, MoE FFN
        default:              return false;
    }
}

// hybrid recurrent/attention model (qwen35): recurrent, but with some full
// attention layers, so it needs two KV caches (see llama_context::kv_recur)
bool llama_model_is_hybrid(const struct llama_model * model) {
    if (!llama_model_is_recurrent(model)) {
        return false;
    }
    for (uint32_t i = 0; i < model->hparams.n_layer; ++i) {
        if (!model->hparams.is_recr(i)) {
            return true;
        }
    }
    return false;
}

struct llama_lora_adapter * llama_lora_adapter_init(struct llama_model * model, const char * path_lora) {
    try {
        struct llama_lora_adapter * adapter = new llama_lora_adapter(model);
        llama_lora_adapter_init_internal(model, path_lora, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());
        return nullptr;
    }
}

static bool llama_control_vector_init(struct llama_control_vector & cvec, const llama_model & model) {
    GGML_ASSERT(cvec.tensors.empty());
    GGML_ASSERT(cvec.ctxs.empty());
    GGML_ASSERT(cvec.bufs.empty());

    // count layer buffer types
    std::map<ggml_backend_buffer_type_t, int> buft_layer_count;
    for (int64_t i = 0; i < model.hparams.n_layer; i++) {
        buft_layer_count[model.buft_layer[i].buft]++;
    }

    // allocate contexts
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    for (auto & it : buft_layer_count) {
        int n_layers = it.second;
        struct ggml_init_params params = {
            /*.mem_size   =*/ n_layers * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return 1;
        }
        ctx_map[it.first] = ctx;
    }

    // make tensors
    cvec.tensors.reserve(model.hparams.n_layer);
    cvec.tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < model.hparams.n_layer; il++) {
        struct ggml_context * ctx = ctx_map.at(model.buft_layer[il].buft);
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, model.hparams.n_embd);
        cvec.tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    cvec.ctxs.reserve(ctx_map.size());
    cvec.bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        cvec.ctxs.push_back(ctx);
        cvec.bufs.push_back(buf);
    }

    return true;
}

int32_t llama_control_vector_apply(struct llama_context * lctx, const float * data, size_t len, int32_t n_embd, int32_t il_start, int32_t il_end) {
    const llama_model & model = lctx->model;
    llama_control_vector & cvec = lctx->cvec;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        cvec.layer_start = -1;
        cvec.layer_end   = -1;
        return 0;
    }

    if (n_embd != (int) model.hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return 1;
    }

    if (cvec.tensors.empty()) {
        if (!llama_control_vector_init(cvec, model)) {
            return 1;
        }
    }

    cvec.layer_start = il_start;
    cvec.layer_end   = il_end;

    for (size_t il = 1; il < model.hparams.n_layer; il++) {
        assert(cvec.tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(cvec.tensors[il], data + off, 0, n_embd * ggml_element_size(cvec.tensors[il]));
        }
    }

    return 0;
}

struct llama_kv_cache_view llama_kv_cache_view_init(const struct llama_context * ctx, int32_t n_seq_max) {
    struct llama_kv_cache_view result = {
        /*.n_cells            = */ 0,
        /*.n_seq_max          = */ n_seq_max,
        /*.token_count        = */ 0,
        /*.used_cells         = */ llama_get_kv_cache_used_cells(ctx),
        /*.max_contiguous     = */ 0,
        /*.max_contiguous_idx = */ -1,
        /*.cells              = */ nullptr,
        /*.cells_sequences    = */ nullptr,
    };
    return result;
}

void llama_kv_cache_view_free(struct llama_kv_cache_view * view) {
    if (view->cells != nullptr) {
        free(view->cells);
        view->cells = nullptr;
    }
    if (view->cells_sequences != nullptr) {
        free(view->cells_sequences);
        view->cells_sequences = nullptr;
    }
}

void llama_kv_cache_view_update(const struct llama_context * ctx, struct llama_kv_cache_view * view) {
    if (uint32_t(view->n_cells) < ctx->kv_self.size || view->cells == nullptr) {
        view->n_cells = int32_t(ctx->kv_self.size);
        void * p = realloc(view->cells, sizeof(struct llama_kv_cache_view_cell) * view->n_cells);
        GGML_ASSERT(p != nullptr && "Failed to alloc kv_cache_view cells");
        view->cells = (struct llama_kv_cache_view_cell *)p;
        p = realloc(view->cells_sequences, sizeof(llama_seq_id) * view->n_seq_max * view->n_cells);
        GGML_ASSERT(p != nullptr && "Failed to alloc kv_cache_view cells sequences");
        view->cells_sequences = (llama_seq_id *)p;
    }

    const std::vector<llama_kv_cell> & kv_cells = ctx->kv_self.cells;
    llama_kv_cache_view_cell * c_curr = view->cells;
    llama_seq_id * cs_curr = view->cells_sequences;
    int32_t used_cells = 0;
    int32_t token_count = 0;
    int32_t curr_contig_idx = -1;
    uint32_t max_contig = 0;
    int32_t max_contig_idx = -1;

    for (int32_t i = 0; i < int32_t(ctx->kv_self.size); i++, c_curr++, cs_curr += view->n_seq_max) {
        const size_t curr_size = kv_cells[i].seq_id.size();
        token_count += curr_size;
        c_curr->pos = kv_cells[i].pos + kv_cells[i].delta;

        if (curr_size > 0) {
            if (curr_contig_idx >= 0 && uint32_t(i - curr_contig_idx) > max_contig) {
                max_contig = i - curr_contig_idx;
                max_contig_idx = curr_contig_idx;
            }
            curr_contig_idx = -1;
        } else if (curr_contig_idx < 0) {
            curr_contig_idx = i;
        }

        int seq_idx = 0;
        for (const llama_seq_id it : kv_cells[i].seq_id) {
            if (seq_idx >= view->n_seq_max) {
                break;
            }
            cs_curr[seq_idx] = it;
            seq_idx++;
        }
        if (seq_idx != 0) {
            used_cells++;
        }
        for (; seq_idx < view->n_seq_max; seq_idx++) {
            cs_curr[seq_idx] = -1;
        }
    }
    if (curr_contig_idx >= 0 && kv_cells.size() - curr_contig_idx > max_contig) {
        max_contig_idx = curr_contig_idx;
        max_contig = kv_cells.size() - curr_contig_idx;
    }
    view->max_contiguous = max_contig;
    view->max_contiguous_idx = max_contig_idx;
    view->token_count = token_count;
    view->used_cells = used_cells;
    if (uint32_t(used_cells) != ctx->kv_self.used) {
        LLAMA_LOG_ERROR("%s: used cells mismatch. kv_cache says %d but we calculated %d\n",
            __func__, ctx->kv_self.used, used_cells);
    }
}

int32_t llama_get_kv_cache_token_count(const struct llama_context * ctx) {
    int result = 0;

    for (uint32_t i = 0; i < ctx->kv_self.size; i++) {
        result += ctx->kv_self.cells[i].seq_id.size();
    }

    return result;
}

int32_t llama_get_kv_cache_used_cells(const struct llama_context * ctx) {
    return ctx->kv_self.used;
}

void llama_kv_cache_clear(struct llama_context * ctx) {
    llama_kv_cache_clear(ctx->kv_self);
    if (ctx->kv_self.hybrid) {
        llama_kv_cache_clear(ctx->kv_recur);
    }
}

void llama_send_kv_cache_clear(struct llama_context * ctx) {
    if (ctx->send_socket == nullptr) {
        return;
    }
    
    try {
        std::vector<zmq::message_t> send_msgs;
        const char * cmd = "clear_kv_cache";
        send_msgs.emplace_back(cmd, strlen(cmd));
        zmq::send_multipart(*ctx->send_socket, send_msgs);
    } catch (const zmq::error_t & e) {
        LLAMA_LOG_INFO("Failed to send KV cache clear signal: %s\n", e.what());
    }
}

bool llama_kv_cache_seq_rm(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // hybrid models keep two caches; the recurrent cache is the restrictive one
    // (it refuses partial state erasure) and it fails without mutating anything,
    // so try it first - otherwise a refused partial rm would leave kv_self
    // half-pruned while kv_recur still holds the state
    if (ctx->kv_self.hybrid) {
        if (!llama_kv_cache_seq_rm(ctx->kv_recur, seq_id, p0, p1)) {
            return false;
        }
        return llama_kv_cache_seq_rm(ctx->kv_self, seq_id, p0, p1);
    }
    return llama_kv_cache_seq_rm(ctx->kv_self, seq_id, p0, p1);
}

void llama_send_kv_cache_seq_rm(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (ctx->send_socket == nullptr) {
        return;
    }

    try {
        std::vector<zmq::message_t> msgs;
        msgs.emplace_back("kv_seq_rm", strlen("kv_seq_rm"));
        msgs.emplace_back(&seq_id, sizeof(seq_id));
        msgs.emplace_back(&p0,     sizeof(p0));
        msgs.emplace_back(&p1,     sizeof(p1));
        zmq::send_multipart(*ctx->send_socket, msgs);
    } catch (const zmq::error_t & e) {
        LLAMA_LOG_WARN("Failed to send kv_seq_rm: %s\n", e.what());
    }
}

void llama_kv_cache_seq_cp(struct llama_context * ctx, llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }
    llama_kv_cache_seq_cp(ctx->kv_self, seq_id_src, seq_id_dst, p0, p1);
    if (ctx->kv_self.hybrid) {
        llama_kv_cache_seq_cp(ctx->kv_recur, seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_send_kv_cache_seq_cp(struct llama_context * ctx, llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (ctx->send_socket == nullptr) {
        return;
    }

    try {
        std::vector<zmq::message_t> msgs;
        msgs.emplace_back("kv_seq_cp", strlen("kv_seq_cp"));
        msgs.emplace_back(&seq_id_src, sizeof(seq_id_src));
        msgs.emplace_back(&seq_id_dst, sizeof(seq_id_dst));
        msgs.emplace_back(&p0,         sizeof(p0));
        msgs.emplace_back(&p1,         sizeof(p1));
        zmq::send_multipart(*ctx->send_socket, msgs);
    } catch (const zmq::error_t & e) {
        LLAMA_LOG_WARN("Failed to send kv_seq_cp: %s\n", e.what());
    }
}

void llama_kv_cache_seq_keep(struct llama_context * ctx, llama_seq_id seq_id) {
    llama_kv_cache_seq_keep(ctx->kv_self, seq_id);
    if (ctx->kv_self.hybrid) {
        llama_kv_cache_seq_keep(ctx->kv_recur, seq_id);
    }
}

void llama_send_kv_cache_seq_keep(struct llama_context * ctx, llama_seq_id seq_id) {
    if (ctx->send_socket == nullptr) {
        return;
    }

    try {
        std::vector<zmq::message_t> msgs;
        msgs.emplace_back("kv_seq_keep", strlen("kv_seq_keep"));
        msgs.emplace_back(&seq_id, sizeof(seq_id));
        zmq::send_multipart(*ctx->send_socket, msgs);
    } catch (const zmq::error_t & e) {
        LLAMA_LOG_WARN("Failed to send kv_seq_keep: %s\n", e.what());
    }
}

void llama_kv_cache_seq_add(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    if (delta == 0) {
        return;
    }

    llama_kv_cache_seq_add(ctx->kv_self, seq_id, p0, p1, delta);
    if (ctx->kv_self.hybrid) {
        llama_kv_cache_seq_add(ctx->kv_recur, seq_id, p0, p1, delta);
    }
}

void llama_send_kv_cache_seq_add(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    if (ctx->send_socket == nullptr) {
        return;
    }
    
    try {
        std::vector<zmq::message_t> msgs;
        msgs.emplace_back("kv_seq_add", strlen("kv_seq_add"));
        msgs.emplace_back(&seq_id, sizeof(seq_id));
        msgs.emplace_back(&p0,     sizeof(p0));
        msgs.emplace_back(&p1,     sizeof(p1));
        msgs.emplace_back(&delta,  sizeof(delta));
        zmq::send_multipart(*ctx->send_socket, msgs);
    } catch (const zmq::error_t & e) {
        LLAMA_LOG_WARN("Failed to send kv_seq_add: %s\n", e.what());
    }
}

void llama_kv_cache_seq_div(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }

    llama_kv_cache_seq_div(ctx->kv_self, seq_id, p0, p1, d);
    if (ctx->kv_self.hybrid) {
        llama_kv_cache_seq_div(ctx->kv_recur, seq_id, p0, p1, d);
    }
}

void llama_send_kv_cache_seq_div(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (ctx->send_socket == nullptr) {
        return;
    }

    try {
        std::vector<zmq::message_t> msgs;
        msgs.emplace_back("kv_seq_div", strlen("kv_seq_div"));
        msgs.emplace_back(&seq_id, sizeof(seq_id));
        msgs.emplace_back(&p0,     sizeof(p0));
        msgs.emplace_back(&p1,     sizeof(p1));
        msgs.emplace_back(&d,      sizeof(d));
        zmq::send_multipart(*ctx->send_socket, msgs);
    } catch (const zmq::error_t & e) {
        LLAMA_LOG_WARN("Failed to send kv_seq_div: %s\n", e.what());
    }
}

llama_pos llama_kv_cache_seq_pos_max(struct llama_context * ctx, llama_seq_id seq_id) {
    return llama_kv_cache_seq_pos_max(ctx->kv_self, seq_id);
}

void llama_kv_cache_defrag(struct llama_context * ctx) {
    llama_kv_cache_defrag(ctx->kv_self);
}

void llama_kv_cache_update(struct llama_context * ctx) {
    llama_kv_cache_update_internal(*ctx);
}

// deprecated
size_t llama_get_state_size(struct llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(struct llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(struct llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(struct llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(struct llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}


void llama_set_n_threads(struct llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->cparams.n_threads       = n_threads;
    ctx->cparams.n_threads_batch = n_threads_batch;
}

int32_t llama_n_threads(struct llama_context * ctx) {
    return ctx->cparams.n_threads;
}

int32_t llama_n_threads_batch(struct llama_context * ctx) {
    return ctx->cparams.n_threads_batch;
}

void llama_set_abort_callback(struct llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->abort_callback      = abort_callback;
    ctx->abort_callback_data = abort_callback_data;
}

void llama_set_embeddings(struct llama_context * ctx, bool embeddings) {
    ctx->cparams.embeddings = embeddings;
}

void llama_set_causal_attn(struct llama_context * ctx, bool causal_attn) {
    ctx->cparams.causal_attn = causal_attn;
}

struct llama_batch llama_batch_get_one(
             llama_token * tokens,
                 int32_t   n_tokens,
               llama_pos   pos_0,
            llama_seq_id   seq_id) {
    return {
        /*n_tokens       =*/ n_tokens,
        /*tokens         =*/ tokens,
        /*embd           =*/ nullptr,
        /*pos            =*/ nullptr,
        /*n_seq_id       =*/ nullptr,
        /*seq_id         =*/ nullptr,
        /*logits         =*/ nullptr,
        /*all_pos_0      =*/ pos_0,
        /*all_pos_1      =*/ 1,
        /*all_seq_id     =*/ seq_id,
    };
}

struct llama_batch llama_batch_init(int32_t n_tokens_alloc, int32_t embd, int32_t n_seq_max) {
    llama_batch batch = {
        /*n_tokens       =*/ 0,
        /*tokens         =*/ nullptr,
        /*embd           =*/ nullptr,
        /*pos            =*/ nullptr,
        /*n_seq_id       =*/ nullptr,
        /*seq_id         =*/ nullptr,
        /*logits         =*/ nullptr,
        /*all_pos_0      =*/ 0,
        /*all_pos_1      =*/ 0,
        /*all_seq_id     =*/ 0,
    };

    if (embd) {
        batch.embd = (float *) malloc(sizeof(float) * n_tokens_alloc * embd);
    } else {
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_tokens_alloc);
    }

    batch.pos      = (llama_pos *)     malloc(sizeof(llama_pos)      * n_tokens_alloc);
    batch.n_seq_id = (int32_t *)       malloc(sizeof(int32_t)        * n_tokens_alloc);
    batch.seq_id   = (llama_seq_id **) malloc(sizeof(llama_seq_id *) * (n_tokens_alloc + 1));
    for (int i = 0; i < n_tokens_alloc; ++i) {
        batch.seq_id[i] = (llama_seq_id *) malloc(sizeof(llama_seq_id) * n_seq_max);
    }
    batch.seq_id[n_tokens_alloc] = nullptr;

    batch.logits   = (int8_t *)        malloc(sizeof(int8_t)         * n_tokens_alloc);

    return batch;
}

void llama_batch_free(struct llama_batch batch) {
    if (batch.token)    free(batch.token);
    if (batch.embd)     free(batch.embd);
    if (batch.pos)      free(batch.pos);
    if (batch.n_seq_id) free(batch.n_seq_id);
    if (batch.seq_id) {
        for (int i = 0; batch.seq_id[i] != nullptr; ++i) {
            free(batch.seq_id[i]);
        }
        free(batch.seq_id);
    }
    if (batch.logits)   free(batch.logits);
}

int32_t llama_encode(
        struct llama_context * ctx,
          struct llama_batch   batch) {
    const int ret = llama_encode_internal(*ctx, batch);
    if (ret < 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        struct llama_context * ctx,
          struct llama_batch   batch,
                        bool   server_mode) {
    return llama_decode_internal(*ctx, batch, server_mode);
}

void llama_synchronize(struct llama_context * ctx) {
    for (ggml_backend_sched_t sched : ctx->sched) {
        ggml_backend_sched_synchronize(sched);
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (ctx->n_queued_tokens == 1) {
        if (!ctx->cparams.no_perf && ctx->n_eval >= 0) { // ignore the first 5 evals due to preheat
            ctx->t_eval_us += ggml_time_us() - ctx->t_compute_start_us;
        }
        ctx->n_eval++;
    } else if (ctx->n_queued_tokens > 1) {
        if (!ctx->cparams.no_perf) {
            ctx->t_p_eval_us += ggml_time_us() - ctx->t_compute_start_us;
        }
        ctx->n_p_eval += ctx->n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (ctx->n_queued_tokens > 0 && !ctx->has_evaluated_once) {
        ctx->t_load_us = ggml_time_us() - ctx->t_start_us;
        ctx->has_evaluated_once = true;
    }

    ctx->n_queued_tokens = 0;
    ctx->t_compute_start_us = 0;
}

float * llama_get_logits(struct llama_context * ctx) {
    llama_synchronize(ctx);

    // reorder logits for backward compatibility
    // TODO: maybe deprecate this
    llama_output_reorder(ctx);

    return ctx->logits;
}

float * llama_get_logits_ith(struct llama_context * ctx, int32_t i) {
    int32_t j = -1;
    llama_synchronize(ctx);

    try {
        if (ctx->logits == nullptr) {
            throw std::runtime_error("no logits");
        }

        if (i < 0) {
            j = ctx->n_outputs + i;
            if (j < 0) {
                throw std::runtime_error(format("negative index out of range [0, %d)", ctx->n_outputs));
            }
        } else if ((size_t) i >= ctx->output_ids.size()) {
            throw std::runtime_error(format("out of range [0, %lu)", ctx->output_ids.size()));
        } else {
            j = ctx->output_ids[i];
        }

        if (j < 0) {
            throw std::runtime_error(format("batch.logits[%d] != true", i));
        }
        if (j >= ctx->n_outputs) {
            // This should not happen
            throw std::runtime_error(format("corrupt output buffer (j=%d, n_outputs=%d)", j, ctx->n_outputs));
        }

        return ctx->logits + j*ctx->model.hparams.n_vocab;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_get_embeddings(struct llama_context * ctx) {
    llama_synchronize(ctx);

    // reorder embeddings for backward compatibility
    // TODO: maybe deprecate this
    llama_output_reorder(ctx);

    return ctx->embd;
}

float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i) {
    int32_t j = -1;

    llama_synchronize(ctx);

    try {
        if (ctx->embd == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        if (i < 0) {
            j = ctx->n_outputs + i;
            if (j < 0) {
                throw std::runtime_error(format("negative index out of range [0, %d)", ctx->n_outputs));
            }
        } else if ((size_t) i >= ctx->output_ids.size()) {
            throw std::runtime_error(format("out of range [0, %lu)", ctx->output_ids.size()));
        } else {
            j = ctx->output_ids[i];
        }

        if (j < 0) {
            throw std::runtime_error(format("batch.logits[%d] != true", i));
        }
        if (j >= ctx->n_outputs) {
            // This should not happen
            throw std::runtime_error(format("corrupt output buffer (j=%d, n_outputs=%d)", j, ctx->n_outputs));
        }

        return ctx->embd + j*ctx->model.hparams.n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_get_embeddings_seq(struct llama_context * ctx, llama_seq_id seq_id) {
    llama_synchronize(ctx);

    auto it = ctx->embd_seq.find(seq_id);
    if (it == ctx->embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

//
// vocab
//

const char * llama_token_get_text(const struct llama_model * model, llama_token token) {
    return llama_token_get_text_impl(model->vocab, token);
}

float llama_token_get_score(const struct llama_model * model, llama_token token) {
    return llama_token_get_score_impl(model->vocab, token);
}

enum llama_token_attr llama_token_get_attr(const struct llama_model * model, llama_token token) {
    return llama_token_get_attr_impl(model->vocab, token);
}

bool llama_token_is_eog(const struct llama_model * model, llama_token token) {
    return llama_token_is_eog_impl(model->vocab, token);
}

bool llama_token_is_control(const struct llama_model * model, llama_token token) {
    return llama_token_is_control_impl(model->vocab, token);
}

llama_token llama_token_bos(const struct llama_model * model) {
    return llama_token_bos_impl(model->vocab);
}

llama_token llama_token_eos(const struct llama_model * model) {
    return llama_token_eos_impl(model->vocab);
}

llama_token llama_token_cls(const struct llama_model * model) {
    return llama_token_cls_impl(model->vocab);
}

llama_token llama_token_sep(const struct llama_model * model) {
    return llama_token_sep_impl(model->vocab);
}

llama_token llama_token_nl (const struct llama_model * model) {
    return llama_token_nl_impl(model->vocab);
}

llama_token llama_token_pad(const struct llama_model * model) {
    return llama_token_pad_impl(model->vocab);
}

bool llama_add_bos_token(const struct llama_model * model) {
    return llama_add_bos_token_impl(model->vocab);
}

bool llama_add_eos_token(const struct llama_model * model) {
    return llama_add_eos_token_impl(model->vocab);
}

llama_token llama_token_prefix(const struct llama_model * model) {
    return llama_token_prefix_impl(model->vocab);
}

llama_token llama_token_middle(const struct llama_model * model) {
    return llama_token_middle_impl(model->vocab);
}

llama_token llama_token_suffix(const struct llama_model * model) {
    return llama_token_suffix_impl(model->vocab);
}

llama_token llama_token_eot(const struct llama_model * model) {
    return llama_token_eot_impl(model->vocab);
}

//
// tokenization
//

int32_t llama_tokenize(
    const struct llama_model * model,
                  const char * text,
                     int32_t   text_len,
                 llama_token * tokens,
                     int32_t   n_tokens_max,
                        bool   add_special,
                        bool   parse_special) {
    return llama_tokenize_impl(model->vocab, text, text_len, tokens, n_tokens_max, add_special, parse_special);
}

int32_t llama_token_to_piece(
    const struct llama_model * model,
                 llama_token   token,
                        char * buf,
                     int32_t   length,
                     int32_t   lstrip,
                        bool   special) {
    return llama_token_to_piece_impl(model->vocab, token, buf, length, lstrip, special);
}

int32_t llama_detokenize(
    const struct llama_model * model,
           const llama_token * tokens,
                     int32_t   n_tokens,
                        char * text,
                     int32_t   text_len_max,
                        bool   remove_special,
                        bool   unparse_special) {
    return llama_detokenize_impl(model->vocab, tokens, n_tokens, text, text_len_max, remove_special, unparse_special);
}


//
// sampling
//

// TODO: remove indirection when vocab becomes accesible in llama-sampling.cpp
struct llama_sampler * llama_sampler_init_grammar(const struct llama_model * model, const char * grammar_str, const char * grammar_root) {
    return llama_sampler_init_grammar_impl(model->vocab, grammar_str, grammar_root);
}

//
// model split
//

int llama_split_path(char * split_path, size_t maxlen, const char * path_prefix, int split_no, int split_count) {
    static const char * const SPLIT_PATH_FORMAT = "%s-%05d-of-%05d.gguf";
    if (snprintf(split_path, maxlen, SPLIT_PATH_FORMAT, path_prefix, split_no + 1, split_count)) {
        return strlen(split_path);
    }
    return 0;
}

int llama_split_prefix(char * dest, size_t maxlen, const char * split_path, int split_no, int split_count) {
    std::string str_split_path(split_path);
    char postfix[32];
    snprintf(postfix, 32, "-%05d-of-%05d.gguf", split_no + 1, split_count);
    std::string str_postfix(postfix);

    // check if dest ends with postfix
    int size_prefix = str_split_path.size() - str_postfix.size();
    if (size_prefix > 0 && str_split_path.find(str_postfix, size_prefix) != std::string::npos) {
        snprintf(dest, std::min((size_t) size_prefix + 1, maxlen), "%s", split_path);
        return size_prefix;
    }

    return 0;
}

const char * llama_print_system_info(void) {
    static std::string s;

    s  = "";
    s += "AVX = "         + std::to_string(ggml_cpu_has_avx())         + " | ";
    s += "AVX_VNNI = "    + std::to_string(ggml_cpu_has_avx_vnni())    + " | ";
    s += "AVX2 = "        + std::to_string(ggml_cpu_has_avx2())        + " | ";
    s += "AVX512 = "      + std::to_string(ggml_cpu_has_avx512())      + " | ";
    s += "AVX512_VBMI = " + std::to_string(ggml_cpu_has_avx512_vbmi()) + " | ";
    s += "AVX512_VNNI = " + std::to_string(ggml_cpu_has_avx512_vnni()) + " | ";
    s += "AVX512_BF16 = " + std::to_string(ggml_cpu_has_avx512_bf16()) + " | ";
    s += "FMA = "         + std::to_string(ggml_cpu_has_fma())         + " | ";
    s += "NEON = "        + std::to_string(ggml_cpu_has_neon())        + " | ";
    s += "SVE = "         + std::to_string(ggml_cpu_has_sve())         + " | ";
    s += "ARM_FMA = "     + std::to_string(ggml_cpu_has_arm_fma())     + " | ";
    s += "F16C = "        + std::to_string(ggml_cpu_has_f16c())        + " | ";
    s += "FP16_VA = "     + std::to_string(ggml_cpu_has_fp16_va())     + " | ";
    s += "RISCV_VECT = "  + std::to_string(ggml_cpu_has_riscv_v())     + " | ";
    s += "WASM_SIMD = "   + std::to_string(ggml_cpu_has_wasm_simd())   + " | ";
    s += "BLAS = "        + std::to_string(ggml_cpu_has_blas())        + " | ";
    s += "SSE3 = "        + std::to_string(ggml_cpu_has_sse3())        + " | ";
    s += "SSSE3 = "       + std::to_string(ggml_cpu_has_ssse3())       + " | ";
    s += "VSX = "         + std::to_string(ggml_cpu_has_vsx())         + " | ";
    s += "MATMUL_INT8 = " + std::to_string(ggml_cpu_has_matmul_int8()) + " | ";
    s += "LLAMAFILE = "   + std::to_string(ggml_cpu_has_llamafile())   + " | ";

    return s.c_str();
}

struct llama_perf_context_data llama_perf_context(const struct llama_context * ctx) {
    struct llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data.t_start_ms  = 1e-3 * ctx->t_start_us;
    data.t_load_ms   = 1e-3 * ctx->t_load_us;
    data.t_p_eval_ms = 1e-3 * ctx->t_p_eval_us;
    data.t_eval_ms   = 1e-3 * ctx->t_eval_us;
    data.n_p_eval    = std::max(1, ctx->n_p_eval);
    data.n_eval      = std::max(1, ctx->n_eval);

    return data;
}

void llama_perf_context_print(const struct llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:   graphs reused = %10" PRIu64 "\n", __func__, ctx->n_graphs_reused);
}

void llama_perf_context_reset(struct llama_context * ctx) {
    ctx->t_start_us  = ggml_time_us();
    ctx->t_eval_us   = 0;
    ctx->n_eval      = -5; // set to -5 to ignore the first 5 evals due to preheat
    ctx->t_p_eval_us = ctx->n_p_eval = 0;
}

void llama_perf_dump_yaml(FILE * stream, const llama_context * ctx) {
    fprintf(stream, "\n");
    fprintf(stream, "###########\n");
    fprintf(stream, "# Timings #\n");
    fprintf(stream, "###########\n");
    fprintf(stream, "\n");

    fprintf(stream, "mst_eval: %.2f  # ms / token during generation\n",
            1.0e-3 * ctx->t_eval_us / ctx->n_eval);
    fprintf(stream, "mst_p_eval: %.2f  # ms / token during prompt processing\n",
            1.0e-3 * ctx->t_p_eval_us / ctx->n_p_eval);
    fprintf(stream, "n_eval: %d  # number of tokens generated (excluding the first one)\n", ctx->n_eval);
    fprintf(stream, "n_p_eval: %d  # number of tokens processed in batches at the beginning\n", ctx->n_p_eval);
    fprintf(stream, "t_eval_us: %" PRId64 "  # total microseconds spent generating tokens\n", ctx->t_eval_us);
    fprintf(stream, "t_load_us: %" PRId64 "  # total microseconds spent loading the model\n", ctx->t_load_us);
    fprintf(stream, "t_p_eval_us: %" PRId64 "  # total microseconds spent prompt processing\n", ctx->t_p_eval_us);
    fprintf(stream, "ts_eval: %.2f  # tokens / second during generation\n",
            1.0e6 * ctx->n_eval / ctx->t_eval_us);
    fprintf(stream, "ts_p_eval: %.2f  # tokens / second during prompt processing\n",
            1.0e6 * ctx->n_p_eval / ctx->t_p_eval_us);
}

// For internal test use
const std::vector<std::pair<std::string, struct ggml_tensor *>> & llama_internal_get_tensor_map(
    struct llama_context * ctx
) {
    return ctx->model.tensors_by_name;
}

void llama_log_set(ggml_log_callback log_callback, void * user_data) {
    ggml_log_set(log_callback, user_data);
    g_logger_state.log_callback = log_callback ? log_callback : llama_log_callback_default;
    g_logger_state.log_callback_user_data = user_data;
}

static void llama_log_internal_v(ggml_log_level level, const char * format, va_list args) {
    va_list args_copy;
    va_copy(args_copy, args);
    char buffer[128];
    int len = vsnprintf(buffer, 128, format, args);
    if (len < 128) {
        g_logger_state.log_callback(level, buffer, g_logger_state.log_callback_user_data);
    } else {
        char * buffer2 = new char[len + 1];
        vsnprintf(buffer2, len + 1, format, args_copy);
        buffer2[len] = 0;
        g_logger_state.log_callback(level, buffer2, g_logger_state.log_callback_user_data);
        delete[] buffer2;
    }
    va_end(args_copy);
}

void llama_log_internal(ggml_log_level level, const char * format, ...) {
    va_list args;
    va_start(args, format);
    llama_log_internal_v(level, format, args);
    va_end(args);
}

void llama_log_callback_default(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    fputs(text, stderr);
    fflush(stderr);
}








