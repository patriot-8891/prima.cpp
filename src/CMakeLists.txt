# TODO: should not use this
if (WIN32)
    if (BUILD_SHARED_LIBS)
        set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
    endif()
endif()

#
# libraries
#

# llama

add_library(llama
            ../include/llama.h
            llama.cpp
            llama-arch.cpp
            llama-arch.h
            llama-graph.cpp
            llama-graph.h
            llama-model.cpp
            llama-model-loader.h
            llama-quant.cpp
            llama-state.cpp
            llama-chat.cpp
            llama-context.cpp
            models/llama.cpp
            models/qwen.cpp
            models/qwen2.cpp
            models/qwen3.cpp
            models/qwen2moe.cpp
            models/qwen3moe.cpp
            models/rwkv6qwen2.cpp
            models/unsupported.cpp
            llama-dist.cpp
            network-utils.cpp
            ../common/profiler.cpp
            ../common/log.cpp
            llama-vocab.cpp
            llama-grammar.cpp
            llama-sampling.cpp
            unicode.h
            unicode.cpp
            unicode-data.cpp
            )

# the fork's public include/llama.h includes common/profiler.h (see AGENTS.md
# gotchas), so the llama target needs common/ on its include path;
# profiler.cpp (and thus libllama) uses gpt_log_* from common/log.cpp, which
# is shipped inside libllama so binaries that link only against llama
# (llama-quantize-stats, test-c) resolve those symbols
target_include_directories(llama PUBLIC . ../include ../common)
target_compile_features   (llama PUBLIC cxx_std_11) # don't bump

target_link_libraries(llama PUBLIC ggml)

# distributed inference (world > 1) talks over ZeroMQ
find_package(PkgConfig QUIET)
if (PkgConfig_FOUND)
    pkg_check_modules(ZMQ IMPORTED_TARGET libzmq)
endif()
if (ZMQ_FOUND)
    target_link_libraries(llama PUBLIC PkgConfig::ZMQ)
else()
    message(WARNING "libzmq not found - building llama without distributed inference support")
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_SHARED LLAMA_BUILD)
endif()
