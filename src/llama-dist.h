#pragma once

#include "llama.h"

#include <cstdint>

//
// distributed inference (world > 1): layer-window mapping
//
// a rank owns a layer if the layer falls into its slice of the repeating
// window. note that the walk starts at rank 1, so the window is a ring
// ordered [1, 2, ..., n_world-1, 0] - with -lw "16,8" layers 0..7 belong
// to rank 1 and layers 8..23 to rank 0 (the master computes the tail).
//
// contract: n_layer_window must point to a zero-padded buffer of at least
// LLAMA_MAX_WORLD (32) entries - see llama_context_params::n_layer_window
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
