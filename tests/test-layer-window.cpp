#include "llama-dist.h"

#include <cstdio>
#include <cstdint>

#undef NDEBUG
#include <cassert>

// the window buffers mirror production: llama_context_params::n_layer_window
// is a zero-padded uint32_t[32] (this_layer_is_mine() starts its walk at
// rank 1, so index n_world must stay readable)
#define WORLD_BUF(name, ...)                          \
    uint32_t name[32] = { 0 };                        \
    do {                                              \
        const uint32_t tmp[] = { __VA_ARGS__ };       \
        for (size_t i = 0; i < sizeof(tmp)/sizeof(tmp[0]); ++i) { \
            name[i] = tmp[i];                         \
        }                                             \
    } while (0)

int main(void) {
    printf("test-layer-window: layer-window ownership and local index mapping\n\n");

    //
    // world 1: a single window owns everything, identity mapping
    //
    {
        WORLD_BUF(w, 24);

        for (uint32_t l = 0; l < 24; ++l) {
            assert(this_layer_is_mine(l, 1, 0, w));
            assert(map_layer_to_local_id(l, 1, 0, w) == (int32_t) l);
            assert(map_layer_to_subgf_id(l, 0, 1, w) == 1);
        }

        printf("  world 1                     : ok\n");
    }

    //
    // world 2, -lw "16,8": the walk starts at rank 1, so the worker gets the
    // first 8 layers and the master the remaining 16
    //
    {
        WORLD_BUF(w, 16, 8);

        for (uint32_t l = 0; l < 24; ++l) {
            const bool mine_r0 = this_layer_is_mine(l, 2, 0, w);
            const bool mine_r1 = this_layer_is_mine(l, 2, 1, w);

            assert(mine_r0 != mine_r1);

            if (l < 8) {
                assert(!mine_r0 && mine_r1);
                assert(map_layer_to_local_id(l, 2, 1, w) == (int32_t) l);
                assert(map_layer_to_local_id(l, 2, 0, w) == -1);
                assert(map_layer_to_subgf_id(l, 1, 2, w) == 0);
                assert(map_layer_to_subgf_id(l, 0, 2, w) == -1);
            } else {
                assert(mine_r0 && !mine_r1);
                assert(map_layer_to_local_id(l, 2, 0, w) == (int32_t) (l - 8));
                assert(map_layer_to_local_id(l, 2, 1, w) == -1);
                assert(map_layer_to_subgf_id(l, 0, 2, w) == 1);
                assert(map_layer_to_subgf_id(l, 1, 2, w) == -1);
            }
        }

        // the window repeats: layer 24 starts the second cycle, so the local
        // indices continue after the first cycle's slice
        assert(this_layer_is_mine(24, 2, 1, w));
        assert(map_layer_to_local_id(24, 2, 1, w) == 8);
        assert(map_layer_to_local_id(31, 2, 1, w) == 15);
        assert(this_layer_is_mine(32, 2, 0, w));
        assert(map_layer_to_local_id(32, 2, 0, w) == 16);
        assert(map_layer_to_local_id(47, 2, 0, w) == 31);
        assert(map_layer_to_subgf_id(24, 1, 2, w) == 1);
        assert(map_layer_to_subgf_id(32, 0, 2, w) == 2);

        printf("  world 2 (-lw \"16,8\")        : ok\n");
    }

    //
    // world 3, -lw "8,8,8": rank1 -> 0..7, rank2 -> 8..15, rank0 -> 16..23
    //
    {
        WORLD_BUF(w, 8, 8, 8);

        for (uint32_t l = 0; l < 24; ++l) {
            const int owner = l < 8 ? 1 : (l < 16 ? 2 : 0);

            for (int r = 0; r < 3; ++r) {
                const bool mine = this_layer_is_mine(l, 3, r, w);

                assert(mine == (r == owner));
                if (!mine) {
                    assert(map_layer_to_local_id(l, 3, r, w) == -1);
                    assert(map_layer_to_subgf_id(l, r, 3, w) == -1);
                }
            }

            assert(map_layer_to_local_id(l, 3, owner, w) ==
                    (int32_t) (owner == 1 ? l : owner == 2 ? l - 8 : l - 16));
            assert(map_layer_to_subgf_id(l, owner, 3, w) == (owner == 0 ? 1 : 0));
        }

        printf("  world 3 (-lw \"8,8,8\")       : ok\n");
    }

    //
    // world 3, asymmetric -lw "4,12,8": rank1 -> 0..11, rank2 -> 12..19,
    // rank0 -> 20..23
    //
    {
        WORLD_BUF(w, 4, 12, 8);

        for (uint32_t l = 0; l < 24; ++l) {
            const int owner = l < 12 ? 1 : (l < 20 ? 2 : 0);

            assert(this_layer_is_mine(l, 3, owner, w));
            assert(!this_layer_is_mine(l, 3, (owner + 1) % 3, w));
            assert(!this_layer_is_mine(l, 3, (owner + 2) % 3, w));

            assert(map_layer_to_local_id(l, 3, owner, w) ==
                    (int32_t) (owner == 1 ? l : owner == 2 ? l - 12 : l - 20));
        }

        // second cycle for the master rank: 4 layers per cycle, offset 4
        assert(map_layer_to_local_id(24, 3, 1, w) == 12);
        assert(map_layer_to_local_id(44, 3, 0, w) == 4);

        printf("  world 3 (-lw \"4,12,8\")      : ok\n");
    }

    //
    // empty window (a worker started without -lw): nothing is owned.
    // regression for "-lw without --world" (index outside the KV cache).
    //
    {
        WORLD_BUF(w, 0, 0);

        for (uint32_t l = 0; l < 24; ++l) {
            assert(!this_layer_is_mine(l, 2, 0, w));
            assert(!this_layer_is_mine(l, 2, 1, w));
            assert(map_layer_to_local_id(l, 2, 0, w) == -1);
            assert(map_layer_to_local_id(l, 2, 1, w) == -1);
            assert(map_layer_to_subgf_id(l, 0, 2, w) == -1);
            assert(map_layer_to_subgf_id(l, 1, 2, w) == -1);
        }

        printf("  empty window                : ok\n");
    }

    printf("\ntest-layer-window: all checks passed\n");
    return 0;
}
