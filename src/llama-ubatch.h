#pragma once

#include "llama.h"

//
// very similar to llama_batch,
// but has more metadata about sequences
//

struct llama_ubatch {
    bool equal_seqs;

    uint32_t n_tokens; // total tokens (n_seq_tokens * n_seqs)
    uint32_t n_seq_tokens; // tokens per sequence
    uint32_t n_seqs;

    llama_token  *  token;    // [n_tokens]
    float        *  embd;     // [n_embd, n_tokens]
    float        *  backend_embd;  // [n_embd, n_tokens]
    float        *  out_embd; // [n_embd]
    llama_pos    *  pos;      // [n_tokens]
    int32_t      *  n_seq_id; // [n_seqs]
    llama_seq_id ** seq_id;   // [n_seqs]
    int8_t       *  output;   // [n_tokens]

    bool activate_input;
    bool activate_output;
};
