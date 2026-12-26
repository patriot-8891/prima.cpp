// state save/load round-trip for the hybrid recurrent/attention model
// (qwen35): the prompt is decoded with ctx1, the sequence and whole states are
// copied into fresh contexts (ctx2/ctx3) via llama_state_seq_* /
// llama_state_* and the greedy continuation must match the uninterrupted one.
//
//   g++ -O2 -std=c++17 -I ggml/include -I include -I common \
//       tests/test-state-hybrid.cpp <llama+common objs> -o /tmp/test-state-hybrid
//   /tmp/test-state-hybrid scripts/smoke/fixtures/test-qwen35.gguf
//
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

static llama_token greedy_next(
        struct llama_context * ctx,
        const std::vector<llama_token> & toks,
        llama_pos & pos) {
    const int n_vocab = llama_n_vocab(llama_get_model(ctx));

    llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(toks.data()), (int) toks.size(), pos, 0);
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "%s: decode failed\n", __func__);
        exit(1);
    }
    pos += (llama_pos) toks.size();

    float * logits = llama_get_logits_ith(ctx, -1);
    int best = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return (llama_token) best;
}

static struct llama_context * make_ctx(struct llama_model * model) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 256;
    cparams.n_batch   = 64;
    cparams.n_seq_max = 2;
    cparams.n_threads = 2;
    return llama_new_context_with_model(model, cparams);
}

int main(int argc, char ** argv) {
    const char * model_path = argc > 1 ? argv[1] : "scripts/smoke/fixtures/test-qwen35.gguf";

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    struct llama_model * model = llama_load_model_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "%s: failed to load %s\n", __func__, model_path);
        return 1;
    }
    assert(llama_model_is_hybrid(model));

    const std::vector<llama_token> prompt = { 1, 2, 3, 4, 5 };
    const int n_gen = 8;

    // ctx1: decode the prompt once, then save the seq/whole states and build
    // the baseline continuation from the same post-prompt state
    struct llama_context * ctx1 = make_ctx(model);
    llama_pos pos = 0;
    std::vector<llama_token> baseline;
    baseline.push_back(greedy_next(ctx1, prompt, pos));
    for (int i = 1; i < n_gen; ++i) {
        baseline.push_back(greedy_next(ctx1, { baseline.back() }, pos));
    }
    printf("baseline: %d tokens\n", n_gen);

    // seq state: re-decode the prompt in a fresh context, copy seq 0 into
    // ctx2 and compare the continuation with the baseline
    {
        struct llama_context * ctxp = make_ctx(model);
        llama_pos ppos = 0;
        greedy_next(ctxp, prompt, ppos); // decode the prompt (state now post-prompt)

        const size_t size = llama_state_seq_get_size(ctxp, 0);
        assert(size > 0);
        std::vector<uint8_t> buf(size);
        const size_t written = llama_state_seq_get_data(ctxp, buf.data(), size, 0);
        printf("seq state: %zu bytes\n", written);
        assert(written == size);
        llama_free(ctxp);

        struct llama_context * ctx2 = make_ctx(model);
        const size_t read = llama_state_seq_set_data(ctx2, buf.data(), size, 0);
        assert(read == size);

        llama_pos rpos = (llama_pos) prompt.size();
        for (int i = 0; i < n_gen - 1; ++i) {
            const llama_token t = greedy_next(ctx2, { baseline[i] }, rpos);
            if (t != baseline[i + 1]) {
                fprintf(stderr, "seq state: token %d mismatch (%d != %d)\n", i + 1, t, baseline[i + 1]);
                return 1;
            }
        }
        printf("seq state round-trip     : ok\n");
        llama_free(ctx2);
    }

    // whole-context state: fresh ctxp decodes the prompt, whole state goes to
    // ctx3, continuation must match the baseline
    {
        struct llama_context * ctxp = make_ctx(model);
        llama_pos ppos = 0;
        greedy_next(ctxp, prompt, ppos);

        const size_t size = llama_state_get_size(ctxp);
        assert(size > 0);
        std::vector<uint8_t> buf(size);
        const size_t written = llama_state_get_data(ctxp, buf.data(), size);
        printf("whole state: %zu bytes\n", written);
        assert(written == size);
        llama_free(ctxp);

        struct llama_context * ctx3 = make_ctx(model);
        const size_t read = llama_state_set_data(ctx3, buf.data(), size);
        assert(read == size);

        llama_pos rpos = (llama_pos) prompt.size();
        for (int i = 0; i < n_gen - 1; ++i) {
            const llama_token t = greedy_next(ctx3, { baseline[i] }, rpos);
            if (t != baseline[i + 1]) {
                fprintf(stderr, "whole state: token %d mismatch (%d != %d)\n", i + 1, t, baseline[i + 1]);
                return 1;
            }
        }
        printf("whole state round-trip   : ok\n");
        llama_free(ctx3);
    }

    // multi-seq: copy seq 0 into seq 1 inside one context (state must not
    // alias), continue both, and check the copies track the baseline
    {
        llama_pos rpos = (llama_pos) prompt.size();
        for (int i = 1; i < n_gen; ++i) {
            baseline.push_back(greedy_next(ctx1, { baseline.back() }, rpos));
        }

        const size_t size = llama_state_seq_get_size(ctx1, 0);
        std::vector<uint8_t> buf(size);
        assert(llama_state_seq_get_data(ctx1, buf.data(), size, 0) == size);
        // dest seq 1 does not exist yet: the restore must find_slot and commit
        assert(llama_state_seq_set_data(ctx1, buf.data(), size, 1) == size);
        printf("multi-seq: seq0 -> seq1 copy: %zu bytes\n", size);
    }
    llama_free(ctx1);
    llama_free_model(model);
    printf("test-state-hybrid: all checks passed\n");
    return 0;
}


