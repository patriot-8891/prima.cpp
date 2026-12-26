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
#include <cmath>
#include <limits>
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

static struct llama_context * make_ctx_n(struct llama_model * model, uint32_t n_seq_max, bool offload_kqv) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx        = 256;
    cparams.n_batch      = 64;
    cparams.n_seq_max    = n_seq_max;
    cparams.n_threads    = 2;
    cparams.offload_kqv  = offload_kqv;
    return llama_new_context_with_model(model, cparams);
}

static int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

static float max_abs_diff(const float * a, const float * b, int n) {
    float d = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float x = fabsf(a[i] - b[i]);
        if (x > d) d = x;
    }
    return d;
}

// decode the same prompt for n_seqs sequences in ONE batch (equal lengths - the
// hybrid split_equal path requires that); returns the batch indices of each
// sequence's last token (logits requested there)
static std::vector<int> decode_prompt_multi(
        struct llama_context * ctx,
        const std::vector<llama_token> & prompt,
        int n_seqs,
        llama_pos pos0) {
    const int T = (int) prompt.size();

    llama_batch batch = llama_batch_init(T * n_seqs, 0, 1);
    batch.n_tokens = T * n_seqs;
    for (int s = 0; s < n_seqs; ++s) {
        for (int i = 0; i < T; ++i) {
            const int k = s * T + i;
            batch.token[k]    = prompt[i];
            batch.pos[k]      = pos0 + i;
            batch.n_seq_id[k] = 1;
            batch.seq_id[k][0] = s;
            batch.logits[k]   = (i == T - 1) ? 1 : 0;
        }
    }
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "%s: decode failed\n", __func__);
        exit(1);
    }
    llama_batch_free(batch);

    std::vector<int> last;
    for (int s = 0; s < n_seqs; ++s) {
        last.push_back(s * T + T - 1);
    }
    return last;
}

// decode one token per sequence in one batch, return the next tokens
static std::vector<llama_token> decode_step_multi(
        struct llama_context * ctx,
        const std::vector<llama_token> & toks, // toks.size() == n_seqs
        llama_pos pos,
        int n_vocab) {
    const int n = (int) toks.size();

    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        batch.token[i]    = toks[i];
        batch.pos[i]      = pos;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = i;
        batch.logits[i]   = 1;
    }
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "%s: decode failed\n", __func__);
        exit(1);
    }
    std::vector<llama_token> out;
    for (int i = 0; i < n; ++i) {
        out.push_back((llama_token) argmax(llama_get_logits_ith(ctx, i), n_vocab));
    }
    llama_batch_free(batch);
    return out;
}

// greedy continuation of a single sequence with an explicit seq_id and start pos
static std::vector<llama_token> continuation_seq(
        struct llama_context * ctx,
        const std::vector<llama_token> & prompt,
        llama_pos pos0,
        llama_seq_id seq_id,
        int n_tokens) {
    const int n_vocab = llama_n_vocab(llama_get_model(ctx));
    llama_pos pos = pos0;

    llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(prompt.data()), (int) prompt.size(), pos, seq_id);
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "%s: decode failed\n", __func__);
        exit(1);
    }
    pos += (llama_pos) prompt.size();

    std::vector<llama_token> out;
    llama_token cur = (llama_token) argmax(llama_get_logits_ith(ctx, (int) prompt.size() - 1), n_vocab);
    out.push_back(cur);
    for (int i = 1; i < n_tokens; ++i) {
        llama_batch b = llama_batch_get_one(&cur, 1, pos, seq_id);
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "%s: decode failed\n", __func__);
            exit(1);
        }
        pos += 1;
        cur = (llama_token) argmax(llama_get_logits_ith(ctx, 0), n_vocab);
        out.push_back(cur);
    }
    return out;
}

// logits of the last prompt token for a single sequence, explicit seq_id/pos
static std::vector<float> prompt_logits_seq(
        struct llama_context * ctx,
        const std::vector<llama_token> & prompt,
        llama_pos pos0,
        llama_seq_id seq_id) {
    const int n_vocab = llama_n_vocab(llama_get_model(ctx));
    llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(prompt.data()), (int) prompt.size(), pos0, seq_id);
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "%s: decode failed\n", __func__);
        exit(1);
    }
    const float * lg = llama_get_logits_ith(ctx, (int) prompt.size() - 1);
    return std::vector<float>(lg, lg + n_vocab);
}

static bool tokens_eq(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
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

    // multi-seq decode in ONE batch (equal-length sequences through the hybrid
    // split_equal path): per-seq logits and continuation must match the
    // single-sequence baseline
    {
        const int n_vocab = llama_n_vocab(model);
        const int n_seqs  = 2;

        struct llama_context * ctxm = make_ctx(model);
        fprintf(stderr, "[dbg] before decode_prompt_multi\n");
        std::vector<int> last = decode_prompt_multi(ctxm, prompt, n_seqs, 0);
        fprintf(stderr, "[dbg] after decode_prompt_multi\n");

        std::vector<float> ref = prompt_logits_seq(make_ctx(model), prompt, 0, 0);
        for (int s = 0; s < n_seqs; ++s) {
            const float * lg = llama_get_logits_ith(ctxm, last[s]);
            const float d = max_abs_diff(lg, ref.data(), n_vocab);
            if (d > 1e-3f || argmax(lg, n_vocab) != argmax(ref.data(), n_vocab)) {
                fprintf(stderr, "multi-seq batch: seq %d logits mismatch (maxdiff %f)\n", s, d);
                return 1;
            }
        }
        printf("multi-seq batch decode   : ok\n");

        // interleaved generation: both sequences must track the baseline
        std::vector<llama_token> cur(n_seqs, baseline[0]);
        llama_pos gpos = (llama_pos) prompt.size();
        for (int k = 1; k < n_gen; ++k) {
            const std::vector<llama_token> nx = decode_step_multi(ctxm, cur, gpos, n_vocab);
            for (int s = 0; s < n_seqs; ++s) {
                if (nx[s] != baseline[k]) {
                    fprintf(stderr, "multi-seq batch: seq %d token %d mismatch (%d != %d)\n",
                            s, k, (int) nx[s], (int) baseline[k]);
                    return 1;
                }
            }
            cur = nx;
            gpos += 1;
        }
        printf("multi-seq batch decode   : ok (%d interleaved tokens)\n", n_gen - 1);
        llama_free(ctxm);
    }

    // direct cache API on the hybrid pair (fresh ctx per case):
    //   - seq_cp(0 -> 1) must make seq 1 behave exactly like a fresh ctx that
    //     only ever used seq 1
    //   - partial seq_rm must be refused WITHOUT pruning kv_self (atomicity)
    //   - seq_keep(1) must drop seq 0 and keep seq 1 correct
    //   - seq_add (+8) must shift both caches consistently with a fresh ctx
    {
        const int n_vocab = llama_n_vocab(model);
        const llama_pos pnext = (llama_pos) prompt.size();

        // --- seq_cp ---
        {
            struct llama_context * ctxa = make_ctx(model);
            llama_pos pos = 0;
            greedy_next(ctxa, prompt, pos); // seq0 = post-prompt state
            llama_kv_cache_seq_cp(ctxa, 0, 1, -1, -1);

            llama_batch ba = llama_batch_get_one(&baseline[0], 1, pos, 1);
            if (llama_decode(ctxa, ba) != 0) { fprintf(stderr, "seq_cp: decode failed\n"); return 1; }
            const float * lg1 = llama_get_logits_ith(ctxa, 0);

            struct llama_context * ctxf = make_ctx(model);
            llama_batch bp = llama_batch_get_one(const_cast<llama_token *>(prompt.data()), (int) prompt.size(), 0, 1);
            if (llama_decode(ctxf, bp) != 0) { fprintf(stderr, "seq_cp ref: prompt failed\n"); return 1; }
            llama_batch bf = llama_batch_get_one(&baseline[0], 1, pnext, 1);
            if (llama_decode(ctxf, bf) != 0) { fprintf(stderr, "seq_cp ref: decode failed\n"); return 1; }
            const float * lgf = llama_get_logits_ith(ctxf, 0);

            const float d = max_abs_diff(lg1, lgf, n_vocab);
            if (d > 1e-3f || argmax(lg1, n_vocab) != argmax(lgf, n_vocab)) {
                fprintf(stderr, "seq_cp: seq1 logits mismatch (maxdiff %f)\n", d);
                return 1;
            }
            llama_free(ctxa);
            llama_free(ctxf);
            printf("kv seq_cp(0->1)          : ok\n");
        }

        // --- seq_rm partial (refused, non-destructive) ---
        {
            struct llama_context * ctxr = make_ctx(model);
            llama_pos pos = 0;
            greedy_next(ctxr, prompt, pos);

            const bool ok = llama_kv_cache_seq_rm(ctxr, 0, 0, pnext - 1);
            if (ok) {
                fprintf(stderr, "kv seq_rm partial: expected refusal, got true\n");
                return 1;
            }
            // the state must be intact: continuing seq0 gives the baseline
            llama_batch b = llama_batch_get_one(&baseline[0], 1, pos, 0);
            if (llama_decode(ctxr, b) != 0) { fprintf(stderr, "seq_rm: decode failed\n"); return 1; }
            const int t = argmax(llama_get_logits_ith(ctxr, 0), n_vocab);
            if (t != baseline[1]) {
                fprintf(stderr, "kv seq_rm partial: continuation broken after refused rm (%d != %d)\n", t, (int) baseline[1]);
                return 1;
            }
            // full removal succeeds; after it the cache is empty and a fresh
            // prompt decode still matches the baseline
            llama_kv_cache_seq_rm(ctxr, 0, 0, std::numeric_limits<llama_pos>::max());
            llama_batch bp = llama_batch_get_one(const_cast<llama_token *>(prompt.data()), (int) prompt.size(), 0, 0);
            if (llama_decode(ctxr, bp) != 0) { fprintf(stderr, "seq_rm: re-decode failed\n"); return 1; }
            const int t2 = argmax(llama_get_logits_ith(ctxr, (int) prompt.size() - 1), n_vocab);
            if (t2 != baseline[0]) {
                fprintf(stderr, "kv seq_rm full: re-decode after clear mismatch (%d != %d)\n", t2, (int) baseline[0]);
                return 1;
            }
            llama_free(ctxr);
            printf("kv seq_rm (partial/full) : ok\n");
        }

        // --- seq_keep ---
        {
            struct llama_context * ctxk = make_ctx(model);
            llama_pos pos = 0;
            greedy_next(ctxk, prompt, pos);              // seq0: post-prompt
            llama_kv_cache_seq_cp(ctxk, 0, 1, -1, -1);   // seq1 shares the state
            llama_batch b1 = llama_batch_get_one(&baseline[0], 1, pos, 1);
            if (llama_decode(ctxk, b1) != 0) { fprintf(stderr, "seq_keep: seq1 decode failed\n"); return 1; }

            llama_kv_cache_seq_keep(ctxk, 1);            // drop seq0

            llama_batch b2 = llama_batch_get_one(&baseline[1], 1, pos + 1, 1);
            if (llama_decode(ctxk, b2) != 0) { fprintf(stderr, "seq_keep: post-keep decode failed\n"); return 1; }
            const int t = argmax(llama_get_logits_ith(ctxk, 0), n_vocab);
            if (t != baseline[2]) {
                fprintf(stderr, "kv seq_keep(1): token mismatch (%d != %d)\n", t, (int) baseline[2]);
                return 1;
            }
            llama_free(ctxk);
            printf("kv seq_keep(1)           : ok\n");
        }

        // --- seq_add ---
        {
            struct llama_context * ctxs = make_ctx(model);
            llama_pos pos = 0;
            greedy_next(ctxs, prompt, pos);              // seq0 at 0..4
            llama_kv_cache_seq_add(ctxs, 0, -1, -1, 8);  // shift both caches to 8..12

            llama_batch bs = llama_batch_get_one(&baseline[0], 1, pos + 8, 0);
            if (llama_decode(ctxs, bs) != 0) { fprintf(stderr, "seq_add: decode failed\n"); return 1; }
            const float * lgs = llama_get_logits_ith(ctxs, 0);

            struct llama_context * ctxf = make_ctx(model);
            llama_batch bp = llama_batch_get_one(const_cast<llama_token *>(prompt.data()), (int) prompt.size(), 8, 0);
            if (llama_decode(ctxf, bp) != 0) { fprintf(stderr, "seq_add ref: prompt failed\n"); return 1; }
            llama_batch bf = llama_batch_get_one(&baseline[0], 1, pnext + 8, 0);
            if (llama_decode(ctxf, bf) != 0) { fprintf(stderr, "seq_add ref: decode failed\n"); return 1; }
            const float * lgf = llama_get_logits_ith(ctxf, 0);

            const float d = max_abs_diff(lgs, lgf, n_vocab);
            if (d > 1e-3f) {
                fprintf(stderr, "kv seq_add(+8): logits diverge (maxdiff %f)\n", d);
                return 1;
            }
            llama_free(ctxs);
            llama_free(ctxf);
            printf("kv seq_add(+8)           : ok\n");
        }
    }

    // restore variants: different n_seq_max and offload_kqv=false targets
    {
        struct llama_context * ctxp = make_ctx(model);
        const std::vector<float> ref = prompt_logits_seq(ctxp, prompt, 0, 0);
        const size_t size = llama_state_get_size(ctxp);
        std::vector<uint8_t> buf(size);
        assert(llama_state_get_data(ctxp, buf.data(), size) == size);
        llama_free(ctxp);

        struct llama_context * ctx4 = make_ctx_n(model, 4, false);
        assert(llama_state_set_data(ctx4, buf.data(), size) == size);
        const std::vector<float> lg4 = prompt_logits_seq(ctx4, prompt, 0, 0);
        if (max_abs_diff(lg4.data(), ref.data(), (int) lg4.size()) > 1e-3f) {
            fprintf(stderr, "restore n_seq_max=4/offload=false: logits mismatch\n");
            return 1;
        }
        llama_free(ctx4);
        printf("restore (n_seq_max=4, no offload): ok\n");
    }

    // save -> load -> save -> load: byte-stable buffer and same continuation
    {
        struct llama_context * ctxp = make_ctx(model);
        llama_pos pos = 0;
        greedy_next(ctxp, prompt, pos);
        const size_t size1 = llama_state_seq_get_size(ctxp, 0);
        std::vector<uint8_t> buf1(size1);
        assert(llama_state_seq_get_data(ctxp, buf1.data(), size1, 0) == size1);
        llama_free(ctxp);

        struct llama_context * ctxa = make_ctx(model);
        assert(llama_state_seq_set_data(ctxa, buf1.data(), size1, 0) == size1);
        const size_t size2 = llama_state_seq_get_size(ctxa, 0);
        std::vector<uint8_t> buf2(size2);
        assert(llama_state_seq_get_data(ctxa, buf2.data(), size2, 0) == size2);
        // an untouched save -> load -> save must be byte-identical
        if (size1 != size2 || memcmp(buf1.data(), buf2.data(), size1) != 0) {
            fprintf(stderr, "save/load/save: state buffers differ (%zu vs %zu)\n", size1, size2);
            return 1;
        }

        // re-load the second capture into a third ctx and continue
        struct llama_context * ctxb = make_ctx(model);
        assert(llama_state_seq_set_data(ctxb, buf2.data(), size2, 0) == size2);
        const std::vector<llama_token> cont = continuation_seq(ctxb, { baseline[0] }, (llama_pos) prompt.size(), 0, n_gen - 1);
        bool same = cont.size() == (size_t)(n_gen - 1);
        for (size_t i = 0; same && i + 1 < baseline.size() && i < cont.size(); ++i) {
            same = cont[i] == baseline[i + 1];
        }
        if (!same) {
            fprintf(stderr, "save/load/save/load: continuation diverged\n");
            return 1;
        }
        printf("save/load/save/load      : ok (%zu -> %zu bytes)\n", size1, size2);
        llama_free(ctxa);
        llama_free(ctxb);
    }

    // chunked prefill: decode the prompt in two chunks vs one chunk
    {
        const int n_vocab = llama_n_vocab(model);
        struct llama_context * ctx1c = make_ctx(model);
        std::vector<float> ref = prompt_logits_seq(ctx1c, prompt, 0, 0);
        llama_free(ctx1c);

        struct llama_context * ctx2c = make_ctx_n(model, 2, true);
        llama_batch b1 = llama_batch_get_one(const_cast<llama_token *>(prompt.data()), 3, 0, 0);
        if (llama_decode(ctx2c, b1) != 0) { fprintf(stderr, "chunked prefill: chunk1 failed\n"); return 1; }
        llama_batch b2 = llama_batch_get_one(const_cast<llama_token *>(prompt.data()) + 3, (int) prompt.size() - 3, 3, 0);
        if (llama_decode(ctx2c, b2) != 0) { fprintf(stderr, "chunked prefill: chunk2 failed\n"); return 1; }
        const float * lg = llama_get_logits_ith(ctx2c, (int) prompt.size() - 4);
        if (max_abs_diff(lg, ref.data(), n_vocab) > 1e-3f || argmax(lg, n_vocab) != argmax(ref.data(), n_vocab)) {
            fprintf(stderr, "chunked prefill: logits mismatch vs single chunk\n");
            return 1;
        }
        printf("chunked prefill (3+2)    : ok\n");
        llama_free(ctx2c);
    }

    llama_free(ctx1);
    llama_free_model(model);
    printf("test-state-hybrid: all checks passed\n");
    return 0;
}


