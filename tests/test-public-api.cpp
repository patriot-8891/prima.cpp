// Contract test for the public loader API on a tiny model.
//
// Path A - the upstream entry points:
//     llama_load_model_from_file -> llama_new_context_with_model -> decode
// Path B - the split shell entry points used by llama_init_from_gpt_params:
//     llama_model_alloc -> llama_model_load -> llm_load_tensors ->
//     llama_context_alloc -> llama_context_setup_backend -> decode
//
// Both paths must produce identical, finite logits; this pins the semantics
// restored in ee1a052 (upstream API on top of the split shells) and catches
// loader leaks (the model loader must be deleted after llm_load_tensors).
//
// Usage: test-public-api <model.gguf>  (no argument -> skipped, exit 0)
#include "llama.h"
#include "llama-model-loader.h" // complete llama_model_loader type for delete

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

struct result {
    llama_context * ctx  = nullptr;
    llama_model  * model = nullptr;
    float        * logits = nullptr;
    int            n_tok  = 0;
};

static bool decode_once(struct result & r) {
    const char * text = "Hi";
    llama_token tokens[8];
    r.n_tok = llama_tokenize(r.model, text, (int32_t) strlen(text),
                             tokens, 8, true, false);
    if (r.n_tok <= 0) {
        fprintf(stderr, "test-public-api: tokenize failed (%d)\n", r.n_tok);
        return false;
    }

    llama_batch batch = llama_batch_get_one(tokens, r.n_tok, 0, 0);
    if (llama_decode(r.ctx, batch) != 0) {
        fprintf(stderr, "test-public-api: llama_decode failed\n");
        return false;
    }

    r.logits = llama_get_logits_ith(r.ctx, r.n_tok - 1);
    if (!r.logits) {
        fprintf(stderr, "test-public-api: no logits\n");
        return false;
    }

    const int32_t n_vocab = llama_n_vocab(r.model);
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(r.logits[i])) {
            fprintf(stderr, "test-public-api: logits[%d] is not finite\n", i);
            return false;
        }
    }
    return true;
}

static bool run_path_a(const char * model_path, struct result & r) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    r.model = llama_load_model_from_file(model_path, mparams);
    if (!r.model) {
        fprintf(stderr, "test-public-api: path A - llama_load_model_from_file failed\n");
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx         = 64;
    cparams.n_threads     = 1;
    cparams.n_threads_batch = 1;
    r.ctx = llama_new_context_with_model(r.model, cparams);
    if (!r.ctx) {
        fprintf(stderr, "test-public-api: path A - llama_new_context_with_model failed\n");
        return false;
    }
    return decode_once(r);
}

static bool run_path_b(const char * model_path, struct result & r) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    r.model = llama_model_alloc(model_path, mparams);
    if (!r.model) {
        fprintf(stderr, "test-public-api: path B - llama_model_alloc failed\n");
        return false;
    }

    llama_model_loader * ml = llama_model_load(model_path, r.model, &mparams);
    if (!ml) {
        fprintf(stderr, "test-public-api: path B - llama_model_load failed\n");
        return false;
    }
    // world 1 owns every layer: set the window after llama_model_load (which
    // may reset the params), before llm_load_tensors distributes the weights
    mparams.n_layer_window[0] = llama_model_n_layers(r.model);
    if (llm_load_tensors(ml, r.model, mparams) < 0) {
        fprintf(stderr, "test-public-api: path B - llm_load_tensors failed\n");
        delete ml;
        return false;
    }
    // the loader moved its mmap mappings into the model and is not needed
    delete ml;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 64;
    cparams.n_threads       = 1;
    cparams.n_threads_batch = 1;
    // world 1 owns every layer: mirror llama_init_from_gpt_params_impl, which
    // fills the window before the context is allocated
    cparams.n_layer_window[0] = llama_model_n_layers(r.model);

    r.ctx = llama_context_alloc(r.model, cparams);
    if (!r.ctx) {
        fprintf(stderr, "test-public-api: path B - llama_context_alloc failed\n");
        return false;
    }
    llama_context_n_layer_window(r.ctx)[0] = cparams.n_layer_window[0];
    llama_update_context_with_rankworld(r.ctx, 0, 1, 0, 1);

    if (llama_context_setup_backend(r.model, cparams, r.ctx) == nullptr) {
        fprintf(stderr, "test-public-api: path B - llama_context_setup_backend failed\n");
        return false;
    }
    return decode_once(r);
}

static void free_result(struct result & r) {
    if (r.ctx)   llama_free(r.ctx);
    if (r.model) llama_free_model(r.model);
    r = {};
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        printf("test-public-api: no model given, skipped (pass a GGUF path)\n");
        return 0;
    }
    const char * model_path = argv[1];

    printf("test-public-api: public loader API contract on %s\n\n", model_path);

    struct result a;
    if (!run_path_a(model_path, a)) {
        free_result(a);
        return 1;
    }
    printf("  path A (upstream entry points)      : ok\n");

    struct result b;
    if (!run_path_b(model_path, b)) {
        free_result(b);
        free_result(a);
        return 1;
    }
    printf("  path B (split shells)               : ok\n");

    if (a.n_tok != b.n_tok) {
        fprintf(stderr, "test-public-api: tokenization mismatch (%d vs %d)\n", a.n_tok, b.n_tok);
        free_result(b); free_result(a);
        return 1;
    }
    const int32_t n_vocab = llama_n_vocab(a.model);
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float la = a.logits[i];
        const float lb = b.logits[i];
        const float scale = std::max({1.0f, std::fabs(la), std::fabs(lb)});
        if (std::fabs(la - lb) > 1e-5f * scale) {
            fprintf(stderr, "test-public-api: logits differ at %d: %g vs %g\n", i, la, lb);
            free_result(b); free_result(a);
            return 1;
        }
    }
    printf("  path A vs B logits (n_vocab = %d)   : ok\n", n_vocab);

    free_result(b);
    free_result(a);
    printf("test-public-api: done\n");
    return 0;
}
