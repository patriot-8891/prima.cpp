// unit tests for the new ggml ops: softplus, fill, set_rows, rope_multi, gated_delta_net_ext
// build+run via scripts/smoke/newops.sh (also wired into scripts/smoke/all.sh)
#include "ggml.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int n_fail = 0;

#define CHECK(cond, name) do { \
    if (cond) { printf("PASS: %s\n", name); } \
    else { printf("FAIL: %s\n", name); n_fail++; } \
} while (0)

static struct ggml_cgraph * build(struct ggml_context * ctx, struct ggml_tensor * t) {
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t);
    return gf;
}

static float softplus_ref(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

int main(void) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ 256*1024*1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ false,
    };
    struct ggml_context * ctx = ggml_init(ip);

    // ---- softplus ----
    {
        struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 7);
        float av[7] = {-3.0f, -0.5f, 0.0f, 0.5f, 1.0f, 5.0f, 25.0f};
        memcpy(a->data, av, sizeof(av));
        struct ggml_tensor * o = ggml_softplus(ctx, a);
        ggml_graph_compute_with_ctx(ctx, build(ctx, o), 1);
        const float * r = (const float *) o->data;
        int ok = 1;
        for (int i = 0; i < 7; ++i) {
            if (fabsf(r[i] - softplus_ref(av[i])) > 1e-5f) ok = 0;
        }
        CHECK(ok, "softplus");
    }

    // ---- softplus inplace ----
    {
        struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 5);
        float av[5] = {-2.0f, 0.0f, 1.0f, 3.0f, 30.0f};
        memcpy(a->data, av, sizeof(av));
        struct ggml_tensor * o = ggml_softplus_inplace(ctx, a);
        ggml_graph_compute_with_ctx(ctx, build(ctx, o), 1);
        const float * r = (const float *) o->data;
        int ok = (o->data == a->data);
        for (int i = 0; i < 5; ++i) ok = ok && (fabsf(r[i] - softplus_ref(av[i])) < 1e-5f);
        CHECK(ok, "softplus inplace");
    }

    // ---- fill ----
    {
        struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 4);
        struct ggml_tensor * o = ggml_fill(ctx, a, -INFINITY);
        ggml_graph_compute_with_ctx(ctx, build(ctx, o), 1);
        const float * r = (const float *) o->data;
        int ok = 1;
        for (int i = 0; i < 12; ++i) ok = ok && (r[i] == -INFINITY);
        CHECK(ok, "fill");
    }

    // ---- fill 3D (logits-masking shape) ----
    {
        struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 3, 4);
        float * ad = (float *) a->data;
        for (int i = 0; i < 24; ++i) ad[i] = (float) i;
        struct ggml_tensor * o = ggml_fill_inplace(ctx, a, 0.0f);
        ggml_graph_compute_with_ctx(ctx, build(ctx, o), 1);
        int ok = (o->data == a->data);
        for (int i = 0; i < 24; ++i) ok = ok && (ad[i] == 0.0f);
        CHECK(ok, "fill 3D inplace");
    }

    // ---- set_rows ----
    {
        struct ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 4);
        float init[12];
        for (int i = 0; i < 12; ++i) init[i] = -1.0f;
        memcpy(dst->data, init, sizeof(init));
        struct ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 2);
        float vals[6] = {10, 11, 12, 20, 21, 22};
        memcpy(src->data, vals, sizeof(vals));
        struct ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
        int32_t rows[2] = {1, 3};
        memcpy(idx->data, rows, sizeof(rows));
        struct ggml_tensor * o = ggml_set_rows(ctx, dst, src, idx);
        ggml_graph_compute_with_ctx(ctx, build(ctx, o), 1);
        const float * r = (const float *) o->data;
        // upstream semantics: row = idx[i1] (dim0 of src1 = src0 row index)
        int ok = r[0]==-1 && r[1]==-1 && r[2]==-1 && r[3]==10 && r[4]==11 && r[5]==12
              && r[6]==-1 && r[7]==-1 && r[8]==-1 && r[9]==20 && r[10]==21 && r[11]==22;
        CHECK(ok, "set_rows");
    }

    // ---- set_rows 3D (the qwen35 d2t case: a=[n_vocab,1,n_out], b=[1,n_draft,n_out], c=[n_draft,1,1]) ----
    // upstream semantics: dst[0..nc, c[i1], i2] = src[0..nc, i1, i2]  (nc = b->ne[0] = 1)
    {
        const int64_t V = 6, ND = 3, NO = 4;
        struct ggml_tensor * dst0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, V, NO);
        struct ggml_tensor * dst = ggml_fill(ctx, dst0, -INFINITY); // exactly like qwen35 logits prep
        float * dd = (float *) dst->data;
        struct ggml_tensor * src = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, ND, NO);
        float * sd = (float *) src->data;
        for (int i = 0; i < ND*NO; ++i) sd[i] = 100.0f + (float) i;
        struct ggml_tensor * idx = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, ND, 1, 1);
        int32_t rows[3] = {2, 0, 5};
        memcpy(idx->data, rows, sizeof(rows));
        struct ggml_tensor * o = ggml_set_rows(ctx, dst, src, idx);
        ggml_graph_compute_with_ctx(ctx, build(ctx, o), 2);
        int ok = 1; // fill is out-of-place (dup): dd lives in the fill result buffer
        bool touched[V];
        for (int r = 0; r < V; ++r) touched[r] = false;
        for (int i1 = 0; i1 < ND; ++i1) {
            touched[rows[i1]] = true;
            for (int i2 = 0; i2 < NO; ++i2) ok = ok && (dd[i2*V + rows[i1]] == sd[i2*ND + i1]);
        }
        for (int r = 0; r < V; ++r) {
            if (touched[r]) continue;
            for (int i2 = 0; i2 < NO; ++i2) ok = ok && (dd[i2*V + r] == -INFINITY);
        }
        if (!ok) {
            for (int i2 = 0; i2 < NO; ++i2) {
                printf("  i2=%d dst_col:", (int)i2);
                for (int r = 0; r < V; ++r) printf(" %+.1f", dd[i2*V + r]);
                printf("\n");
            }
        }
        CHECK(ok, "set_rows 3D broadcast (d2t)");
    }

    // ---- set_rows into an F16 destination (KV-cache store path) ----
    {
        const int64_t NC = 3, ROWS = 5, NT = 2;
        struct ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, NC, ROWS);
        ggml_fp16_t * dd = (ggml_fp16_t *) dst->data;
        for (int i = 0; i < NC*ROWS; ++i) dd[i] = ggml_fp32_to_fp16(0.0f);
        struct ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NC, NT);
        float sv[6] = {1.5f, -2.25f, 3.0f, 10.5f, 11.5f, 12.5f};
        memcpy(src->data, sv, sizeof(sv));
        struct ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, NT);
        int32_t rows[2] = {1, 4};
        memcpy(idx->data, rows, sizeof(rows));
        struct ggml_tensor * o = ggml_set_rows(ctx, dst, src, idx);
        ggml_graph_compute_with_ctx(ctx, build(ctx, o), 1);
        int ok = 1;
        for (int t = 0; t < NT; ++t) {
            for (int c = 0; c < (int)NC; ++c) {
                const float got = ggml_fp16_to_fp32(dd[rows[t]*NC + c]);
                const float exp = sv[t*NC + c];
                if (fabsf(got - exp) > 1e-3f) {
                    printf("  f16 set_rows: row %d col %d got %f want %f\n", (int) rows[t], c, got, exp);
                    ok = 0;
                }
            }
        }
        // untouched rows stay zero
        for (int r = 0; r < (int)ROWS; ++r) {
            if (r == rows[0] || r == rows[1]) continue;
            for (int c = 0; c < (int)NC; ++c) ok = ok && (ggml_fp16_to_fp32(dd[r*NC + c]) == 0.0f);
        }
        CHECK(ok, "set_rows into F16 dst (kv store)");
    }

    // ---- set_rows flat [1, total] rows = the transposed V-cache store (upstream cpy_v trick) ----
    {
        // cache: 2 embd rows x 4 cells, laid out [e][cell]; write token t=0 at cell 1 and
        // token t=1 at cell 3 for each embd row -> per-element flat indices
        const int64_t CELLS = 4, EMBD = 2, NT = 2;
        struct ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, CELLS, EMBD);
        ggml_fp16_t * cd = (ggml_fp16_t *) cache->data;
        for (int i = 0; i < CELLS*EMBD; ++i) cd[i] = ggml_fp32_to_fp16(-1.0f);

        struct ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NT, EMBD); // [token, embd]
        float vv[4] = {10.0f, 30.0f, 11.0f, 31.0f}; // (t0,e0),(t1,e0),(t0,e1),(t1,e1)
        memcpy(v->data, vv, sizeof(vv));

        // flat dst = [1, CELLS*EMBD]; row i1 maps to flat index e*CELLS + cell(t(i1))
        struct ggml_tensor * v_flat = ggml_reshape_2d(ctx, v, 1, NT*EMBD);
        struct ggml_tensor * c_flat = ggml_reshape_2d(ctx, cache, 1, CELLS*EMBD);
        struct ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, NT*EMBD);
        int32_t flat[4] = { 0*CELLS + 1, 0*CELLS + 3, 1*CELLS + 1, 1*CELLS + 3 }; // e0t0,e0t1,e1t0,e1t1
        memcpy(idx->data, flat, sizeof(flat));

        struct ggml_tensor * o = ggml_set_rows(ctx, c_flat, v_flat, idx);
        ggml_graph_compute_with_ctx(ctx, build(ctx, o), 1);

        int ok = 1;
        for (int i1 = 0; i1 < NT*EMBD; ++i1) {
            const float got = ggml_fp16_to_fp32(cd[flat[i1]]);
            const float exp = ((const float *) v->data)[i1];
            if (fabsf(got - exp) > 1e-3f) {
                printf("  flat set_rows: i1=%d got %f want %f\n", i1, got, exp);
                ok = 0;
            }
        }
        // cells not targeted remain -1
        ok = ok && ggml_fp16_to_fp32(cd[0]) == -1.0f && ggml_fp16_to_fp32(cd[2]) == -1.0f;
        CHECK(ok, "set_rows flat [1,total] (transposed V store)");
    }

    // ---- rope_multi: all 4 section position ids equal + single section covering the head == rope_ext ----
    {
        const int64_t D = 8, H = 2, T = 3;
        struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
        float * ad = (float *) a->data;
        for (int i = 0; i < D*H*T; ++i) ad[i] = (float)(i % 17) * 0.25f - 1.0f;

        int32_t pos1[T], pos4[4*T];
        for (int t = 0; t < T; ++t) {
            pos1[t] = 7 + 13*t;
            for (int s = 0; s < 4; ++s) pos4[s*T + t] = pos1[t];
        }
        struct ggml_tensor * p1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        memcpy(p1->data, pos1, sizeof(pos1));
        struct ggml_tensor * p4 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*T);
        memcpy(p4->data, pos4, sizeof(pos4));

        int sections[4] = {(int)D, 0, 0, 0};
        struct ggml_tensor * m = ggml_rope_multi(ctx, a, p4, NULL, (int)D, sections, GGML_ROPE_TYPE_MROPE, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        struct ggml_tensor * e = ggml_rope_ext(ctx, a, p1, NULL, (int)D, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, m);
        ggml_build_forward_expand(gf, e);
        ggml_graph_compute_with_ctx(ctx, gf, 1);

        const float * rm = (const float *) m->data;
        const float * re = (const float *) e->data;
        int ok = 1;
        for (int i = 0; i < D*H*T; ++i) ok = ok && (fabsf(rm[i] - re[i]) < 1e-4f);
        CHECK(ok, "rope_multi (single-section == rope_ext)");
    }

    // ---- rope_multi: qwen35-like sections {11,11,10,0} vs naive neox-with-sections reference ----
    {
        const int64_t D = 64, H = 2, T = 3;
        int secs[4] = {11, 11, 10, 0};
        struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
        float * ad = (float *) a->data;
        for (int i = 0; i < D*H*T; ++i) ad[i] = sinf((float) i) * 0.7f;

        int32_t pos4[4*T];
        for (int t = 0; t < T; ++t) for (int s = 0; s < 4; ++s) pos4[s*T + t] = 3*t + s + 1;
        struct ggml_tensor * p4 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*T);
        memcpy(p4->data, pos4, sizeof(pos4));

        struct ggml_tensor * m = ggml_rope_multi(ctx, a, p4, NULL, (int)D, secs, GGML_ROPE_TYPE_MROPE, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_graph_compute_with_ctx(ctx, build(ctx, m), 1);

        // naive reference: neox pairing (i, i+D/2); pair index p = i/2 in [0, D/2);
        // position for p: sect 0 if p < secs[0], 1 if < secs[0]+secs[1], 2 if < sum of first three, else 0
        const float theta_scale = 1.0f / 10000.0f;
        int ok = 1;
        for (int h = 0; h < H; ++h) for (int t = 0; t < T; ++t) {
            for (int p = 0; p < (int)D/2; ++p) {
                int sect = 0;
                if (p >= secs[0] + secs[1] + secs[2]) sect = 0;
                else if (p >= secs[0] + secs[1]) sect = 2;
                else if (p >= secs[0]) sect = 1;
                const float pos = (float) pos4[sect*T + t];
                const float theta = pos * powf(10000.0f, -2.0f * (float) p / (float) D);
                const float c = cosf(theta), s = sinf(theta);
                const float * base = ((const float *) m->data) + t*D*H + h*D; // ggml layout: d + D*h + D*H*t
                const float x0 = ad[t*D*H + h*D + p];
                const float x1 = ad[t*D*H + h*D + p + (int)D/2];
                const float y0 = x0*c - x1*s;
                const float y1 = x0*s + x1*c;
                ok = ok && fabsf(base[p] - y0) < 1e-3f
                       && fabsf(base[p + (int)D/2] - y1) < 1e-3f;
                if (fabsf(base[p] - y0) > 1e-3f ||
                    fabsf(base[p + (int)D/2] - y1) > 1e-3f) {
                    printf("  MISMATCH h=%d t=%d p=%d sect=%d got (%+.5f, %+.5f) naive (%+.5f, %+.5f)\n",
                           (int)h, (int)t, p, sect,
                           base[p], base[p + (int)D/2], y0, y1);
                }
            }
        }
        CHECK(ok, "rope_multi (sections 11,11,10,0 vs naive)");
    }

    // ---- imrope: with all 4 positions equal, must equal plain mrope (sector selection is irrelevant) ----
    {
        const int64_t D = 32, H = 1, T = 2;
        int secs[4] = {8, 8, 8, 0};
        struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
        float * ad = (float *) a->data;
        for (int i = 0; i < D*H*T; ++i) ad[i] = cosf((float) i) * 0.5f;
        int32_t pos4[4*T];
        for (int t = 0; t < T; ++t) for (int s = 0; s < 4; ++s) pos4[s*T + t] = 5 + 7*t;
        struct ggml_tensor * p4 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*T);
        memcpy(p4->data, pos4, sizeof(pos4));
        struct ggml_tensor * m = ggml_rope_multi(ctx, a, p4, NULL, (int)D, secs, GGML_ROPE_TYPE_MROPE, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_graph_compute_with_ctx(ctx, build(ctx, m), 1);
        struct ggml_tensor * a2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
        memcpy(a2->data, ad, sizeof(float)*D*H*T);
        struct ggml_tensor * im = ggml_rope_multi(ctx, a2, p4, NULL, (int)D, secs, GGML_ROPE_TYPE_IMROPE, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_graph_compute_with_ctx(ctx, build(ctx, im), 1);
        const float * rm = (const float *) m->data;
        const float * ri = (const float *) im->data;
        int ok = 1;
        for (int i = 0; i < D*H*T; ++i) ok = ok && (fabsf(rm[i] - ri[i]) < 1e-5f);
        CHECK(ok, "imrope == mrope when all section positions equal");
    }

    // ---- gated_delta_net_ext vs naive reference (scalar gate + KDA gate) ----
    {
        const int64_t S = 4, H = 3, T = 5, B = 2; // q/k have 2 heads, broadcast to 3
        const int64_t Hk = 2;

        struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
        struct ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
        struct ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H,  T, B);
        struct ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H,  T, B);
        struct ggml_tensor * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, B);
        struct ggml_tensor * st = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, B);

        float * qd = (float *) q->data; float * kd = (float *) k->data;
        float * vd = (float *) v->data; float * gd = (float *) g->data;
        float * bd = (float *) beta->data; float * sd = (float *) st->data;
        srand(42);
        for (int i = 0; i < S*Hk*T*B; ++i) qd[i] = (rand() % 200 - 100) / 100.0f;
        for (int i = 0; i < S*Hk*T*B; ++i) kd[i] = (rand() % 200 - 100) / 100.0f;
        for (int i = 0; i < S*H*T*B;  ++i) vd[i] = (rand() % 200 - 100) / 100.0f;
        for (int i = 0; i < H*T*B;    ++i) gd[i] = -0.2f * (rand() % 50) / 10.0f;
        for (int i = 0; i < H*T*B;    ++i) bd[i] = (rand() % 100) / 100.0f;
        for (int i = 0; i < S*S*H*B;  ++i) sd[i] = (rand() % 200 - 100) / 100.0f;

        float * out = (float *) malloc(sizeof(float) * (S*H*T*B + S*S*H*B));
        float * ref_attn = out;
        float * ref_state = out + S*H*T*B;
        const float scale = 1.0f / sqrtf((float)S);

        for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) {
            float state[S*S];
            for (int i = 0; i < S*S; ++i) state[i] = sd[b*S*S*H + h*S*S + i];
            for (int t = 0; t < T; ++t) {
                const int gidx = b*H*T + t*H + h;
                const float decay = expf(gd[gidx]);
                for (int i = 0; i < S*S; ++i) state[i] *= decay;
                const int hq = h % Hk;
                for (int j = 0; j < S; ++j) {
                    float sum = 0;
                    for (int i = 0; i < S; ++i) sum += state[j*S + i] * kd[b*S*Hk*T + t*S*Hk + hq*S + i];
                    const float dv = (vd[b*S*H*T + t*S*H + h*S + j] - sum) * bd[gidx];
                    for (int i = 0; i < S; ++i) state[j*S + i] += kd[b*S*Hk*T + t*S*Hk + hq*S + i] * dv;
                }
                for (int j = 0; j < S; ++j) {
                    float sum = 0;
                    for (int i = 0; i < S; ++i) sum += state[j*S + i] * qd[b*S*Hk*T + t*S*Hk + hq*S + i];
                    ref_attn[b*S*H*T + t*S*H + h*S + j] = sum * scale;
                }
                for (int i = 0; i < S*S; ++i) ref_state[b*S*S*H + h*S*S + i] = state[i];
            }
        }

        struct ggml_tensor * o = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, st, NULL, NULL, NULL, NULL, false);
        ggml_graph_compute_with_ctx(ctx, build(ctx, o), 4);

        const float * rop = (const float *) o->data;
        int ok = 1;
        for (int i = 0; i < S*H*T*B; ++i) ok = ok && (fabsf(rop[i] - ref_attn[i]) < 1e-3f);
        for (int i = 0; i < S*S*H*B; ++i) ok = ok && (fabsf(rop[S*H*T*B + i] - ref_state[i]) < 1e-4f);
        CHECK(ok, "gated_delta_net_ext (scalar gate, 4 threads)");

        // KDA path (per-dim gate)
        struct ggml_tensor * gk = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
        float * gkd = (float *) gk->data;
        for (int i = 0; i < S*H*T*B; ++i) gkd[i] = -0.15f * (rand() % 30) / 10.0f;
        struct ggml_tensor * o2 = ggml_gated_delta_net_ext(ctx, q, k, v, gk, beta, st, NULL, NULL, NULL, NULL, false);
        ggml_graph_compute_with_ctx(ctx, build(ctx, o2), 3);
        const float * rop2 = (const float *) o2->data;
        ok = 1;
        for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) {
            float state[S*S];
            for (int i = 0; i < S*S; ++i) state[i] = sd[b*S*S*H + h*S*S + i];
            for (int t = 0; t < T; ++t) {
                const int gidx = b*H*T + t*H + h;
                for (int i = 0; i < S; ++i) {
                    const float decay = expf(gkd[b*S*H*T + t*S*H + h*S + i]);
                    for (int j = 0; j < S; ++j) state[j*S + i] *= decay;
                }
                const int hq = h % Hk;
                for (int j = 0; j < S; ++j) {
                    float sum = 0;
                    for (int i = 0; i < S; ++i) sum += state[j*S + i] * kd[b*S*Hk*T + t*S*Hk + hq*S + i];
                    const float dv = (vd[b*S*H*T + t*S*H + h*S + j] - sum) * bd[gidx];
                    for (int i = 0; i < S; ++i) state[j*S + i] += kd[b*S*Hk*T + t*S*Hk + hq*S + i] * dv;
                }
                for (int j = 0; j < S; ++j) {
                    float sum = 0;
                    for (int i = 0; i < S; ++i) sum += state[j*S + i] * qd[b*S*Hk*T + t*S*Hk + hq*S + i];
                    const float expect = sum * scale;
                    const float got = rop2[b*S*H*T + t*S*H + h*S + j];
                    ok = ok && fabsf(got - expect) < 1e-3f;
                }
            }
        }
        CHECK(ok, "gated_delta_net_ext KDA (3 threads)");
        free(out);
    }

    printf("%s (%d failures)\n", n_fail == 0 ? "ALL OK" : "FAILURES", n_fail);
    ggml_free(ctx);
    return n_fail ? 1 : 0;
}