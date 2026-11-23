// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0
//
// Computes every operation this library implements, on several shapes and with
// deterministic inputs, and prints the inputs and the results. The generator
// next to this file turns that output into the corpus the MoonBit tests replay.
//
// Inputs and results travel as bit patterns, so nothing is lost to decimal
// printing: a float is printed as the eight hex digits of its pattern, a byte as
// two.
//
// Build: scripts/reference/build.sh, which pins the reference implementation.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#include "ggml-cpu.h"

#define QK_K 256

// ---------------------------------------------------------------- randomness

static uint32_t rng_state = 1;

static void seed(uint32_t s) { rng_state = s ? s : 1u; }

static uint32_t next_u32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

// A value in [-scale, scale] with 0.0001 resolution: the same on every machine,
// because it is built from integers.
static float rnd(float scale) {
    int32_t v = (int32_t)(next_u32() % 20001u) - 10000;
    return (float) v / 10000.0f * scale;
}

static void fill_random(float * dst, int64_t n, float scale) {
    for (int64_t i = 0; i < n; i++) {
        dst[i] = rnd(scale);
    }
}

// ------------------------------------------------------------------- output

static void emit_floats(const char * key, const float * v, int64_t n) {
    printf("%s %lld", key, (long long) n);
    for (int64_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &v[i], sizeof(bits));
        printf(" %08x", bits);
    }
    printf("\n");
}

static void emit_bytes(const char * key, const void * p, int64_t n) {
    const uint8_t * b = (const uint8_t *) p;
    printf("%s %lld", key, (long long) n);
    for (int64_t i = 0; i < n; i++) {
        printf(" %02x", b[i]);
    }
    printf("\n");
}

static void emit_ints(const char * key, const int64_t * v, int64_t n) {
    printf("%s %lld", key, (long long) n);
    for (int64_t i = 0; i < n; i++) {
        printf(" %lld", (long long) v[i]);
    }
    printf("\n");
}

static void begin(const char * kind, const char * name) {
    printf("case %s %s\n", kind, name);
}

static void dims(int64_t a, int64_t b, int64_t c, int64_t d) {
    printf("ne %lld %lld %lld %lld\n", (long long) a, (long long) b, (long long) c, (long long) d);
}

static void type_line(enum ggml_type type) { printf("type %d\n", (int) type); }

static void end_case(void) { printf("end\n"); }

// ------------------------------------------------------------------ context

static struct ggml_context * new_ctx(void) {
    struct ggml_init_params params = {
        /* .mem_size   = */ 512u * 1024u * 1024u,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == NULL) {
        fprintf(stderr, "cannot make a context\n");
        exit(1);
    }
    return ctx;
}

static void compute(struct ggml_context * ctx, struct ggml_tensor * out) {
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "compute failed\n");
        exit(1);
    }
}

// Quantises `n` floats into the tensor's row, one row at a time.
static void fill_quantized(struct ggml_tensor * t, const float * src, int64_t n_per_row) {
    const enum ggml_type type = t->type;
    const int64_t nrows = ggml_nrows(t);
    const size_t row = ggml_row_size(type, n_per_row);
    for (int64_t i = 0; i < nrows; i++) {
        ggml_quantize_chunk(type, src + i * n_per_row, (char *) t->data + i * row, 0, 1, n_per_row, NULL);
    }
}

// ------------------------------------------------------------------- cases

static void case_dequantize(enum ggml_type type, const char * name, int64_t n) {
    struct ggml_context * ctx = new_ctx();
    float * src = malloc(n * sizeof(float));
    seed(0x9E3779B9u ^ (uint32_t) type ^ (uint32_t) n);
    // Values of one magnitude, so a block's scale and its minimum are both
    // exercised without driving most of the row to zero.
    fill_random(src, n, 1.0f);
    const size_t bytes = ggml_row_size(type, n);
    uint8_t * quantized = calloc(bytes, 1);
    ggml_quantize_chunk(type, src, quantized, 0, 1, n, NULL);
    float * dequantized = malloc(n * sizeof(float));
    ggml_get_type_traits(type)->to_float(quantized, dequantized, n);

    begin("dequantize", name);
    dims(n, 1, 1, 1);
    type_line(type);
    emit_floats("src", src, n);
    emit_bytes("raw", quantized, (int64_t) bytes);
    emit_floats("out", dequantized, n);
    end_case();

    free(src);
    free(quantized);
    free(dequantized);
    ggml_free(ctx);
}

static void case_quantize(enum ggml_type type, const char * name, int64_t n) {
    struct ggml_context * ctx = new_ctx();
    float * src = malloc(n * sizeof(float));
    seed(0x85EBCA6Bu ^ (uint32_t) type ^ (uint32_t) n);
    fill_random(src, n, 1.0f);
    const size_t bytes = ggml_row_size(type, n);
    uint8_t * quantized = calloc(bytes, 1);
    ggml_quantize_chunk(type, src, quantized, 0, 1, n, NULL);

    begin("quantize", name);
    dims(n, 1, 1, 1);
    type_line(type);
    emit_floats("src", src, n);
    emit_bytes("out", quantized, (int64_t) bytes);
    end_case();

    free(src);
    free(quantized);
    ggml_free(ctx);
}

// out[m, n] = a[k, m] * b[k, n], with `a` optionally quantised.
static void case_mul_mat(enum ggml_type atype, const char * name, int64_t k, int64_t m, int64_t n) {
    struct ggml_context * ctx = new_ctx();
    float * a_src = malloc(k * m * sizeof(float));
    float * b_src = malloc(k * n * sizeof(float));
    seed(0xC2B2AE35u ^ (uint32_t) atype ^ (uint32_t) (k * 131 + m * 17 + n));
    fill_random(a_src, k * m, 1.5f);
    fill_random(b_src, k * n, 1.5f);

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, atype, k, m);
    if (ggml_is_quantized(atype)) {
        fill_quantized(a, a_src, k);
    } else if (atype == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(a_src, (ggml_fp16_t *) a->data, k * m);
    } else {
        memcpy(a->data, a_src, k * m * sizeof(float));
    }
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    memcpy(b->data, b_src, k * n * sizeof(float));

    // The reference's own quantised product quantises the other operand to
    // eight bits first, which trades accuracy for speed. This library unpacks
    // the weights and multiplies in single precision, so the comparison is
    // against the same arithmetic: the unpacked weights, multiplied as floats.
    // What it gives up is covered separately: every block format's unpacking is
    // compared bit for bit.
    struct ggml_tensor * lhs = a;
    if (ggml_is_quantized(atype)) {
        lhs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
        for (int64_t r = 0; r < m; r++) {
            ggml_get_type_traits(atype)->to_float(
                (const char *) a->data + r * ggml_row_size(atype, k),
                (float *) lhs->data + r * k, k);
        }
    }
    struct ggml_tensor * out = ggml_mul_mat(ctx, lhs, b);
    compute(ctx, out);

    begin("mul_mat", name);
    dims(out->ne[0], out->ne[1], 1, 1);
    type_line(atype);
    emit_ints("shape", (int64_t[]) { k, m, n }, 3);
    if (ggml_is_quantized(atype) || atype == GGML_TYPE_F16) {
        emit_bytes("raw", a->data, (int64_t) ggml_row_size(atype, k) * m);
    } else {
        emit_floats("src", a_src, k * m);
    }
    emit_floats("src1", b_src, k * n);
    emit_floats("out", (const float *) out->data, m * n);
    end_case();

    free(a_src);
    free(b_src);
    ggml_free(ctx);
}

static void case_get_rows(enum ggml_type type, const char * name, int64_t ne0, int64_t ne1, const int32_t * ids, int64_t n_ids) {
    struct ggml_context * ctx = new_ctx();
    float * src = malloc(ne0 * ne1 * sizeof(float));
    seed(0x27D4EB2Fu ^ (uint32_t) type ^ (uint32_t) (ne0 * 7 + ne1));
    fill_random(src, ne0 * ne1, 2.0f);

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, type, ne0, ne1);
    if (ggml_is_quantized(type)) {
        fill_quantized(a, src, ne0);
    } else {
        memcpy(a->data, src, ne0 * ne1 * sizeof(float));
    }
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_ids);
    memcpy(b->data, ids, n_ids * sizeof(int32_t));

    struct ggml_tensor * out = ggml_get_rows(ctx, a, b);
    compute(ctx, out);

    int64_t ids64[16];
    for (int64_t i = 0; i < n_ids; i++) ids64[i] = ids[i];

    begin("get_rows", name);
    dims(out->ne[0], out->ne[1], 1, 1);
    type_line(type);
    emit_ints("shape", (int64_t[]) { ne0, ne1 }, 2);
    if (ggml_is_quantized(type)) {
        emit_bytes("raw", a->data, (int64_t) ggml_row_size(type, ne0) * ne1);
    } else {
        emit_floats("src", src, ne0 * ne1);
    }
    emit_ints("ids", ids64, n_ids);
    emit_floats("out", (const float *) out->data, out->ne[0] * out->ne[1]);
    end_case();

    free(src);
    ggml_free(ctx);
}

static void case_binary(const char * name, int64_t ne0, int64_t ne1, int op) {
    struct ggml_context * ctx = new_ctx();
    const int64_t n = ne0 * ne1;
    float * x = malloc(n * sizeof(float));
    float * y = malloc(n * sizeof(float));
    seed(0x165667B1u ^ (uint32_t) n ^ (uint32_t) op);
    fill_random(x, n, 3.0f);
    fill_random(y, n, 3.0f);

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    memcpy(a->data, x, n * sizeof(float));
    memcpy(b->data, y, n * sizeof(float));
    struct ggml_tensor * out = op == 0 ? ggml_add(ctx, a, b) : ggml_mul(ctx, a, b);
    compute(ctx, out);

    begin(op == 0 ? "add" : "mul", name);
    dims(ne0, ne1, 1, 1);
    type_line(GGML_TYPE_F32);
    emit_floats("src", x, n);
    emit_floats("src1", y, n);
    emit_floats("out", (const float *) out->data, n);
    end_case();

    free(x);
    free(y);
    ggml_free(ctx);
}

static void case_scale(const char * name, int64_t ne0, int64_t ne1, float s) {
    struct ggml_context * ctx = new_ctx();
    const int64_t n = ne0 * ne1;
    float * x = malloc(n * sizeof(float));
    seed(0x2545F491u ^ (uint32_t) n);
    fill_random(x, n, 5.0f);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    memcpy(a->data, x, n * sizeof(float));
    struct ggml_tensor * out = ggml_scale(ctx, a, s);
    compute(ctx, out);

    begin("scale", name);
    dims(ne0, ne1, 1, 1);
    type_line(GGML_TYPE_F32);
    emit_floats("param", &s, 1);
    emit_floats("src", x, n);
    emit_floats("out", (const float *) out->data, n);
    end_case();

    free(x);
    ggml_free(ctx);
}

static void case_unary(const char * kind, int which, int64_t n) {
    struct ggml_context * ctx = new_ctx();
    float * x = malloc(n * sizeof(float));
    seed(0x7FEB352Du ^ (uint32_t) which ^ (uint32_t) n);
    fill_random(x, n, 4.0f);
    struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    memcpy(a->data, x, n * sizeof(float));
    struct ggml_tensor * out = which == 0 ? ggml_silu(ctx, a) : ggml_gelu(ctx, a);
    compute(ctx, out);

    begin(kind, kind);
    dims(n, 1, 1, 1);
    type_line(GGML_TYPE_F32);
    emit_floats("src", x, n);
    emit_floats("out", (const float *) out->data, n);
    end_case();

    free(x);
    ggml_free(ctx);
}

static void case_swiglu(const char * name, int64_t ne0, int64_t ne1) {
    struct ggml_context * ctx = new_ctx();
    const int64_t n = ne0 * ne1;
    float * x = malloc(n * sizeof(float));
    float * g = malloc(n * sizeof(float));
    seed(0x9E3779B1u ^ (uint32_t) n);
    fill_random(x, n, 4.0f);
    fill_random(g, n, 2.0f);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    memcpy(a->data, x, n * sizeof(float));
    memcpy(b->data, g, n * sizeof(float));
    // This version's ggml_swiglu splits one tensor in half; the composition is
    // the same arithmetic, so the gate is multiplied in as a second step.
    struct ggml_tensor * out = ggml_mul(ctx, ggml_silu(ctx, a), b);
    compute(ctx, out);

    begin("swiglu", name);
    dims(ne0, ne1, 1, 1);
    type_line(GGML_TYPE_F32);
    emit_floats("src", x, n);
    emit_floats("src1", g, n);
    emit_floats("out", (const float *) out->data, n);
    end_case();

    free(x);
    free(g);
    ggml_free(ctx);
}

static void case_norm(const char * kind, int64_t ne0, int64_t ne1, float eps) {
    struct ggml_context * ctx = new_ctx();
    const int64_t n = ne0 * ne1;
    float * x = malloc(n * sizeof(float));
    seed(0xB5297A4Du ^ (uint32_t) n ^ (uint32_t) (eps * 1e6f));
    fill_random(x, n, 3.0f);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    memcpy(a->data, x, n * sizeof(float));
    struct ggml_tensor * out = kind[0] == 'r' ? ggml_rms_norm(ctx, a, eps) : ggml_norm(ctx, a, eps);
    compute(ctx, out);

    begin(kind, kind);
    dims(ne0, ne1, 1, 1);
    type_line(GGML_TYPE_F32);
    emit_floats("param", &eps, 1);
    emit_floats("src", x, n);
    emit_floats("out", (const float *) out->data, n);
    end_case();

    free(x);
    ggml_free(ctx);
}

// `masked` adds an additive mask that hides the last few keys of every row.
static void case_soft_max(const char * name, int64_t ne0, int64_t ne1, float scale, int masked) {
    struct ggml_context * ctx = new_ctx();
    const int64_t n = ne0 * ne1;
    float * x = malloc(n * sizeof(float));
    float * mask = malloc(n * sizeof(float));
    seed(0x68E31DA4u ^ (uint32_t) n ^ (uint32_t) masked);
    fill_random(x, n, 3.0f);
    for (int64_t i = 0; i < n; i++) {
        const int64_t col = i / ne1;
        const int64_t row = i % ne1;
        mask[i] = (masked && col >= ne0 - 1 - row % 3) ? -INFINITY : 0.0f;
    }
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    memcpy(a->data, x, n * sizeof(float));
    struct ggml_tensor * m = NULL;
    if (masked) {
        m = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        memcpy(m->data, mask, n * sizeof(float));
    }
    struct ggml_tensor * out = ggml_soft_max_ext(ctx, a, m, scale, 0.0f);
    compute(ctx, out);

    begin("soft_max", name);
    dims(ne0, ne1, 1, 1);
    type_line(GGML_TYPE_F32);
    emit_floats("param", &scale, 1);
    emit_floats("src", x, n);
    if (masked) {
        emit_floats("mask", mask, n);
    }
    emit_floats("out", (const float *) out->data, n);
    end_case();

    free(x);
    free(mask);
    ggml_free(ctx);
}

static void case_rope(const char * name, int mode, int64_t n_embd, int64_t n_head, int64_t n_tok, int64_t n_dims,
                      const int32_t * pos, float freq_base, float freq_scale, float ext_factor, float attn_factor,
                      float beta_fast, float beta_slow) {
    struct ggml_context * ctx = new_ctx();
    const int64_t n = n_embd * n_head * n_tok;
    float * x = malloc(n * sizeof(float));
    seed(0x1B56C4E9u ^ (uint32_t) n ^ (uint32_t) mode ^ (uint32_t) n_dims);
    fill_random(x, n, 2.0f);
    struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_head, n_tok);
    memcpy(a->data, x, n * sizeof(float));
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    memcpy(b->data, pos, n_tok * sizeof(int32_t));
    struct ggml_tensor * out = ggml_rope_ext(ctx, a, b, NULL, (int) n_dims, mode, 4096,
                                             freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    compute(ctx, out);

    int64_t pos64[16];
    for (int64_t i = 0; i < n_tok; i++) pos64[i] = pos[i];
    const int64_t params[2] = { n_dims, 4096 };

    begin(mode == GGML_ROPE_TYPE_NEOX ? "rope_neox" : "rope", name);
    dims(n_embd, n_head, n_tok, 1);
    type_line(GGML_TYPE_F32);
    emit_ints("aux", params, 2);
    emit_ints("ids", pos64, n_tok);
    emit_floats("param", (float[]) { freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow }, 6);
    emit_floats("src", x, n);
    emit_floats("out", (const float *) out->data, n);
    end_case();

    free(x);
    ggml_free(ctx);
}

static void case_argmax(const char * name, int64_t ne0, int64_t ne1) {
    struct ggml_context * ctx = new_ctx();
    const int64_t n = ne0 * ne1;
    float * x = malloc(n * sizeof(float));
    seed(0x68E31DA5u ^ (uint32_t) n);
    fill_random(x, n, 3.0f);
    // A maximum that appears twice: the answer is the last one.
    x[3] = 9.5f;
    x[ne0 / 2] = 9.5f;
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    memcpy(a->data, x, n * sizeof(float));
    struct ggml_tensor * out = ggml_argmax(ctx, a);
    compute(ctx, out);

    int64_t answer[64];
    for (int64_t i = 0; i < ne1; i++) {
        answer[i] = ((const int32_t *) out->data)[i];
    }

    begin("argmax", name);
    dims(ne1, 1, 1, 1);
    emit_ints("shape", (int64_t[]) { ne0, ne1 }, 2);
    type_line(GGML_TYPE_I32);
    emit_floats("src", x, n);
    emit_ints("out", answer, ne1);
    end_case();

    free(x);
    ggml_free(ctx);
}

static void case_copy(const char * kind, int64_t ne0, int64_t ne1) {
    struct ggml_context * ctx = new_ctx();
    const int64_t n = ne0 * ne1;
    float * x = malloc(n * sizeof(float));
    seed(0x3C6EF372u ^ (uint32_t) n ^ (uint32_t) kind[0]);
    fill_random(x, n, 2.0f);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    memcpy(a->data, x, n * sizeof(float));
    struct ggml_tensor * out = kind[0] == 'c' ? ggml_cont(ctx, a) : ggml_dup(ctx, a);
    compute(ctx, out);

    begin(kind, kind);
    dims(ne0, ne1, 1, 1);
    type_line(GGML_TYPE_F32);
    emit_floats("src", x, n);
    emit_floats("out", (const float *) out->data, n);
    end_case();

    free(x);
    ggml_free(ctx);
}

static void case_reshape(const char * kind, int64_t ne0, int64_t ne1, int64_t ne2, int64_t o0, int64_t o1) {
    struct ggml_context * ctx = new_ctx();
    const int64_t n = ne0 * ne1 * ne2;
    float * x = malloc(n * sizeof(float));
    seed(0x78DDE6E9u ^ (uint32_t) n);
    fill_random(x, n, 2.0f);
    struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    memcpy(a->data, x, n * sizeof(float));
    struct ggml_tensor * out = ggml_cont(ctx, ggml_reshape_2d(ctx, a, o0, o1));
    compute(ctx, out);

    begin(kind, kind);
    dims(o0, o1, 1, 1);
    emit_ints("shape", (int64_t[]) { ne0, ne1, ne2 }, 3);
    type_line(GGML_TYPE_F32);
    emit_floats("src", x, n);
    emit_floats("out", (const float *) out->data, n);
    end_case();

    free(x);
    ggml_free(ctx);
}

// ggml_permute takes, for each source dimension, where it goes; a caller of this
// library names, for each result dimension, where it comes from. The two are
// inverses, so the inverse is what is passed on.
static void case_permute(const char * name, int64_t ne0, int64_t ne1, int64_t ne2, const int * axes) {
    struct ggml_context * ctx = new_ctx();
    const int64_t n = ne0 * ne1 * ne2;
    float * x = malloc(n * sizeof(float));
    seed(0x94D049BBu ^ (uint32_t) n ^ (uint32_t) axes[0]);
    fill_random(x, n, 2.0f);
    struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    memcpy(a->data, x, n * sizeof(float));

    int back[4] = { 0, 0, 0, 3 };
    for (int i = 0; i < 3; i++) {
        back[axes[i]] = i;
    }
    struct ggml_tensor * out = ggml_cont(ctx, ggml_permute(ctx, a, back[0], back[1], back[2], back[3]));
    compute(ctx, out);

    int64_t axes64[4] = { axes[0], axes[1], axes[2], 3 };

    begin("permute", name);
    dims(out->ne[0], out->ne[1], out->ne[2], 1);
    type_line(GGML_TYPE_F32);
    emit_ints("shape", (int64_t[]) { ne0, ne1, ne2 }, 3);
    emit_ints("aux", axes64, 4);
    emit_floats("src", x, n);
    emit_floats("out", (const float *) out->data, n);
    end_case();

    free(x);
    ggml_free(ctx);
}

static void case_transpose(const char * name, int64_t ne0, int64_t ne1) {
    struct ggml_context * ctx = new_ctx();
    const int64_t n = ne0 * ne1;
    float * x = malloc(n * sizeof(float));
    seed(0xD1B54A32u ^ (uint32_t) n);
    fill_random(x, n, 2.0f);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    memcpy(a->data, x, n * sizeof(float));
    struct ggml_tensor * out = ggml_cont(ctx, ggml_transpose(ctx, a));
    compute(ctx, out);

    begin("transpose", name);
    dims(ne1, ne0, 1, 1);
    emit_ints("shape", (int64_t[]) { ne0, ne1 }, 2);
    type_line(GGML_TYPE_F32);
    emit_floats("src", x, n);
    emit_floats("out", (const float *) out->data, n);
    end_case();

    free(x);
    ggml_free(ctx);
}

// ---------------------------------------------------------------- main

int main(void) {
    printf("reference llama.cpp b12651\n");

    // Dequantisation: every format this library reads.
    case_dequantize(GGML_TYPE_Q4_0, "Q4_0/64", 64);
    case_dequantize(GGML_TYPE_Q4_1, "Q4_1/64", 64);
    case_dequantize(GGML_TYPE_Q5_0, "Q5_0/64", 64);
    case_dequantize(GGML_TYPE_Q5_1, "Q5_1/64", 64);
    case_dequantize(GGML_TYPE_Q8_0, "Q8_0/64", 64);
    case_dequantize(GGML_TYPE_Q4_0, "Q4_0/640", 640);
    case_dequantize(GGML_TYPE_Q2_K, "Q2_K/256", QK_K);
    case_dequantize(GGML_TYPE_Q3_K, "Q3_K/256", QK_K);
    case_dequantize(GGML_TYPE_Q4_K, "Q4_K/256", QK_K);
    case_dequantize(GGML_TYPE_Q5_K, "Q5_K/256", QK_K);
    case_dequantize(GGML_TYPE_Q6_K, "Q6_K/256", QK_K);
    case_dequantize(GGML_TYPE_Q2_K, "Q2_K/512", 2 * QK_K);
    case_dequantize(GGML_TYPE_Q6_K, "Q6_K/512", 2 * QK_K);

    // Quantisation: the two formats this library writes.
    case_quantize(GGML_TYPE_Q8_0, "Q8_0/64", 64);
    case_quantize(GGML_TYPE_Q4_0, "Q4_0/64", 64);
    case_quantize(GGML_TYPE_Q8_0, "Q8_0/640", 640);
    case_quantize(GGML_TYPE_Q4_0, "Q4_0/640", 640);

    // Matrix products.
    case_mul_mat(GGML_TYPE_F32, "f32/8x4x5", 8, 4, 5);
    case_mul_mat(GGML_TYPE_F32, "f32/32x7x3", 32, 7, 3);
    case_mul_mat(GGML_TYPE_F32, "f32/64x16x8", 64, 16, 8);
    case_mul_mat(GGML_TYPE_F32, "f32/3x2x2", 3, 2, 2);
    case_mul_mat(GGML_TYPE_Q4_0, "Q4_0/32x4x3", 32, 4, 3);
    case_mul_mat(GGML_TYPE_Q4_1, "Q4_1/32x4x3", 32, 4, 3);
    case_mul_mat(GGML_TYPE_Q5_0, "Q5_0/32x4x3", 32, 4, 3);
    case_mul_mat(GGML_TYPE_Q5_1, "Q5_1/32x4x3", 32, 4, 3);
    case_mul_mat(GGML_TYPE_Q8_0, "Q8_0/32x4x3", 32, 4, 3);
    case_mul_mat(GGML_TYPE_Q8_0, "Q8_0/64x3x2", 64, 3, 2);
    case_mul_mat(GGML_TYPE_Q2_K, "Q2_K/256x3x2", QK_K, 3, 2);
    case_mul_mat(GGML_TYPE_Q3_K, "Q3_K/256x3x2", QK_K, 3, 2);
    case_mul_mat(GGML_TYPE_Q4_K, "Q4_K/256x3x2", QK_K, 3, 2);
    case_mul_mat(GGML_TYPE_Q5_K, "Q5_K/256x3x2", QK_K, 3, 2);
    case_mul_mat(GGML_TYPE_Q6_K, "Q6_K/256x3x2", QK_K, 3, 2);
    case_mul_mat(GGML_TYPE_F16, "f16/32x4x3", 32, 4, 3);

    // Gather.
    case_get_rows(GGML_TYPE_F32, "f32/8x5", 8, 5, (int32_t[]) { 0, 4, 4, 1 }, 4);
    case_get_rows(GGML_TYPE_F32, "f32/3x2", 3, 2, (int32_t[]) { 1, 0 }, 2);
    case_get_rows(GGML_TYPE_Q4_0, "Q4_0/32x4", 32, 4, (int32_t[]) { 2, 0, 2 }, 3);
    case_get_rows(GGML_TYPE_Q8_0, "Q8_0/32x4", 32, 4, (int32_t[]) { 3, 1 }, 2);
    case_get_rows(GGML_TYPE_Q4_K, "Q4_K/256x3", QK_K, 3, (int32_t[]) { 2, 1 }, 2);

    // Element wise.
    case_binary("1000", 1000, 1, 0);
    case_binary("8x13", 8, 13, 0);
    case_binary("1000", 1000, 1, 1);
    case_binary("8x13", 8, 13, 1);
    case_scale("257", 257, 1, 2.5f);
    case_scale("8x13", 8, 13, -0.75f);
    case_unary("silu", 0, 300);
    case_unary("gelu", 1, 300);
    case_swiglu("300", 300, 1);
    case_swiglu("16x16", 16, 16);

    // Normalisation.
    case_norm("rms_norm", 256, 3, 1e-5f);
    case_norm("rms_norm", 97, 2, 1e-6f);
    case_norm("norm", 256, 3, 1e-5f);
    case_norm("norm", 97, 2, 1e-6f);

    // Attention.
    case_soft_max("40x3", 40, 3, 1.0f / 6.3245553f, 0);
    case_soft_max("40x3-mask", 40, 3, 0.5f, 1);
    case_soft_max("8x2-mask", 8, 2, 1.0f, 1);
    case_rope("norm/64x2x3", GGML_ROPE_TYPE_NORMAL, 64, 2, 3, 64, (int32_t[]) { 0, 1, 7 }, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    case_rope("norm/n_dims32", GGML_ROPE_TYPE_NORMAL, 64, 2, 2, 32, (int32_t[]) { 3, 5 }, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    case_rope("neox/64x2x3", GGML_ROPE_TYPE_NEOX, 64, 2, 3, 64, (int32_t[]) { 0, 1, 7 }, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    case_rope("scaled/64x2x2", GGML_ROPE_TYPE_NORMAL, 64, 2, 2, 64, (int32_t[]) { 4, 9 }, 10000.0f, 0.25f, 0.0f, 1.0f, 32.0f, 1.0f);
    case_rope("yarn/64x2x2", GGML_ROPE_TYPE_NORMAL, 64, 2, 2, 64, (int32_t[]) { 4, 9 }, 10000.0f, 0.25f, 0.5f, 1.0f, 32.0f, 1.0f);

    // Reductions and shape.
    case_argmax("50x3", 50, 3);
    case_argmax("7x1", 7, 1);
    case_copy("cont", 6, 4);
    case_copy("cpy", 7, 5);
    case_reshape("view", 2, 3, 4, 6, 4);
    case_reshape("reshape", 2, 3, 4, 4, 6);
    case_permute("3x4x5", 3, 4, 5, (int[]) { 1, 2, 0 });
    case_permute("4x5x2", 4, 5, 2, (int[]) { 2, 1, 0 });
    case_transpose("3x4", 3, 4);
    case_transpose("8x1", 8, 1);

    return 0;
}
