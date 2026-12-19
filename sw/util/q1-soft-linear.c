#define _POSIX_C_SOURCE 200809L

#include "q1-soft-linear.h"
#include "q1-fp.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define SOFT_LUT8_MIN_N 32u

/* ---------------- 内联位转换与元素读写 ---------------- */

static inline float fast_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint16_t fast_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u)
            return (uint16_t)((u >> 16) | 0x0040u);
        return (uint16_t)(u >> 16);
    }
    uint32_t rounding = 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding) >> 16);
}

static inline float load_elem_f32(const uint8_t* row, uint32_t idx, Q1_DType dt) {
    if (dt == Q1_DTYPE_F32)
        return ((const float*)row)[idx];
    if (dt == Q1_DTYPE_I8)
        return (float)((const int8_t*)row)[idx];
    uint16_t raw = ((const uint16_t*)row)[idx];
    return dt == Q1_DTYPE_BF16 ? fast_bf16_to_f32(raw) : q1_fp16_to_f32(raw);
}

static inline void store_elem_f32(uint8_t* row, uint32_t idx, Q1_DType dt, float v) {
    if (dt == Q1_DTYPE_F32) {
        ((float*)row)[idx] = v;
        return;
    }
    ((uint16_t*)row)[idx] = dt == Q1_DTYPE_BF16 ? fast_f32_to_bf16(v) : q1_f32_to_fp16(v);
}

static inline float apply_act_f32(float x, Q1_SoftAct act) {
    switch (act) {
    case Q1_SOFT_ACT_RELU:
        return x > 0.0f ? x : 0.0f;
    case Q1_SOFT_ACT_SILU:
        return x / (1.0f + expf(-x));
    case Q1_SOFT_ACT_GELU:
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    default:
        return x;
    }
}

/* ---------------- Q1_0 8-bit / 4-bit LUT 零乘法快速点积 ---------------- */

static inline void build_lut4_one(const int8_t* q, int16_t out[16]) {
    int16_t a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3];
    int16_t s01_0 = (int16_t)(-a0 - a1);
    int16_t s01_1 = (int16_t)( a0 - a1);
    int16_t s01_2 = (int16_t)(-a0 + a1);
    int16_t s01_3 = (int16_t)( a0 + a1);

    int16_t s23_0 = (int16_t)(-a2 - a3);
    int16_t s23_1 = (int16_t)( a2 - a3);
    int16_t s23_2 = (int16_t)(-a2 + a3);
    int16_t s23_3 = (int16_t)( a2 + a3);

    out[0]  = (int16_t)(s01_0 + s23_0);
    out[1]  = (int16_t)(s01_1 + s23_0);
    out[2]  = (int16_t)(s01_2 + s23_0);
    out[3]  = (int16_t)(s01_3 + s23_0);
    out[4]  = (int16_t)(s01_0 + s23_1);
    out[5]  = (int16_t)(s01_1 + s23_1);
    out[6]  = (int16_t)(s01_2 + s23_1);
    out[7]  = (int16_t)(s01_3 + s23_1);
    out[8]  = (int16_t)(s01_0 + s23_2);
    out[9]  = (int16_t)(s01_1 + s23_2);
    out[10] = (int16_t)(s01_2 + s23_2);
    out[11] = (int16_t)(s01_3 + s23_2);
    out[12] = (int16_t)(s01_0 + s23_3);
    out[13] = (int16_t)(s01_1 + s23_3);
    out[14] = (int16_t)(s01_2 + s23_3);
    out[15] = (int16_t)(s01_3 + s23_3);
}

static inline void build_lut8_one(const int8_t* q, int16_t out[256]) {
    int16_t lo[16];
    int16_t hi[16];
    build_lut4_one(q, lo);
    build_lut4_one(q + 4, hi);
    for (int h = 0; h < 16; h++) {
        int16_t hv = hi[h];
        int16_t* dst = out + (h << 4);
        for (int l = 0; l < 16; l++)
            dst[l] = (int16_t)(lo[l] + hv);
    }
}

static inline int32_t dot_lut8_g128(const uint8_t* w, const int16_t* lut) {
    int32_t s0 = (int32_t)lut[0u * 256u + w[0]]   + (int32_t)lut[1u * 256u + w[1]]   +
                 (int32_t)lut[2u * 256u + w[2]]   + (int32_t)lut[3u * 256u + w[3]];
    int32_t s1 = (int32_t)lut[4u * 256u + w[4]]   + (int32_t)lut[5u * 256u + w[5]]   +
                 (int32_t)lut[6u * 256u + w[6]]   + (int32_t)lut[7u * 256u + w[7]];
    int32_t s2 = (int32_t)lut[8u * 256u + w[8]]   + (int32_t)lut[9u * 256u + w[9]]   +
                 (int32_t)lut[10u * 256u + w[10]] + (int32_t)lut[11u * 256u + w[11]];
    int32_t s3 = (int32_t)lut[12u * 256u + w[12]] + (int32_t)lut[13u * 256u + w[13]] +
                 (int32_t)lut[14u * 256u + w[14]] + (int32_t)lut[15u * 256u + w[15]];
    return (s0 + s1) + (s2 + s3);
}

static inline int32_t dot_lut8_g64(const uint8_t* w, const int16_t* lut) {
    int32_t s0 = (int32_t)lut[0u * 256u + w[0]] + (int32_t)lut[1u * 256u + w[1]] +
                 (int32_t)lut[2u * 256u + w[2]] + (int32_t)lut[3u * 256u + w[3]];
    int32_t s1 = (int32_t)lut[4u * 256u + w[4]] + (int32_t)lut[5u * 256u + w[5]] +
                 (int32_t)lut[6u * 256u + w[6]] + (int32_t)lut[7u * 256u + w[7]];
    return s0 + s1;
}

static inline int32_t dot_lut4_g128(const uint8_t* w, const int16_t* lut) {
    int32_t acc = 0;
    for (uint32_t b = 0; b < 16u; b++) {
        uint8_t byte = w[b];
        acc += (int32_t)lut[(size_t)(b * 2u) * 16u + (byte & 0x0Fu)] +
               (int32_t)lut[(size_t)(b * 2u + 1u) * 16u + (byte >> 4)];
    }
    return acc;
}

static inline int32_t dot_lut4_g64(const uint8_t* w, const int16_t* lut) {
    int32_t acc = 0;
    for (uint32_t b = 0; b < 8u; b++) {
        uint8_t byte = w[b];
        acc += (int32_t)lut[(size_t)(b * 2u) * 16u + (byte & 0x0Fu)] +
               (int32_t)lut[(size_t)(b * 2u + 1u) * 16u + (byte >> 4)];
    }
    return acc;
}

/* ---------------- 权重重排与生命周期 ---------------- */

static void* aligned_alloc_64(size_t bytes) {
    size_t sz = Q1_ALIGN_UP(bytes ? bytes : 1u, 64u);
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64u, sz) != 0)
        return NULL;
    return ptr;
}

static int soft_type_supported(uint32_t gguf_type) {
    switch (gguf_type) {
    case Q1_GGUF_TYPE_F32:
    case Q1_GGUF_TYPE_F16:
    case Q1_GGUF_TYPE_BF16:
    case Q1_GGUF_TYPE_Q1_0:
    case Q1_GGUF_TYPE_Q4_0:
    case Q1_GGUF_TYPE_Q8_0:
    case Q1_GGUF_TYPE_MXFP4:
        return 1;
    default:
        return 0;
    }
}

Q1_Status Q1_SoftWeightInit(Q1_SoftWeight* w,
                            uint32_t gguf_type,
                            uint32_t in_features,
                            uint32_t out_features,
                            const void* raw_data,
                            size_t raw_bytes) {
    if (!w || !raw_data || in_features == 0u || out_features == 0u)
        return Q1_EINVAL;
    memset(w, 0, sizeof *w);

    if (!soft_type_supported(gguf_type))
        return Q1_ENOTSUP;

    const Q1_FormatInfo* info = Q1_FormatFind(gguf_type);
    if (!info)
        return Q1_ENOTSUP;

    uint64_t dims[2] = { in_features, out_features };
    size_t expected_bytes = 0u;
    Q1_Status st = Q1_FormatTensorBytes(gguf_type, dims, 2u, &expected_bytes);
    if (st != Q1_OK)
        return st;
    if (raw_bytes != expected_bytes)
        return Q1_EINVAL;

    w->gguf_type    = gguf_type;
    w->in_features  = in_features;
    w->out_features = out_features;
    w->group_size   = info->group_size;
    w->groups       = in_features / info->group_size;

    if (gguf_type == Q1_GGUF_TYPE_Q1_0) {
        size_t bits_bytes   = (size_t)w->groups * out_features * 16u;
        size_t scales_bytes = (size_t)w->groups * out_features * sizeof(float);
        uint8_t* bits = aligned_alloc_64(bits_bytes);
        float* scales = aligned_alloc_64(scales_bytes);
        if (!bits || !scales) {
            free(bits);
            free(scales);
            memset(w, 0, sizeof *w);
            return Q1_ENOMEM;
        }

        const uint8_t* src = (const uint8_t*)raw_data;
        for (uint32_t n = 0; n < out_features; n++) {
            for (uint32_t g = 0; g < w->groups; g++) {
                const uint8_t* blk = src + ((size_t)n * w->groups + g) * 18u;
                uint16_t raw_s = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                scales[(size_t)g * out_features + n] = q1_fp16_to_f32(raw_s);
                memcpy(bits + ((size_t)g * out_features + n) * 16u, blk + 2u, 16u);
            }
        }
        w->packed_data   = bits;
        w->packed_scales = scales;
        return Q1_OK;
    }

    /* 其余格式（F32 / F16 / BF16 / Q4_0 / Q8_0 / MXFP4）：按原行优先紧凑保留。 */
    void* copy = aligned_alloc_64(raw_bytes);
    if (!copy) {
        memset(w, 0, sizeof *w);
        return Q1_ENOMEM;
    }
    memcpy(copy, raw_data, raw_bytes);
    w->packed_data = copy;
    return Q1_OK;
}

void Q1_SoftWeightFree(Q1_SoftWeight* w) {
    if (!w)
        return;
    free(w->packed_data);
    free(w->packed_scales);
    memset(w, 0, sizeof *w);
}

void Q1_SoftScratchFree(Q1_SoftScratch* s) {
    if (!s)
        return;
    free(s->q_buf);
    free(s->s_buf);
    free(s->acc_buf);
    memset(s, 0, sizeof *s);
}

static Q1_Status ensure_scratch(Q1_SoftScratch* s, size_t need_q, size_t need_s, size_t need_acc) {
    if (need_q > s->q_cap) {
        int8_t* p = malloc(need_q * sizeof(int8_t));
        if (!p) return Q1_ENOMEM;
        free(s->q_buf);
        s->q_buf = p;
        s->q_cap = need_q;
    }
    if (need_s > s->s_cap) {
        float* p = malloc(need_s * sizeof(float));
        if (!p) return Q1_ENOMEM;
        free(s->s_buf);
        s->s_buf = p;
        s->s_cap = need_s;
    }
    if (need_acc > s->acc_cap) {
        float* p = malloc(need_acc * sizeof(float));
        if (!p) return Q1_ENOMEM;
        free(s->acc_buf);
        s->acc_buf = p;
        s->acc_cap = need_acc;
    }
    return Q1_OK;
}

/* ---------------- 激活量化与融合后处理 ---------------- */

static Q1_ActQuant resolve_act_quant(uint32_t gguf_type, Q1_DType in_dt, Q1_ActQuant req) {
    if (req != Q1_ACT_QUANT_AUTO)
        return req;
    if (in_dt == Q1_DTYPE_I8)
        return Q1_ACT_QUANT_I8;
    switch (gguf_type) {
    case Q1_GGUF_TYPE_Q1_0:
    case Q1_GGUF_TYPE_PTQ1_0:
    case Q1_GGUF_TYPE_TQ1_0:
        return Q1_ACT_QUANT_Q8_G128;
    case Q1_GGUF_TYPE_Q4_0:
    case Q1_GGUF_TYPE_MXFP4:
    case Q1_GGUF_TYPE_Q8_0:
        return Q1_ACT_QUANT_Q8_G64;
    default:
        return Q1_ACT_QUANT_NONE;
    }
}

static void quantize_input_row(const uint8_t* in_row, Q1_DType in_dt,
                               uint32_t K, uint32_t act_g, int is_i8,
                               Q1_SoftQuantMode qmode,
                               int8_t* q_row, float* s_row) {
    uint32_t groups = K / act_g;
    if (is_i8) {
        for (uint32_t i = 0; i < K; i++) {
            int32_t qi = (in_dt == Q1_DTYPE_I8)
                       ? (int32_t)((const int8_t*)in_row)[i]
                       : (int32_t)roundf(load_elem_f32(in_row, i, in_dt));
            if (qi > 127)  qi = 127;
            if (qi < -127) qi = -127;
            q_row[i] = (int8_t)qi;
        }
        for (uint32_t g = 0; g < groups; g++)
            s_row[g] = 1.0f;
        return;
    }

    for (uint32_t g = 0; g < groups; g++) {
        uint32_t base_k = g * act_g;
        float absmax = 0.0f;
        for (uint32_t i = 0; i < act_g; i++) {
            float v = fabsf(load_elem_f32(in_row, base_k + i, in_dt));
            if (v > absmax)
                absmax = v;
        }
        if (!(absmax > 0.0f)) {
            memset(q_row + base_k, 0, act_g);
            s_row[g] = 0.0f;
            continue;
        }

        float s_act = absmax / 127.0f;
        if (qmode == Q1_SOFT_QMODE_V4_BF16) {
            s_act = fast_bf16_to_f32(fast_f32_to_bf16(s_act));
            if (!(s_act > 0.0f)) {
                memset(q_row + base_k, 0, act_g);
                s_row[g] = 0.0f;
                continue;
            }
            float inv_s = 1.0f / s_act;
            int8_t* qg = q_row + base_k;
            for (uint32_t i = 0; i < act_g; i++) {
                float v = load_elem_f32(in_row, base_k + i, in_dt) * inv_s;
                int32_t qi = (int32_t)roundf(v);
                if (qi > 127)  qi = 127;
                if (qi < -127) qi = -127;
                qg[i] = (int8_t)qi;
            }
            s_row[g] = s_act;
        } else {
            float inv_s = 127.0f / absmax;
            int8_t* qg = q_row + base_k;
            for (uint32_t i = 0; i < act_g; i++) {
                float v = load_elem_f32(in_row, base_k + i, in_dt) * inv_s;
                int32_t qi = (int32_t)v;
                if (qi > 127)  qi = 127;
                if (qi < -127) qi = -127;
                qg[i] = (int8_t)qi;
            }
            s_row[g] = s_act;
        }
    }
}

static void write_post_row(const float* acc_row,
                           uint8_t* out_row,
                           Q1_DType out_dt,
                           uint32_t N,
                           const Q1_SoftPostOp* post,
                           const uint8_t* aux_row) {
    int has_post = post && (post->bias || post->act != Q1_SOFT_ACT_NONE || post->fuse != Q1_SOFT_FUSE_NONE);
    if (!has_post) {
        if (out_dt == Q1_DTYPE_F32) {
            memcpy(out_row, acc_row, (size_t)N * sizeof(float));
        } else if (out_dt == Q1_DTYPE_BF16) {
            uint16_t* dst = (uint16_t*)out_row;
            for (uint32_t n = 0; n < N; n++)
                dst[n] = fast_f32_to_bf16(acc_row[n]);
        } else {
            uint16_t* dst = (uint16_t*)out_row;
            for (uint32_t n = 0; n < N; n++)
                dst[n] = q1_f32_to_fp16(acc_row[n]);
        }
        return;
    }

    const float* bias = post->bias;
    Q1_SoftAct act    = post->act;
    Q1_SoftFuse fuse  = post->fuse;
    for (uint32_t n = 0; n < N; n++) {
        float v = acc_row[n];
        if (bias)
            v += bias[n];
        if (act != Q1_SOFT_ACT_NONE)
            v = apply_act_f32(v, act);
        if (fuse == Q1_SOFT_FUSE_ADD && aux_row)
            v += load_elem_f32(aux_row, n, out_dt);
        else if (fuse == Q1_SOFT_FUSE_MUL && aux_row)
            v *= load_elem_f32(aux_row, n, out_dt);
        store_elem_f32(out_row, n, out_dt, v);
    }
}

/* ---------------- 线性层派发执行 ---------------- */

static void exec_row_q1_0_g128(const Q1_SoftWeight* w,
                               const int8_t* q_row,
                               const float* s_row,
                               int is_i8,
                               float* acc_row) {
    uint32_t N = w->out_features;
    uint32_t groups = w->groups;
    const uint8_t* bits_all = (const uint8_t*)w->packed_data;
    const float* scales_all = w->packed_scales;
    size_t grp_bits_stride = (size_t)N * 16u;

    memset(acc_row, 0, (size_t)N * sizeof(float));

    if (N >= SOFT_LUT8_MIN_N) {
        int16_t lut8[16u * 256u];
        for (uint32_t g = 0; g < groups; g++) {
            float sa = is_i8 ? 1.0f : s_row[g];
            if (!is_i8 && sa == 0.0f)
                continue;

            const int8_t* qg = q_row + (size_t)g * 128u;
            for (uint32_t b = 0; b < 16u; b++)
                build_lut8_one(qg + ((size_t)b << 3), lut8 + (size_t)b * 256u);

            const uint8_t* wb = bits_all + (size_t)g * grp_bits_stride;
            const float*   ws = scales_all + (size_t)g * N;

            uint32_t n = 0;
            for (; n + 4u <= N; n += 4u) {
                const uint8_t* w0 = wb + (size_t)n * 16u;
                int32_t d0 = dot_lut8_g128(w0,        lut8);
                int32_t d1 = dot_lut8_g128(w0 + 16u,  lut8);
                int32_t d2 = dot_lut8_g128(w0 + 32u,  lut8);
                int32_t d3 = dot_lut8_g128(w0 + 48u,  lut8);
                if (is_i8) {
                    acc_row[n + 0u] += (float)d0 * ws[n + 0u];
                    acc_row[n + 1u] += (float)d1 * ws[n + 1u];
                    acc_row[n + 2u] += (float)d2 * ws[n + 2u];
                    acc_row[n + 3u] += (float)d3 * ws[n + 3u];
                } else {
                    acc_row[n + 0u] += ((float)d0 * ws[n + 0u]) * sa;
                    acc_row[n + 1u] += ((float)d1 * ws[n + 1u]) * sa;
                    acc_row[n + 2u] += ((float)d2 * ws[n + 2u]) * sa;
                    acc_row[n + 3u] += ((float)d3 * ws[n + 3u]) * sa;
                }
            }
            for (; n < N; n++) {
                int32_t d = dot_lut8_g128(wb + (size_t)n * 16u, lut8);
                acc_row[n] += is_i8 ? ((float)d * ws[n]) : (((float)d * ws[n]) * sa);
            }
        }
    } else {
        int16_t lut4[32u * 16u];
        for (uint32_t g = 0; g < groups; g++) {
            float sa = is_i8 ? 1.0f : s_row[g];
            if (!is_i8 && sa == 0.0f)
                continue;

            const int8_t* qg = q_row + (size_t)g * 128u;
            for (uint32_t b = 0; b < 16u; b++) {
                build_lut4_one(qg + ((size_t)b << 3),      lut4 + (size_t)(b * 2u) * 16u);
                build_lut4_one(qg + ((size_t)b << 3) + 4u, lut4 + (size_t)(b * 2u + 1u) * 16u);
            }

            const uint8_t* wb = bits_all + (size_t)g * grp_bits_stride;
            const float*   ws = scales_all + (size_t)g * N;
            for (uint32_t n = 0; n < N; n++) {
                int32_t d = dot_lut4_g128(wb + (size_t)n * 16u, lut4);
                acc_row[n] += is_i8 ? ((float)d * ws[n]) : (((float)d * ws[n]) * sa);
            }
        }
    }
}

static void exec_row_q1_0_g64(const Q1_SoftWeight* w,
                              const int8_t* q_row,
                              const float* s_row,
                              float* acc_row) {
    uint32_t N = w->out_features;
    uint32_t groups = w->groups;
    const uint8_t* bits_all = (const uint8_t*)w->packed_data;
    const float* scales_all = w->packed_scales;
    size_t grp_bits_stride = (size_t)N * 16u;

    memset(acc_row, 0, (size_t)N * sizeof(float));

    if (N >= SOFT_LUT8_MIN_N) {
        int16_t lut_lo[8u * 256u];
        int16_t lut_hi[8u * 256u];
        for (uint32_t g = 0; g < groups; g++) {
            float s0 = s_row[g * 2u + 0u];
            float s1 = s_row[g * 2u + 1u];
            if (s0 == 0.0f && s1 == 0.0f)
                continue;
            const int8_t* qg = q_row + (size_t)g * 128u;
            for (uint32_t b = 0; b < 8u; b++) {
                build_lut8_one(qg + ((size_t)b << 3),         lut_lo + (size_t)b * 256u);
                build_lut8_one(qg + 64u + ((size_t)b << 3),   lut_hi + (size_t)b * 256u);
            }
            const uint8_t* wb = bits_all + (size_t)g * grp_bits_stride;
            const float*   ws = scales_all + (size_t)g * N;
            for (uint32_t n = 0; n < N; n++) {
                const uint8_t* wn = wb + (size_t)n * 16u;
                float sum = 0.0f;
                if (s0 != 0.0f) sum += ((float)dot_lut8_g64(wn,      lut_lo) * ws[n]) * s0;
                if (s1 != 0.0f) sum += ((float)dot_lut8_g64(wn + 8u, lut_hi) * ws[n]) * s1;
                acc_row[n] += sum;
            }
        }
    } else {
        int16_t lut_lo[16u * 16u];
        int16_t lut_hi[16u * 16u];
        for (uint32_t g = 0; g < groups; g++) {
            float s0 = s_row[g * 2u + 0u];
            float s1 = s_row[g * 2u + 1u];
            if (s0 == 0.0f && s1 == 0.0f)
                continue;
            const int8_t* qg = q_row + (size_t)g * 128u;
            for (uint32_t b = 0; b < 8u; b++) {
                build_lut4_one(qg + ((size_t)b << 3),            lut_lo + (size_t)(b * 2u) * 16u);
                build_lut4_one(qg + ((size_t)b << 3) + 4u,       lut_lo + (size_t)(b * 2u + 1u) * 16u);
                build_lut4_one(qg + 64u + ((size_t)b << 3),      lut_hi + (size_t)(b * 2u) * 16u);
                build_lut4_one(qg + 64u + ((size_t)b << 3) + 4u, lut_hi + (size_t)(b * 2u + 1u) * 16u);
            }
            const uint8_t* wb = bits_all + (size_t)g * grp_bits_stride;
            const float*   ws = scales_all + (size_t)g * N;
            for (uint32_t n = 0; n < N; n++) {
                const uint8_t* wn = wb + (size_t)n * 16u;
                float sum = 0.0f;
                if (s0 != 0.0f) sum += ((float)dot_lut4_g64(wn,      lut_lo) * ws[n]) * s0;
                if (s1 != 0.0f) sum += ((float)dot_lut4_g64(wn + 8u, lut_hi) * ws[n]) * s1;
                acc_row[n] += sum;
            }
        }
    }
}

static void exec_row_q1_0_float(const Q1_SoftWeight* w,
                                const uint8_t* in_row,
                                Q1_DType in_dt,
                                float* acc_row) {
    uint32_t N = w->out_features;
    uint32_t groups = w->groups;
    const uint8_t* bits_all = (const uint8_t*)w->packed_data;
    const float* scales_all = w->packed_scales;
    size_t grp_bits_stride = (size_t)N * 16u;

    memset(acc_row, 0, (size_t)N * sizeof(float));
    for (uint32_t g = 0; g < groups; g++) {
        float x_blk[128];
        for (uint32_t i = 0; i < 128u; i++)
            x_blk[i] = load_elem_f32(in_row, g * 128u + i, in_dt);
        const uint8_t* wb = bits_all + (size_t)g * grp_bits_stride;
        const float*   ws = scales_all + (size_t)g * N;
        for (uint32_t n = 0; n < N; n++) {
            const uint8_t* wn = wb + (size_t)n * 16u;
            float sum = 0.0f;
            for (uint32_t b = 0; b < 16u; b++) {
                uint8_t byte = wn[b];
                const float* xb = x_blk + (b << 3);
                sum += (byte & 0x01u) ? xb[0] : -xb[0];
                sum += (byte & 0x02u) ? xb[1] : -xb[1];
                sum += (byte & 0x04u) ? xb[2] : -xb[2];
                sum += (byte & 0x08u) ? xb[3] : -xb[3];
                sum += (byte & 0x10u) ? xb[4] : -xb[4];
                sum += (byte & 0x20u) ? xb[5] : -xb[5];
                sum += (byte & 0x40u) ? xb[6] : -xb[6];
                sum += (byte & 0x80u) ? xb[7] : -xb[7];
            }
            acc_row[n] += sum * ws[n];
        }
    }
}

/* 通用分组量化点积（供 Q4_0 / MXFP4 / Q8_0 使用，支持解耦的激活量化或纯浮点输入）。 */
static Q1_Status exec_row_generic_quant(const Q1_SoftWeight* w,
                                        const float* x_f32,
                                        float* w_row_tmp,
                                        float* acc_row) {
    uint32_t N = w->out_features;
    uint32_t K = w->in_features;
    size_t row_bytes = 0u;
    Q1_Status st = Q1_FormatRowBytes(w->gguf_type, K, &row_bytes);
    if (st != Q1_OK)
        return st;

    const uint8_t* raw = (const uint8_t*)w->packed_data;
    for (uint32_t n = 0; n < N; n++) {
        st = Q1_FormatDequantRow(w->gguf_type, raw + (size_t)n * row_bytes, w_row_tmp, K);
        if (st != Q1_OK)
            return st;
        float sum = 0.0f;
        for (uint32_t k = 0; k < K; k++)
            sum += x_f32[k] * w_row_tmp[k];
        acc_row[n] = sum;
    }
    return Q1_OK;
}

static void exec_row_float_weight(const Q1_SoftWeight* w,
                                  const uint8_t* in_row,
                                  Q1_DType in_dt,
                                  float* acc_row) {
    uint32_t N = w->out_features;
    uint32_t K = w->in_features;

    if (w->gguf_type == Q1_GGUF_TYPE_F32) {
        const float* wf = (const float*)w->packed_data;
        for (uint32_t n = 0; n < N; n++) {
            const float* wn = wf + (size_t)n * K;
            float sum = 0.0f;
            for (uint32_t k = 0; k < K; k++)
                sum += load_elem_f32(in_row, k, in_dt) * wn[k];
            acc_row[n] = sum;
        }
    } else if (w->gguf_type == Q1_GGUF_TYPE_BF16) {
        const uint16_t* wb = (const uint16_t*)w->packed_data;
        for (uint32_t n = 0; n < N; n++) {
            const uint16_t* wn = wb + (size_t)n * K;
            float sum = 0.0f;
            for (uint32_t k = 0; k < K; k++)
                sum += load_elem_f32(in_row, k, in_dt) * fast_bf16_to_f32(wn[k]);
            acc_row[n] = sum;
        }
    } else {
        const uint16_t* wh = (const uint16_t*)w->packed_data;
        for (uint32_t n = 0; n < N; n++) {
            const uint16_t* wn = wh + (size_t)n * K;
            float sum = 0.0f;
            for (uint32_t k = 0; k < K; k++)
                sum += load_elem_f32(in_row, k, in_dt) * q1_fp16_to_f32(wn[k]);
            acc_row[n] = sum;
        }
    }
}

Q1_Status Q1_SoftLinear(Q1_SoftScratch* scratch,
                        const Q1_SoftWeight* weight,
                        const void* input, Q1_DType in_dt, size_t in_stride,
                        void* output, Q1_DType out_dt, size_t out_stride,
                        uint32_t rows,
                        const Q1_SoftPostOp* post,
                        Q1_Perf* perf) {
    if (!scratch || !weight || !weight->packed_data || !input || !output || rows == 0u)
        return Q1_EINVAL;
    if (out_dt == Q1_DTYPE_I8 || Q1_DTypeSize(in_dt) == 0u || Q1_DTypeSize(out_dt) == 0u)
        return Q1_ENOTSUP;

    uint32_t N = weight->out_features;
    uint32_t K = weight->in_features;
    if (in_stride == 0u)
        in_stride = Q1_DefaultStride(K, in_dt);
    if (out_stride == 0u)
        out_stride = Q1_DefaultStride(N, out_dt);

    const uint8_t* in_base  = (const uint8_t*)input;
    uint8_t*       out_base = (uint8_t*)output;
    const uint8_t* aux_base = (post && post->fuse != Q1_SOFT_FUSE_NONE) ? (const uint8_t*)post->aux : NULL;
    size_t aux_stride = (post && post->aux_stride) ? post->aux_stride : Q1_DefaultStride(N, out_dt);

    Q1_ActQuant act_q = resolve_act_quant(weight->gguf_type, in_dt,
                                          post ? post->act_quant : Q1_ACT_QUANT_AUTO);
    Q1_SoftQuantMode qmode = post ? post->quant_mode : Q1_SOFT_QMODE_V4_BF16;

    if (weight->gguf_type == Q1_GGUF_TYPE_F32 ||
        weight->gguf_type == Q1_GGUF_TYPE_F16 ||
        weight->gguf_type == Q1_GGUF_TYPE_BF16) {
        Q1_Status st = ensure_scratch(scratch, 0u, 0u, (size_t)N);
        if (st != Q1_OK)
            return st;

        for (uint32_t m = 0; m < rows; m++) {
            const uint8_t* in_row  = in_base + (size_t)m * in_stride;
            uint8_t*       out_row = out_base + (size_t)m * out_stride;
            const uint8_t* aux_row = aux_base ? (aux_base + (size_t)m * aux_stride) : NULL;
            exec_row_float_weight(weight, in_row, in_dt, scratch->acc_buf);
            write_post_row(scratch->acc_buf, out_row, out_dt, N, post, aux_row);
        }
    } else if (weight->gguf_type == Q1_GGUF_TYPE_Q1_0) {
        if (act_q == Q1_ACT_QUANT_NONE) {
            Q1_Status st = ensure_scratch(scratch, 0u, 0u, (size_t)N);
            if (st != Q1_OK)
                return st;
            for (uint32_t m = 0; m < rows; m++) {
                const uint8_t* in_row  = in_base + (size_t)m * in_stride;
                uint8_t*       out_row = out_base + (size_t)m * out_stride;
                const uint8_t* aux_row = aux_base ? (aux_base + (size_t)m * aux_stride) : NULL;
                exec_row_q1_0_float(weight, in_row, in_dt, scratch->acc_buf);
                write_post_row(scratch->acc_buf, out_row, out_dt, N, post, aux_row);
            }
        } else {
            uint32_t act_g = (act_q == Q1_ACT_QUANT_Q8_G64) ? 64u : 128u;
            if (K % act_g != 0u)
                return Q1_EINVAL;
            uint32_t act_groups = K / act_g;
            int is_i8 = (act_q == Q1_ACT_QUANT_I8);

            Q1_Status st = ensure_scratch(scratch, (size_t)rows * K, (size_t)rows * act_groups, (size_t)N);
            if (st != Q1_OK)
                return st;

            for (uint32_t m = 0; m < rows; m++) {
                quantize_input_row(in_base + (size_t)m * in_stride, in_dt,
                                   K, act_g, is_i8, qmode,
                                   scratch->q_buf + (size_t)m * K,
                                   scratch->s_buf + (size_t)m * act_groups);
            }
            for (uint32_t m = 0; m < rows; m++) {
                const int8_t*  q_row   = scratch->q_buf + (size_t)m * K;
                const float*   s_row   = scratch->s_buf + (size_t)m * act_groups;
                uint8_t*       out_row = out_base + (size_t)m * out_stride;
                const uint8_t* aux_row = aux_base ? (aux_base + (size_t)m * aux_stride) : NULL;
                if (act_g == 64u)
                    exec_row_q1_0_g64(weight, q_row, s_row, scratch->acc_buf);
                else
                    exec_row_q1_0_g128(weight, q_row, s_row, is_i8, scratch->acc_buf);
                write_post_row(scratch->acc_buf, out_row, out_dt, N, post, aux_row);
            }
        }
    } else if (weight->gguf_type == Q1_GGUF_TYPE_Q4_0 ||
               weight->gguf_type == Q1_GGUF_TYPE_MXFP4 ||
               weight->gguf_type == Q1_GGUF_TYPE_Q8_0) {
        /* 通用量化权重：按指定激活粒度先执行量化反量化，再与反量化权重精确点积。 */
        uint32_t act_g = (act_q == Q1_ACT_QUANT_Q8_G64) ? 64u : 128u;
        if (act_q != Q1_ACT_QUANT_NONE && K % act_g != 0u)
            return Q1_EINVAL;
        uint32_t act_groups = (act_q == Q1_ACT_QUANT_NONE) ? 0u : (K / act_g);
        int is_i8 = (act_q == Q1_ACT_QUANT_I8);

        /* s_buf 复用为 [act_groups] + x_f32[K] + w_row[K] */
        size_t need_s = (size_t)act_groups + (size_t)K * 2u;
        Q1_Status st = ensure_scratch(scratch, (act_q == Q1_ACT_QUANT_NONE) ? 0u : (size_t)K,
                                      need_s, (size_t)N);
        if (st != Q1_OK)
            return st;

        float* x_f32 = scratch->s_buf + act_groups;
        float* w_tmp = x_f32 + K;

        for (uint32_t m = 0; m < rows; m++) {
            const uint8_t* in_row  = in_base + (size_t)m * in_stride;
            uint8_t*       out_row = out_base + (size_t)m * out_stride;
            const uint8_t* aux_row = aux_base ? (aux_base + (size_t)m * aux_stride) : NULL;

            if (act_q == Q1_ACT_QUANT_NONE) {
                for (uint32_t k = 0; k < K; k++)
                    x_f32[k] = load_elem_f32(in_row, k, in_dt);
            } else {
                quantize_input_row(in_row, in_dt, K, act_g, is_i8, qmode,
                                   scratch->q_buf, scratch->s_buf);
                for (uint32_t g = 0; g < act_groups; g++) {
                    float sa = scratch->s_buf[g];
                    for (uint32_t i = 0; i < act_g; i++)
                        x_f32[g * act_g + i] = (float)scratch->q_buf[g * act_g + i] * sa;
                }
            }

            st = exec_row_generic_quant(weight, x_f32, w_tmp, scratch->acc_buf);
            if (st != Q1_OK)
                return st;
            write_post_row(scratch->acc_buf, out_row, out_dt, N, post, aux_row);
        }
    } else {
        return Q1_ENOTSUP;
    }

    if (perf) {
        perf->matmul_ops++;
        perf->logical_macs += (uint64_t)rows * N * K;
    }
    return Q1_OK;
}
