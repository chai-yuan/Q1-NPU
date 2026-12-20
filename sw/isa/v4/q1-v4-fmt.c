#define _POSIX_C_SOURCE 200809L

#include "q1-v4-fmt.h"
#include "../../util/q1-fp.h"

#include <math.h>
#include <string.h>

/* ---------------- 静态格式规格表（严格对齐 hw/v4/QUANT_FORMATS.md） ---------------- */

static const Q1_V4WgtSpec g_v4_wgt_specs[] = {
    /* GGUF 映射格式 */
    { Q1_GGUF_TYPE_Q1_0,   "Q1_0",        Q1_V4_W_Q1,  Q1_V4_WG_128, 0u, Q1_V4_WGT_SUB_DATA,       1u, 1u, 128u, Q1_V4_CB_NONE,     Q1_ACT_QUANT_Q8_G128 },
    { Q1_GGUF_TYPE_PTQ1_0, "PTQ1_0",      Q1_V4_W_TQ1, Q1_V4_WG_128, 0u, Q1_V4_WGT_SUB_TQ1_PACKED, 2u, 1u,  64u, Q1_V4_CB_NONE,     Q1_ACT_QUANT_Q8_G128 },
    { Q1_GGUF_TYPE_TQ1_0,  "TQ1_0",       Q1_V4_W_TQ1, Q1_V4_WG_128, 0u, Q1_V4_WGT_SUB_TQ1_PACKED, 2u, 1u,  64u, Q1_V4_CB_NONE,     Q1_ACT_QUANT_Q8_G128 },
    { Q1_GGUF_TYPE_Q4_0,   "Q4_0",        Q1_V4_W_4B,  Q1_V4_WG_32,  0u, Q1_V4_WGT_SUB_DATA,       4u, 4u,  32u, Q1_V4_CB_INT4_Q4,  Q1_ACT_QUANT_Q8_G64  },
    { Q1_GGUF_TYPE_MXFP4,  "MXFP4",       Q1_V4_W_4B,  Q1_V4_WG_32,  1u, Q1_V4_WGT_SUB_DATA,       4u, 4u,  32u, Q1_V4_CB_MXFP4,    Q1_ACT_QUANT_Q8_G64  },

    /* 原生非 GGUF 格式（供 W2/W4/W8/KV8 与算子测试使用） */
    { UINT32_MAX,          "W2_G128",     Q1_V4_W_W2,  Q1_V4_WG_128, 0u, Q1_V4_WGT_SUB_DATA,       2u, 1u,  64u, Q1_V4_CB_W2_SYM,   Q1_ACT_QUANT_Q8_G128 },
    { UINT32_MAX,          "W2_G64",      Q1_V4_W_W2,  Q1_V4_WG_64,  0u, Q1_V4_WGT_SUB_DATA,       2u, 2u,  64u, Q1_V4_CB_W2_SYM,   Q1_ACT_QUANT_Q8_G64  },
    { UINT32_MAX,          "W4_Q4_G128",  Q1_V4_W_4B,  Q1_V4_WG_128, 0u, Q1_V4_WGT_SUB_DATA,       4u, 1u,  32u, Q1_V4_CB_INT4_Q4,  Q1_ACT_QUANT_Q8_G128 },
    { UINT32_MAX,          "W4_Q4_G64",   Q1_V4_W_4B,  Q1_V4_WG_64,  0u, Q1_V4_WGT_SUB_DATA,       4u, 2u,  32u, Q1_V4_CB_INT4_Q4,  Q1_ACT_QUANT_Q8_G64  },
    { UINT32_MAX,          "W4_SYM_G128", Q1_V4_W_4B,  Q1_V4_WG_128, 0u, Q1_V4_WGT_SUB_DATA,       4u, 1u,  32u, Q1_V4_CB_INT4_SYM, Q1_ACT_QUANT_Q8_G128 },
    { UINT32_MAX,          "W4_SYM_G64",  Q1_V4_W_4B,  Q1_V4_WG_64,  0u, Q1_V4_WGT_SUB_DATA,       4u, 2u,  32u, Q1_V4_CB_INT4_SYM, Q1_ACT_QUANT_Q8_G64  },
    { UINT32_MAX,          "W4_SYM_G32",  Q1_V4_W_4B,  Q1_V4_WG_32,  0u, Q1_V4_WGT_SUB_DATA,       4u, 4u,  32u, Q1_V4_CB_INT4_SYM, Q1_ACT_QUANT_Q8_G64  },
    { UINT32_MAX,          "W8_G128",     Q1_V4_W_W8,  Q1_V4_WG_128, 0u, Q1_V4_WGT_SUB_DATA,       8u, 1u,  16u, Q1_V4_CB_NONE,     Q1_ACT_QUANT_Q8_G128 },
    { UINT32_MAX,          "W8_G64",      Q1_V4_W_W8,  Q1_V4_WG_64,  0u, Q1_V4_WGT_SUB_DATA,       8u, 2u,  16u, Q1_V4_CB_NONE,     Q1_ACT_QUANT_Q8_G64  },
    { UINT32_MAX,          "KV8_G128",    Q1_V4_W_KV8, Q1_V4_WG_128, 1u, Q1_V4_WGT_SUB_DATA,       8u, 1u,  16u, Q1_V4_CB_NONE,     Q1_ACT_QUANT_Q8_G128 },
    { UINT32_MAX,          "KV8_G64",     Q1_V4_W_KV8, Q1_V4_WG_64,  1u, Q1_V4_WGT_SUB_DATA,       8u, 2u,  16u, Q1_V4_CB_NONE,     Q1_ACT_QUANT_Q8_G64  }
};

static const Q1_V4ActSpec g_v4_act_specs[] = {
    { Q1_ACT_QUANT_I8,      "INT8",    Q1_V4_ACT_FMT_INT8,    0u, 128u, 128u },
    { Q1_ACT_QUANT_Q8_G128, "Q8_G128", Q1_V4_ACT_FMT_Q8_G128, 0u, 128u, 144u },
    { Q1_ACT_QUANT_Q8_G64,  "Q8_G64",  Q1_V4_ACT_FMT_Q8_G64,  1u,  64u, 144u }
};

/* ---------------- 查表与组合校验 ---------------- */

const Q1_V4WgtSpec* q1_v4_wgt_spec_from_gguf(uint32_t gguf_type) {
    if (gguf_type == UINT32_MAX)
        return NULL;
    size_t n = sizeof(g_v4_wgt_specs) / sizeof(g_v4_wgt_specs[0]);
    for (size_t i = 0; i < n; i++) {
        if (g_v4_wgt_specs[i].gguf_type == gguf_type)
            return &g_v4_wgt_specs[i];
    }
    return NULL;
}

const Q1_V4WgtSpec* q1_v4_wgt_spec_native(uint32_t hw_fmt, uint32_t hw_grp,
                                          uint32_t scale_bf16, Q1_V4CodebookId cb) {
    size_t n = sizeof(g_v4_wgt_specs) / sizeof(g_v4_wgt_specs[0]);
    for (size_t i = 0; i < n; i++) {
        const Q1_V4WgtSpec* s = &g_v4_wgt_specs[i];
        if (s->hw_fmt == hw_fmt && s->hw_grp == hw_grp &&
            s->scale_bf16 == scale_bf16 && s->codebook == cb) {
            return s;
        }
    }
    return NULL;
}

const Q1_V4WgtSpec* q1_v4_wgt_spec_w8(uint32_t hw_grp) {
    return q1_v4_wgt_spec_native(Q1_V4_W_W8, hw_grp, 0u, Q1_V4_CB_NONE);
}

const Q1_V4WgtSpec* q1_v4_wgt_spec_kv8(uint32_t hw_grp) {
    return q1_v4_wgt_spec_native(Q1_V4_W_KV8, hw_grp, 1u, Q1_V4_CB_NONE);
}

const Q1_V4ActSpec* q1_v4_act_spec(Q1_ActQuant quant) {
    size_t n = sizeof(g_v4_act_specs) / sizeof(g_v4_act_specs[0]);
    for (size_t i = 0; i < n; i++) {
        if (g_v4_act_specs[i].quant == quant)
            return &g_v4_act_specs[i];
    }
    return NULL;
}

int q1_v4_combo_valid(const Q1_V4WgtSpec* w, const Q1_V4ActSpec* a) {
    if (!w || !a)
        return 0;
    if (a->hw_load_fmt > Q1_V4_ACT_FMT_Q8_G64)
        return 0;
    switch (w->hw_fmt) {
    case Q1_V4_W_Q1:
    case Q1_V4_W_TQ1:
        return w->hw_grp == Q1_V4_WG_128;
    case Q1_V4_W_W2:
        return (w->hw_grp == Q1_V4_WG_128 || w->hw_grp == Q1_V4_WG_64) &&
               w->codebook != Q1_V4_CB_NONE && w->codebook != Q1_V4_CB_UNKNOWN;
    case Q1_V4_W_4B:
        return (w->hw_grp == Q1_V4_WG_128 || w->hw_grp == Q1_V4_WG_64 || w->hw_grp == Q1_V4_WG_32) &&
               w->codebook != Q1_V4_CB_NONE && w->codebook != Q1_V4_CB_UNKNOWN;
    case Q1_V4_W_I8:
        return w->hw_grp == Q1_V4_WG_128 || w->hw_grp == Q1_V4_WG_64;
    default:
        return 0;
    }
}

const Q1_V4ActSpec* q1_v4_resolve_act_spec(const Q1_V4WgtSpec* w, Q1_ActQuant req) {
    if (!w)
        return NULL;
    Q1_ActQuant eff = (req == Q1_ACT_QUANT_AUTO) ? w->default_act : req;
    const Q1_V4ActSpec* a = q1_v4_act_spec(eff);
    return q1_v4_combo_valid(w, a) ? a : NULL;
}

Q1_V4Insn q1_v4_codebook_insn(Q1_V4CodebookId cb, uint32_t pop_mask, uint32_t push_mask) {
    static const int8_t k_w2_sym[4]   = { -3, -1, 1, 3 };
    static const int8_t k_int4_q4[16] = { -8, -7, -6, -5, -4, -3, -2, -1,
                                           0,  1,  2,  3,  4,  5,  6,  7 };
    static const int8_t k_mxfp4[16]   = {  0,  1,  2,  3,  4,  6,  8, 12,
                                           0, -1, -2, -3, -4, -6, -8, -12 };
    static const int8_t k_int4_sym[16] = { 0,  1,  2,  3,  4,  5,  6,  7,
                                           0, -7, -6, -5, -4, -3, -2, -1 };
    switch (cb) {
    case Q1_V4_CB_W2_SYM:
        return q1_v4_codebook_radix3_from_ints(pop_mask, push_mask, k_w2_sym, 4u, 2u, 0);
    case Q1_V4_CB_INT4_Q4:
        return q1_v4_codebook_radix3_from_ints(pop_mask, push_mask, k_int4_q4, 16u, 3u, 0);
    case Q1_V4_CB_MXFP4:
        return q1_v4_codebook_radix3_from_ints(pop_mask, push_mask, k_mxfp4, 16u, 3u, -1);
    case Q1_V4_CB_INT4_SYM:
        return q1_v4_codebook_radix3_from_ints(pop_mask, push_mask, k_int4_sym, 16u, 3u, 0);
    default: {
        Q1_V4Insn zero = { 0u, 0u };
        return zero;
    }
    }
}

/* ---------------- 几何尺寸计算 ---------------- */

size_t q1_v4_act_row_bytes(const Q1_V4ActSpec* a, uint32_t k) {
    if (!a || k == 0u || (k % 128u) != 0u)
        return 0u;
    size_t raw = (size_t)(k / 128u) * a->block128_bytes;
    return Q1_ALIGN_UP(raw, Q1_V4_DMA_ALIGN);
}

uint32_t q1_v4_wgt_data_row_beats(const Q1_V4WgtSpec* w, uint32_t n_tile) {
    if (!w || n_tile == 0u || (n_tile % 4u) != 0u)
        return 0u;
    if (w->load_sub_fmt == Q1_V4_WGT_SUB_TQ1_PACKED)
        return q1_v4_tq1_packed_beats(n_tile);
    return n_tile;
}

uint32_t q1_v4_wgt_scale_row_beats(uint32_t n_tile) {
    if (n_tile == 0u || (n_tile % 4u) != 0u)
        return 0u;
    return (n_tile + 7u) / 8u;
}

Q1_Status q1_v4_wgt_tile_bytes(const Q1_V4WgtSpec* w, uint32_t k, uint32_t n_tile,
                               size_t* out_data_bytes, size_t* out_scale_bytes) {
    if (!w || k == 0u || (k % 128u) != 0u || n_tile == 0u || (n_tile % 4u) != 0u)
        return Q1_EINVAL;
    uint32_t k_blocks = k / 128u;
    size_t total_words  = (size_t)k_blocks * w->words_per_k128 * n_tile;
    size_t total_groups = (size_t)k_blocks * w->scales_per_k128 * (n_tile / 4u);

    size_t data_bytes;
    if (w->load_sub_fmt == Q1_V4_WGT_SUB_TQ1_PACKED) {
        if (total_words > UINT32_MAX / 13u)
            return Q1_EINVAL;
        data_bytes = (size_t)q1_v4_tq1_packed_beats((uint32_t)total_words) * 16u;
    } else {
        data_bytes = total_words * 16u;
    }
    size_t scale_bytes = Q1_ALIGN_UP(total_groups * 8u, Q1_V4_DMA_ALIGN);

    if (out_data_bytes)  *out_data_bytes  = data_bytes;
    if (out_scale_bytes) *out_scale_bytes = scale_bytes;
    return Q1_OK;
}

/* ---------------- 离线/在线 DDR 打包器 ---------------- */

static inline uint16_t e8m0_to_bf16(uint8_t e) {
    if (e == 0u)
        return 0x0040u; /* BF16 subnormal 2^-127 */
    if (e == 255u)
        return 0x7FC0u; /* qNaN */
    return (uint16_t)((uint16_t)e << 7);
}

/* 将 GGUF 32 元素拆半字节 (lo=0..15, hi=16..31) 理顺为连续小端半字节 (16 B)。 */
static void untangle_ggml_32_nibbles(const uint8_t src[16], uint8_t dst[16]) {
    for (uint32_t j = 0u; j < 8u; j++) {
        uint8_t e0 = src[2u * j + 0u] & 0x0Fu;
        uint8_t e1 = src[2u * j + 1u] & 0x0Fu;
        dst[j] = (uint8_t)(e0 | (e1 << 4));
    }
    for (uint32_t j = 0u; j < 8u; j++) {
        uint8_t e0 = src[2u * j + 0u] >> 4;
        uint8_t e1 = src[2u * j + 1u] >> 4;
        dst[8u + j] = (uint8_t)(e0 | (e1 << 4));
    }
}

Q1_Status q1_v4_pack_wgt_tile(const Q1_V4WgtSpec* w, const void* gguf_raw,
                              uint32_t k, uint32_t n_total, uint32_t n_off, uint32_t n_tile,
                              uint8_t* dst_data, uint8_t* dst_scale) {
    if (!w || !gguf_raw || !dst_data || !dst_scale)
        return Q1_EINVAL;
    if (k == 0u || (k % 128u) != 0u || n_tile == 0u || (n_tile % 4u) != 0u)
        return Q1_EINVAL;
    if (n_off > n_total || n_tile > n_total - n_off)
        return Q1_EINVAL;

    size_t data_bytes = 0u, scale_bytes = 0u;
    Q1_Status st = q1_v4_wgt_tile_bytes(w, k, n_tile, &data_bytes, &scale_bytes);
    if (st != Q1_OK)
        return st;
    memset(dst_data, 0, data_bytes);
    memset(dst_scale, 0, scale_bytes);

    uint32_t k_blocks = k / 128u;
    const uint8_t* src = (const uint8_t*)gguf_raw;

    if (w->gguf_type == Q1_GGUF_TYPE_Q1_0) {
        size_t src_row_bytes = (size_t)k_blocks * 18u;
        for (uint32_t col = 0u; col < n_tile; col++) {
            const uint8_t* row = src + (size_t)(n_off + col) * src_row_bytes;
            for (uint32_t kb = 0u; kb < k_blocks; kb++) {
                const uint8_t* blk = row + (size_t)kb * 18u;
                uint16_t raw_s = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                q1_v4_put_wgt_scale(dst_scale, n_tile, kb, col, raw_s);
                q1_v4_put_wgt_data_word(dst_data, n_tile, kb, col, blk + 2u);
            }
        }
        return Q1_OK;
    }

    if (w->gguf_type == Q1_GGUF_TYPE_Q4_0) {
        uint32_t g32_per_row = k / 32u;
        size_t src_row_bytes = (size_t)g32_per_row * 18u;
        for (uint32_t col = 0u; col < n_tile; col++) {
            const uint8_t* row = src + (size_t)(n_off + col) * src_row_bytes;
            for (uint32_t g = 0u; g < g32_per_row; g++) {
                const uint8_t* blk = row + (size_t)g * 18u;
                uint16_t raw_s = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                uint8_t word16[16];
                untangle_ggml_32_nibbles(blk + 2u, word16);
                q1_v4_put_wgt_scale(dst_scale, n_tile, g, col, raw_s);
                q1_v4_put_wgt_data_word(dst_data, n_tile, g, col, word16);
            }
        }
        return Q1_OK;
    }

    if (w->gguf_type == Q1_GGUF_TYPE_MXFP4) {
        uint32_t g32_per_row = k / 32u;
        size_t src_row_bytes = (size_t)g32_per_row * 17u;
        for (uint32_t col = 0u; col < n_tile; col++) {
            const uint8_t* row = src + (size_t)(n_off + col) * src_row_bytes;
            for (uint32_t g = 0u; g < g32_per_row; g++) {
                const uint8_t* blk = row + (size_t)g * 17u;
                uint16_t raw_s = e8m0_to_bf16(blk[0]);
                uint8_t word16[16];
                untangle_ggml_32_nibbles(blk + 1u, word16);
                q1_v4_put_wgt_scale(dst_scale, n_tile, g, col, raw_s);
                q1_v4_put_wgt_data_word(dst_data, n_tile, g, col, word16);
            }
        }
        return Q1_OK;
    }

    /* PTQ1_0 / TQ1_0 待真实模型文件真值验证后再开启打包。 */
    return Q1_ENOTSUP;
}

static inline float read_scalar_f32(const uint8_t* row, uint32_t idx, Q1_DType dt) {
    if (dt == Q1_DTYPE_F32)
        return ((const float*)row)[idx];
    if (dt == Q1_DTYPE_I8)
        return (float)((const int8_t*)row)[idx];
    uint16_t raw = ((const uint16_t*)row)[idx];
    if (dt == Q1_DTYPE_BF16) {
        uint32_t bits = (uint32_t)raw << 16;
        float f;
        memcpy(&f, &bits, sizeof f);
        return f;
    }
    return q1_fp16_to_f32(raw);
}

static void quantize_slice_bf16(const uint8_t* src_row, Q1_DType src_dt,
                                uint32_t base_k, uint32_t count,
                                int8_t* out_qs, uint16_t* out_scale_bf16) {
    float absmax = 0.0f;
    for (uint32_t i = 0u; i < count; i++) {
        float v = fabsf(read_scalar_f32(src_row, base_k + i, src_dt));
        if (v > absmax)
            absmax = v;
    }
    if (!(absmax > 0.0f)) {
        memset(out_qs, 0, count);
        *out_scale_bf16 = 0u;
        return;
    }

    uint16_t s_bf16 = q1_f32_to_bf16(absmax / 127.0f);
    float s_val = q1_bf16_to_f32(s_bf16);
    if (!(s_val > 0.0f)) {
        memset(out_qs, 0, count);
        *out_scale_bf16 = 0u;
        return;
    }

    float inv_s = 1.0f / s_val;
    for (uint32_t i = 0u; i < count; i++) {
        float v = read_scalar_f32(src_row, base_k + i, src_dt) * inv_s;
        int32_t qi = (int32_t)roundf(v);
        if (qi > 127)  qi = 127;
        if (qi < -127) qi = -127;
        out_qs[i] = (int8_t)qi;
    }
    *out_scale_bf16 = s_bf16;
}

Q1_Status q1_v4_pack_act_rows(const Q1_V4ActSpec* a,
                              const void* src, Q1_DType src_dt, size_t src_stride,
                              uint8_t* dst, size_t dst_stride,
                              uint32_t rows, uint32_t k) {
    if (!a || !src || !dst || rows == 0u || k == 0u || (k % 128u) != 0u)
        return Q1_EINVAL;
    if (Q1_DTypeSize(src_dt) == 0u)
        return Q1_ENOTSUP;

    size_t min_dst = q1_v4_act_row_bytes(a, k);
    if (src_stride == 0u)
        src_stride = Q1_RowBytes(k, src_dt);
    if (dst_stride == 0u)
        dst_stride = min_dst;
    if (dst_stride < min_dst || (dst_stride % Q1_V4_DMA_ALIGN) != 0u)
        return Q1_EINVAL;

    uint32_t k_blocks = k / 128u;
    const uint8_t* src_base = (const uint8_t*)src;

    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t* srow = src_base + (size_t)r * src_stride;
        uint8_t*       drow = dst + (size_t)r * dst_stride;

        for (uint32_t kb = 0u; kb < k_blocks; kb++) {
            int8_t qs[128];
            uint16_t s0 = 0u, s1 = 0u;

            if (a->hw_load_fmt == Q1_V4_ACT_FMT_INT8) {
                for (uint32_t i = 0u; i < 128u; i++) {
                    int32_t qi = (src_dt == Q1_DTYPE_I8)
                               ? (int32_t)((const int8_t*)srow)[kb * 128u + i]
                               : (int32_t)roundf(read_scalar_f32(srow, kb * 128u + i, src_dt));
                    if (qi > 127)  qi = 127;
                    if (qi < -127) qi = -127;
                    qs[i] = (int8_t)qi;
                }
            } else if (a->hw_load_fmt == Q1_V4_ACT_FMT_Q8_G128) {
                quantize_slice_bf16(srow, src_dt, kb * 128u, 128u, qs, &s0);
            } else if (a->hw_load_fmt == Q1_V4_ACT_FMT_Q8_G64) {
                quantize_slice_bf16(srow, src_dt, kb * 128u,        64u, qs,        &s0);
                quantize_slice_bf16(srow, src_dt, kb * 128u + 64u,  64u, qs + 64u,  &s1);
            } else {
                return Q1_EINVAL;
            }

            Q1_Status st = q1_v4_put_act_block(drow, a->hw_load_fmt, k_blocks, 0u, kb, s0, s1, qs);
            if (st != Q1_OK)
                return st;
        }
    }
    return Q1_OK;
}
