#define _POSIX_C_SOURCE 200809L

#include "q1-format.h"
#include "q1-fp.h"

#include <string.h>

/* ---------------- 内联位转换 ---------------- */

static inline float fast_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* OCP E8M0 缩放因子乘 0.5（对应 GGML ggml_e8m0_to_fp32_half，配合 2x 整数 E2M1 码表）。 */
static inline float e8m0_to_f32_half(uint8_t x) {
    uint32_t bits;
    if (x < 2u)
        bits = 0x00200000u << x;
    else
        bits = (uint32_t)(x - 1u) << 23;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

/* ---------------- 各格式行反量化实现 ---------------- */

static void dequant_row_f32(const void* src, float* dst, uint32_t cols) {
    memcpy(dst, src, (size_t)cols * sizeof(float));
}

static void dequant_row_f16(const void* src, float* dst, uint32_t cols) {
    const uint16_t* s = (const uint16_t*)src;
    for (uint32_t i = 0; i < cols; i++)
        dst[i] = q1_fp16_to_f32(s[i]);
}

static void dequant_row_bf16(const void* src, float* dst, uint32_t cols) {
    const uint16_t* s = (const uint16_t*)src;
    for (uint32_t i = 0; i < cols; i++)
        dst[i] = fast_bf16_to_f32(s[i]);
}

static void dequant_row_q1_0(const void* src, float* dst, uint32_t cols) {
    const uint8_t* p = (const uint8_t*)src;
    uint32_t groups = cols / 128u;
    for (uint32_t g = 0; g < groups; g++) {
        const uint8_t* blk = p + (size_t)g * 18u;
        uint16_t raw_s = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float s = q1_fp16_to_f32(raw_s);
        const uint8_t* bits = blk + 2u;
        float* out_g = dst + (size_t)g * 128u;
        for (uint32_t b = 0; b < 16u; b++) {
            uint8_t byte = bits[b];
            float* q = out_g + (b << 3);
            q[0] = (byte & 0x01u) ? s : -s;
            q[1] = (byte & 0x02u) ? s : -s;
            q[2] = (byte & 0x04u) ? s : -s;
            q[3] = (byte & 0x08u) ? s : -s;
            q[4] = (byte & 0x10u) ? s : -s;
            q[5] = (byte & 0x20u) ? s : -s;
            q[6] = (byte & 0x40u) ? s : -s;
            q[7] = (byte & 0x80u) ? s : -s;
        }
    }
}

static void dequant_row_q4_0(const void* src, float* dst, uint32_t cols) {
    const uint8_t* p = (const uint8_t*)src;
    uint32_t groups = cols / 32u;
    for (uint32_t g = 0; g < groups; g++) {
        const uint8_t* blk = p + (size_t)g * 18u;
        uint16_t raw_s = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float s = q1_fp16_to_f32(raw_s);
        const uint8_t* qs = blk + 2u;
        float* out_g = dst + (size_t)g * 32u;
        for (uint32_t j = 0; j < 16u; j++) {
            int lo = (int)(qs[j] & 0x0Fu) - 8;
            int hi = (int)(qs[j] >> 4) - 8;
            out_g[j]       = (float)lo * s;
            out_g[j + 16u] = (float)hi * s;
        }
    }
}

static void dequant_row_q8_0(const void* src, float* dst, uint32_t cols) {
    const uint8_t* p = (const uint8_t*)src;
    uint32_t groups = cols / 32u;
    for (uint32_t g = 0; g < groups; g++) {
        const uint8_t* blk = p + (size_t)g * 34u;
        uint16_t raw_s = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float s = q1_fp16_to_f32(raw_s);
        const int8_t* qs = (const int8_t*)(blk + 2u);
        float* out_g = dst + (size_t)g * 32u;
        for (uint32_t j = 0; j < 32u; j++)
            out_g[j] = (float)qs[j] * s;
    }
}

static void dequant_row_mxfp4(const void* src, float* dst, uint32_t cols) {
    static const int8_t k_e2m1_2x[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    const uint8_t* p = (const uint8_t*)src;
    uint32_t groups = cols / 32u;
    for (uint32_t g = 0; g < groups; g++) {
        const uint8_t* blk = p + (size_t)g * 17u;
        float s = e8m0_to_f32_half(blk[0]);
        const uint8_t* qs = blk + 1u;
        float* out_g = dst + (size_t)g * 32u;
        for (uint32_t j = 0; j < 16u; j++) {
            out_g[j]       = (float)k_e2m1_2x[qs[j] & 0x0Fu] * s;
            out_g[j + 16u] = (float)k_e2m1_2x[qs[j] >> 4]    * s;
        }
    }
}

/* ---------------- 格式 Trait 注册表（单一事实来源） ---------------- */

typedef struct {
    Q1_FormatInfo info;
    void (*dequant_row)(const void* src, float* dst, uint32_t cols);
} FormatTraitEntry;

/*
 * TQ1_0 / PTQ1_0 暂保留 Trait 几何规格（支持 GGUF 索引解析与字节数计算），
 * 行反量化待真实模型真值验证时再接入，避免盲测猜测位序。
 */
static const FormatTraitEntry g_format_traits[] = {
    { { Q1_GGUF_TYPE_F32,    "F32",    1u,   4u,  0 }, dequant_row_f32   },
    { { Q1_GGUF_TYPE_F16,    "F16",    1u,   2u,  0 }, dequant_row_f16   },
    { { Q1_GGUF_TYPE_Q4_0,   "Q4_0",   32u,  18u, 1 }, dequant_row_q4_0  },
    { { Q1_GGUF_TYPE_Q8_0,   "Q8_0",   32u,  34u, 1 }, dequant_row_q8_0  },
    { { Q1_GGUF_TYPE_BF16,   "BF16",   1u,   2u,  0 }, dequant_row_bf16  },
    { { Q1_GGUF_TYPE_TQ1_0,  "TQ1_0",  256u, 54u, 1 }, NULL              },
    { { Q1_GGUF_TYPE_MXFP4,  "MXFP4",  32u,  17u, 1 }, dequant_row_mxfp4 },
    { { Q1_GGUF_TYPE_Q1_0,   "Q1_0",   128u, 18u, 1 }, dequant_row_q1_0  },
    { { Q1_GGUF_TYPE_PTQ1_0, "PTQ1_0", 128u, 28u, 1 }, NULL              }
};

static const FormatTraitEntry* find_trait(uint32_t gguf_type) {
    size_t count = sizeof(g_format_traits) / sizeof(g_format_traits[0]);
    for (size_t i = 0; i < count; i++) {
        if (g_format_traits[i].info.type == gguf_type)
            return &g_format_traits[i];
    }
    return NULL;
}

const Q1_FormatInfo* Q1_FormatFind(uint32_t gguf_type) {
    const FormatTraitEntry* e = find_trait(gguf_type);
    return e ? &e->info : NULL;
}

const char* Q1_FormatName(uint32_t gguf_type) {
    const FormatTraitEntry* e = find_trait(gguf_type);
    return e ? e->info.name : "UNKNOWN";
}

Q1_Status Q1_FormatRowBytes(uint32_t gguf_type, uint64_t cols, size_t* out_bytes) {
    if (!out_bytes)
        return Q1_EINVAL;
    const FormatTraitEntry* e = find_trait(gguf_type);
    if (!e)
        return Q1_ENOTSUP;
    uint32_t gs = e->info.group_size;
    uint32_t bb = e->info.block_bytes;
    if (cols % gs != 0u)
        return Q1_EINVAL;
    uint64_t blocks = cols / gs;
    if (blocks > UINT64_MAX / bb)
        return Q1_EINVAL;
    uint64_t bytes = blocks * bb;
    if (bytes > SIZE_MAX)
        return Q1_EINVAL;
    *out_bytes = (size_t)bytes;
    return Q1_OK;
}

Q1_Status Q1_FormatTensorBytes(uint32_t gguf_type, const uint64_t* dims, uint32_t rank, size_t* out_bytes) {
    if (!dims || rank == 0u || !out_bytes)
        return Q1_EINVAL;
    const FormatTraitEntry* e = find_trait(gguf_type);
    if (!e)
        return Q1_ENOTSUP;

    uint64_t elems = 1u;
    for (uint32_t d = 0; d < rank; d++) {
        if (dims[d] == 0u || elems > UINT64_MAX / dims[d])
            return Q1_EINVAL;
        elems *= dims[d];
    }

    uint32_t gs = e->info.group_size;
    uint32_t bb = e->info.block_bytes;
    if (dims[0] % gs != 0u || elems % gs != 0u)
        return Q1_EINVAL;

    uint64_t blocks = elems / gs;
    if (blocks > UINT64_MAX / bb)
        return Q1_EINVAL;
    uint64_t bytes = blocks * bb;
    if (bytes > SIZE_MAX)
        return Q1_EINVAL;
    *out_bytes = (size_t)bytes;
    return Q1_OK;
}

Q1_Status Q1_FormatDequantRow(uint32_t gguf_type, const void* src, float* dst, uint32_t cols) {
    if (!src || !dst)
        return Q1_EINVAL;
    const FormatTraitEntry* e = find_trait(gguf_type);
    if (!e || !e->dequant_row)
        return Q1_ENOTSUP;
    if (cols % e->info.group_size != 0u)
        return Q1_EINVAL;
    e->dequant_row(src, dst, cols);
    return Q1_OK;
}
