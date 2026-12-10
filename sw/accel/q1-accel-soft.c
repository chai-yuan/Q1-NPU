#define _POSIX_C_SOURCE 200809L

#include "q1-accel-internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define SOFT_TILE_M 128u
#define SOFT_TILE_N 128u
#define SOFT_TILE_K 128u

/* 每组最大字节数（支持 G=64 -> 8B 与 G=128 -> 16B）。 */
#define SOFT_MAX_GRP_BYTES 16u
/* 输出通道数 >= 该阈值时启用 8-bit 预计算 LUT（更少查表次数），否则用 4-bit LUT（极低建表开销）。 */
#define SOFT_LUT8_MIN_N    32u

struct q1_device {
    Q1_DeviceHeader hdr;
    size_t weight_count;
    size_t buffer_count;
    size_t cmd_count;
    Q1_Perf perf;

    /* 设备私有工作缓存，推理热路径复用，零动态分配。 */
    int8_t* q_scratch;
    float* scale_scratch;
    float* acc_scratch;
    size_t scratch_elems;
    size_t scratch_groups;
    size_t scratch_acc;
};

struct q1_weight {
    Q1_ObjHeader hdr;
    Q1_Device owner;
    Q1_WeightFormat format;
    uint32_t n;
    uint32_t k;
    uint32_t group_size;
    uint32_t groups;
    /*
     * 按 [groups][n][grp_bytes] 与 [groups][n] 排布：
     * 按组 g 扫全部输出通道 n 时完全连续顺序访存，最大化 L1/L2 预取效率，
     * 同时让当前组的 8-bit LUT（<= 8 KiB）常驻 L1d Cache。
     */
    uint8_t* bits;
    float* scales;
};

struct q1_buffer {
    Q1_ObjHeader hdr;
    Q1_Device owner;
    size_t bytes;
    void* data;
};

typedef struct {
    Q1_Weight weight;
    Q1_View input;
    Q1_View output;
    size_t in_stride;
    size_t out_stride;
    uint32_t rows;
    int has_epilogue;
    Q1_Epilogue epilogue;
} SoftOp;

struct q1_cmd {
    Q1_ObjHeader hdr;
    Q1_Device owner;
    SoftOp* ops;
    size_t count;
    size_t cap;
    int compiled;
};

static void* aligned_malloc(size_t bytes) {
    size_t alloc_bytes = Q1_ALIGN_UP(bytes ? bytes : 1u, Q1_ALIGN);
    void* ptr = NULL;
    if (posix_memalign(&ptr, Q1_ALIGN, alloc_bytes) != 0)
        return NULL;
    return ptr;
}

static Q1_Status ensure_scratch(Q1_Device dev, uint32_t rows, uint32_t k, uint32_t groups, uint32_t n) {
    size_t need_elems  = (size_t)rows * k;
    size_t need_groups = (size_t)rows * groups;
    size_t need_acc    = (size_t)rows * n;

    if (need_elems > dev->scratch_elems) {
        int8_t* new_q = malloc(need_elems * sizeof(int8_t));
        if (!new_q)
            return Q1_ENOMEM;
        free(dev->q_scratch);
        dev->q_scratch     = new_q;
        dev->scratch_elems = need_elems;
    }
    if (need_groups > dev->scratch_groups) {
        float* new_scales = malloc(need_groups * sizeof(float));
        if (!new_scales)
            return Q1_ENOMEM;
        free(dev->scale_scratch);
        dev->scale_scratch  = new_scales;
        dev->scratch_groups = need_groups;
    }
    if (need_acc > dev->scratch_acc) {
        float* new_acc = malloc(need_acc * sizeof(float));
        if (!new_acc)
            return Q1_ENOMEM;
        free(dev->acc_scratch);
        dev->acc_scratch = new_acc;
        dev->scratch_acc = need_acc;
    }
    return Q1_OK;
}

/* 内联 BF16 精确位转换（IEEE-754 RNE），避免热循环跨编译单元调用。 */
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

static inline float apply_act_f32(float x, Q1_ActType act) {
    switch (act) {
    case Q1_ACT_RELU:
        return x > 0.0f ? x : 0.0f;
    case Q1_ACT_SILU:
        return x / (1.0f + expf(-x));
    case Q1_ACT_GELU:
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    default:
        return x;
    }
}

/* 构建 4 个 int8 激活对应的 16 项符号和表（bit=1 为 +1，bit=0 为 -1）。 */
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

/* 构建 8 个 int8 激活对应的 256 项符号和表（内层 16 元素连续加法利于编译器自动向量化）。 */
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

/* 8-bit LUT 分组点积（G=128 仅需 16 次查表累加，零乘法、零移位）。 */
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

static inline int32_t dot_lut4_generic(const uint8_t* w,
                                       const int16_t* lut,
                                       uint32_t grp_bytes) {
    int32_t acc = 0;
    for (uint32_t b = 0; b < grp_bytes; b++) {
        uint8_t byte = w[b];
        acc += (int32_t)lut[(size_t)(b * 2u) * 16u + (byte & 0x0Fu)] +
               (int32_t)lut[(size_t)(b * 2u + 1u) * 16u + (byte >> 4)];
    }
    return acc;
}

/* 对单行激活执行全部 groups 的分组点积并写入融合 Epilogue 后的输出。 */
static void compute_row_soft(const SoftOp* op,
                             const int8_t* q_row,
                             const float* s_row,
                             float* acc_row,
                             uint8_t* out_row,
                             int is_i8,
                             const uint8_t* scale_base,
                             const uint8_t* bias_base,
                             const uint8_t* aux_row) {
    Q1_Weight w = op->weight;
    uint32_t N = w->n;
    uint32_t G = w->group_size;
    uint32_t groups = w->groups;
    uint32_t grp_bytes = G >> 3;
    size_t grp_bits_stride = (size_t)N * grp_bytes;

    memset(acc_row, 0, (size_t)N * sizeof(float));

    if (N >= SOFT_LUT8_MIN_N && (grp_bytes == 16u || grp_bytes == 8u)) {
        int16_t lut8[SOFT_MAX_GRP_BYTES * 256u];

        for (uint32_t g = 0; g < groups; g++) {
            float sa = is_i8 ? 1.0f : s_row[g];
            if (!is_i8 && sa == 0.0f)
                continue;

            const int8_t* qg = q_row + (size_t)g * G;
            for (uint32_t b = 0; b < grp_bytes; b++)
                build_lut8_one(qg + ((size_t)b << 3), lut8 + (size_t)b * 256u);

            const uint8_t* wb = w->bits + (size_t)g * grp_bits_stride;
            const float*   ws = w->scales + (size_t)g * N;

            uint32_t n = 0;
            if (grp_bytes == 16u) {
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
            } else {
                for (; n + 4u <= N; n += 4u) {
                    const uint8_t* w0 = wb + (size_t)n * 8u;
                    int32_t d0 = dot_lut8_g64(w0,       lut8);
                    int32_t d1 = dot_lut8_g64(w0 + 8u,  lut8);
                    int32_t d2 = dot_lut8_g64(w0 + 16u, lut8);
                    int32_t d3 = dot_lut8_g64(w0 + 24u, lut8);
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
                    int32_t d = dot_lut8_g64(wb + (size_t)n * 8u, lut8);
                    acc_row[n] += is_i8 ? ((float)d * ws[n]) : (((float)d * ws[n]) * sa);
                }
            }
        }
    } else {
        int16_t lut4[SOFT_MAX_GRP_BYTES * 2u * 16u];

        for (uint32_t g = 0; g < groups; g++) {
            float sa = is_i8 ? 1.0f : s_row[g];
            if (!is_i8 && sa == 0.0f)
                continue;

            const int8_t* qg = q_row + (size_t)g * G;
            for (uint32_t b = 0; b < grp_bytes; b++) {
                build_lut4_one(qg + ((size_t)b << 3),      lut4 + (size_t)(b * 2u) * 16u);
                build_lut4_one(qg + ((size_t)b << 3) + 4u, lut4 + (size_t)(b * 2u + 1u) * 16u);
            }

            const uint8_t* wb = w->bits + (size_t)g * grp_bits_stride;
            const float*   ws = w->scales + (size_t)g * N;
            for (uint32_t n = 0; n < N; n++) {
                int32_t d = dot_lut4_generic(wb + (size_t)n * grp_bytes, lut4, grp_bytes);
                acc_row[n] += is_i8 ? ((float)d * ws[n]) : (((float)d * ws[n]) * sa);
            }
        }
    }

    /* 融合 Epilogue 写出：直接在寄存器 FP32 上完成后处理，消除二次内存读写与格式往返。 */
    Q1_DType out_dt = op->output.dtype;
    if (!op->has_epilogue) {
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
    } else {
        const Q1_Epilogue* ep = &op->epilogue;
        Q1_ActType act = ep->act;
        Q1_FuseOp fuse = ep->fuse;
        for (uint32_t n = 0; n < N; n++) {
            float v = acc_row[n];
            if (scale_base)
                v *= load_elem_f32(scale_base, n, out_dt);
            if (bias_base)
                v += load_elem_f32(bias_base, n, out_dt);
            if (act != Q1_ACT_NONE)
                v = apply_act_f32(v, act);
            if (fuse == Q1_FUSE_ADD)
                v += load_elem_f32(aux_row, n, out_dt);
            else if (fuse == Q1_FUSE_MUL)
                v *= load_elem_f32(aux_row, n, out_dt);
            store_elem_f32(out_row, n, out_dt, v);
        }
    }
}

static Q1_Status execute_soft_op(Q1_Device dev, const SoftOp* op) {
    Q1_Weight w = op->weight;
    uint32_t M = op->rows;
    uint32_t N = w->n;
    uint32_t K = w->k;
    uint32_t G = w->group_size;
    uint32_t groups = w->groups;

    int is_i8     = (op->input.dtype == Q1_DTYPE_I8);
    int is_q8g128 = (op->input.dtype == Q1_DTYPE_Q8_G128);
    if (is_q8g128 && G != Q1_Q8_G128_GROUP)
        return Q1_ENOTSUP;

    Q1_Status st = ensure_scratch(dev, M, K, groups, N);
    if (st != Q1_OK)
        return st;

    const uint8_t* in_base = (const uint8_t*)op->input.buffer->data + op->input.offset;
    uint8_t* out_base      = (uint8_t*)op->output.buffer->data + op->output.offset;

    const uint8_t* scale_base = NULL;
    const uint8_t* bias_base  = NULL;
    const uint8_t* aux_base   = NULL;
    size_t aux_stride = 0;
    if (op->has_epilogue) {
        const Q1_Epilogue* ep = &op->epilogue;
        if (ep->scale.buffer)
            scale_base = (const uint8_t*)ep->scale.buffer->data + ep->scale.offset;
        if (ep->bias.buffer)
            bias_base  = (const uint8_t*)ep->bias.buffer->data + ep->bias.offset;
        if (ep->fuse != Q1_FUSE_NONE && ep->aux.buffer) {
            aux_base   = (const uint8_t*)ep->aux.buffer->data + ep->aux.offset;
            aux_stride = ep->aux.row_stride
                       ? ep->aux.row_stride
                       : Q1_ALIGN_UP((size_t)N * Q1_DTypeSize(op->output.dtype), Q1_ALIGN);
        }
    }

    /* 第一步：对输入矩阵 X[M][K] 做一次分组预量化，供全部 N 个输出通道复用。 */
    for (uint32_t m = 0; m < M; m++) {
        const uint8_t* in_row = in_base + (size_t)m * op->in_stride;
        int8_t* q_row         = dev->q_scratch + (size_t)m * K;
        float* s_row          = dev->scale_scratch + (size_t)m * groups;

        if (is_i8) {
            memcpy(q_row, in_row, K);
            for (uint32_t g = 0; g < groups; g++)
                s_row[g] = 1.0f;
        } else if (is_q8g128) {
            for (uint32_t g = 0; g < groups; g++) {
                const uint8_t* blk = in_row + (size_t)g * Q1_Q8_G128_BLOCK_BYTES;
                uint16_t s_bf16;
                memcpy(&s_bf16, blk, 2u);
                /* 与 RTL 一致：次正规数按 FTZ 清零 */
                s_row[g] = ((s_bf16 & 0x7f80u) == 0u) ? 0.0f : fast_bf16_to_f32(s_bf16);
                memcpy(q_row + (size_t)g * G, blk + 8u, G);
            }
        } else {
            Q1_DType in_dt = op->input.dtype;
            for (uint32_t g = 0; g < groups; g++) {
                uint32_t base_k = g * G;
                float absmax = 0.0f;
                for (uint32_t i = 0; i < G; i++) {
                    float v = fabsf(load_elem_f32(in_row, base_k + i, in_dt));
                    if (v > absmax)
                        absmax = v;
                }
                if (!(absmax > 0.0f)) {
                    memset(q_row + base_k, 0, G);
                    s_row[g] = 0.0f;
                } else {
                    float s_act = absmax / 127.0f;
                    float inv_s = 127.0f / absmax;
                    int8_t* qg = q_row + base_k;
                    for (uint32_t i = 0; i < G; i++) {
                        float v = load_elem_f32(in_row, base_k + i, in_dt) * inv_s;
                        /* 与 RTL quantize_int8_ftz 一致：向零截断至 [-127, 127]。 */
                        int32_t qi = (int32_t)v;
                        if (qi > 127)  qi = 127;
                        if (qi < -127) qi = -127;
                        qg[i] = (int8_t)qi;
                    }
                    s_row[g] = s_act;
                }
            }
        }
    }

    /* 第二步：按行执行 LUT 分组点积 + 融合 Epilogue。 */
    for (uint32_t m = 0; m < M; m++) {
        const int8_t* q_row  = dev->q_scratch + (size_t)m * K;
        const float* s_row   = dev->scale_scratch + (size_t)m * groups;
        float* acc_row       = dev->acc_scratch + (size_t)m * N;
        uint8_t* out_row     = out_base + (size_t)m * op->out_stride;
        const uint8_t* arow  = aux_base ? (aux_base + (size_t)m * aux_stride) : NULL;
        compute_row_soft(op, q_row, s_row, acc_row, out_row, is_i8, scale_base, bias_base, arow);
    }

    if (op->has_epilogue)
        dev->perf.epilogue_sw_ops++;

    dev->perf.matmul_ops++;
    dev->perf.logical_macs += (uint64_t)M * N * K;
    return Q1_OK;
}

/* ---------------- 设备管理 ---------------- */

static Q1_Status soft_wrap_driver(Q1_Driver drv, const Q1_DrvOps* drv_ops, Q1_Device* out_device) {
    (void)drv;
    (void)drv_ops;
    if (!out_device)
        return Q1_EINVAL;
    *out_device = NULL;

    Q1_Device dev = calloc(1, sizeof *dev);
    if (!dev)
        return Q1_ENOMEM;
    dev->hdr.ops = &g_q1_accel_soft_ops;
    *out_device = dev;
    return Q1_OK;
}

static Q1_Status soft_device_close(Q1_Device device) {
    if (!device)
        return Q1_EINVAL;
    if (device->weight_count != 0 || device->buffer_count != 0 || device->cmd_count != 0)
        return Q1_EBUSY;
    free(device->q_scratch);
    free(device->scale_scratch);
    free(device->acc_scratch);
    free(device);
    return Q1_OK;
}

static Q1_Status soft_device_get_caps(Q1_Device device, Q1_Caps* out_caps) {
    if (!device || !out_caps)
        return Q1_EINVAL;
    memset(out_caps, 0, sizeof *out_caps);
    out_caps->api_version    = Q1_ACCEL_API_VERSION;
    out_caps->align_bytes    = Q1_ALIGN;
    out_caps->weight_formats = Q1_WEIGHT_FMT_BIT(Q1_WEIGHT_Q1_0_G128) |
                               Q1_WEIGHT_FMT_BIT(Q1_WEIGHT_Q1_0_G64);
    out_caps->in_dtypes      = Q1_DTYPE_BIT(Q1_DTYPE_I8) | Q1_DTYPE_BIT(Q1_DTYPE_F16) |
                               Q1_DTYPE_BIT(Q1_DTYPE_BF16) | Q1_DTYPE_BIT(Q1_DTYPE_F32) |
                               Q1_DTYPE_BIT(Q1_DTYPE_Q8_G128);
    out_caps->out_dtypes     = Q1_DTYPE_BIT(Q1_DTYPE_F16) | Q1_DTYPE_BIT(Q1_DTYPE_BF16) |
                               Q1_DTYPE_BIT(Q1_DTYPE_F32);
    out_caps->hw_epilogues   = 0u;
    out_caps->tile_m         = SOFT_TILE_M;
    out_caps->tile_n         = SOFT_TILE_N;
    out_caps->tile_k         = SOFT_TILE_K;
    return Q1_OK;
}

static Q1_Status soft_device_get_perf(Q1_Device device, Q1_Perf* out_perf) {
    if (!device || !out_perf)
        return Q1_EINVAL;
    *out_perf = device->perf;
    return Q1_OK;
}

static Q1_Status soft_device_reset_perf(Q1_Device device) {
    if (!device)
        return Q1_EINVAL;
    memset(&device->perf, 0, sizeof device->perf);
    return Q1_OK;
}

/* ---------------- 静态权重 ---------------- */

static Q1_Status soft_weight_create(Q1_Device device, const Q1_WeightDesc* desc, Q1_Weight* out_weight) {
    if (!out_weight)
        return Q1_EINVAL;
    *out_weight = NULL;
    if (!device || !desc || !desc->data || desc->out_features == 0 || desc->in_features == 0)
        return Q1_EINVAL;

    uint32_t gsize = q1_weight_group_size(desc->format);
    size_t blk_bytes = q1_weight_block_bytes(desc->format);
    if (gsize == 0 || blk_bytes == 0)
        return Q1_ENOTSUP;
    if ((desc->in_features % gsize) != 0)
        return Q1_EINVAL;

    uint32_t groups = desc->in_features / gsize;
    if ((uint64_t)desc->out_features > SIZE_MAX / groups)
        return Q1_EINVAL;
    size_t total_blocks = (size_t)desc->out_features * groups;
    if (total_blocks > SIZE_MAX / blk_bytes || desc->bytes != total_blocks * blk_bytes)
        return Q1_EINVAL;

    size_t bits_bytes = (size_t)desc->out_features * (desc->in_features >> 3);
    size_t grp_bits_bytes = gsize >> 3;

    Q1_Weight w = calloc(1, sizeof *w);
    if (!w)
        return Q1_ENOMEM;
    w->bits   = malloc(bits_bytes);
    w->scales = malloc(total_blocks * sizeof(float));
    if (!w->bits || !w->scales) {
        free(w->bits);
        free(w->scales);
        free(w);
        return Q1_ENOMEM;
    }

    /* 重排为 [groups][out_features][grp_bits_bytes] 与 [groups][out_features]。 */
    const uint8_t* src = (const uint8_t*)desc->data;
    uint32_t N = desc->out_features;
    size_t grp_bits_stride = (size_t)N * grp_bits_bytes;
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t g = 0; g < groups; g++) {
            const uint8_t* blk = src + ((size_t)n * groups + g) * blk_bytes;
            uint16_t raw_scale = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            w->scales[(size_t)g * N + n] = q1_fp16_to_f32(raw_scale);
            memcpy(w->bits + (size_t)g * grp_bits_stride + (size_t)n * grp_bits_bytes,
                   blk + 2, grp_bits_bytes);
        }
    }

    w->hdr.ops    = &g_q1_accel_soft_ops;
    w->owner      = device;
    w->format     = desc->format;
    w->n          = desc->out_features;
    w->k          = desc->in_features;
    w->group_size = gsize;
    w->groups     = groups;
    device->weight_count++;
    *out_weight = w;
    return Q1_OK;
}

static void soft_weight_destroy(Q1_Weight weight) {
    if (!weight)
        return;
    weight->owner->weight_count--;
    free(weight->bits);
    free(weight->scales);
    free(weight);
}

static void soft_weight_shape(Q1_Weight weight, uint32_t* out_n, uint32_t* out_k) {
    if (out_n) *out_n = weight ? weight->n : 0u;
    if (out_k) *out_k = weight ? weight->k : 0u;
}

/* ---------------- 零拷贝共享缓冲区 ---------------- */

static Q1_Status soft_buffer_alloc(Q1_Device device, size_t bytes, Q1_Buffer* out_buffer) {
    if (!out_buffer)
        return Q1_EINVAL;
    *out_buffer = NULL;
    if (!device || bytes == 0)
        return Q1_EINVAL;

    Q1_Buffer buf = calloc(1, sizeof *buf);
    if (!buf)
        return Q1_ENOMEM;
    buf->data = aligned_malloc(bytes);
    if (!buf->data) {
        free(buf);
        return Q1_ENOMEM;
    }
    buf->hdr.ops = &g_q1_accel_soft_ops;
    buf->owner   = device;
    buf->bytes   = bytes;
    device->buffer_count++;
    *out_buffer = buf;
    return Q1_OK;
}

static void soft_buffer_free(Q1_Buffer buffer) {
    if (!buffer)
        return;
    buffer->owner->buffer_count--;
    free(buffer->data);
    free(buffer);
}

static void* soft_buffer_ptr(Q1_Buffer buffer) {
    return buffer ? buffer->data : NULL;
}

static size_t soft_buffer_size(Q1_Buffer buffer) {
    return buffer ? buffer->bytes : 0u;
}

static Q1_Status soft_buffer_sync(Q1_Buffer buffer, size_t offset, size_t bytes, Q1_SyncDir dir) {
    (void)dir;
    if (!buffer || offset > buffer->bytes || bytes > buffer->bytes - offset)
        return Q1_EINVAL;
    return Q1_OK;
}

/* ---------------- 命令录制与执行 ---------------- */

static Q1_Status check_device_ownership(Q1_Device dev, Q1_Weight w,
                                        const Q1_View* in, const Q1_View* out,
                                        const Q1_Epilogue* ep) {
    if (!w || w->owner != dev || !in || !in->buffer || in->buffer->owner != dev ||
        !out || !out->buffer || out->buffer->owner != dev)
        return Q1_EINVAL;
    if (ep) {
        if (ep->scale.buffer && ep->scale.buffer->owner != dev)
            return Q1_EINVAL;
        if (ep->bias.buffer && ep->bias.buffer->owner != dev)
            return Q1_EINVAL;
        if (ep->fuse != Q1_FUSE_NONE && (!ep->aux.buffer || ep->aux.buffer->owner != dev))
            return Q1_EINVAL;
    }
    return Q1_OK;
}

static Q1_Status soft_cmd_create(Q1_Device device, Q1_Cmd* out_cmd) {
    if (!out_cmd)
        return Q1_EINVAL;
    *out_cmd = NULL;
    if (!device)
        return Q1_EINVAL;

    Q1_Cmd cmd = calloc(1, sizeof *cmd);
    if (!cmd)
        return Q1_ENOMEM;
    cmd->hdr.ops = &g_q1_accel_soft_ops;
    cmd->owner   = device;
    device->cmd_count++;
    *out_cmd = cmd;
    return Q1_OK;
}

static void soft_cmd_destroy(Q1_Cmd cmd) {
    if (!cmd)
        return;
    cmd->owner->cmd_count--;
    free(cmd->ops);
    free(cmd);
}

static Q1_Status soft_cmd_reset(Q1_Cmd cmd) {
    if (!cmd)
        return Q1_EINVAL;
    cmd->count    = 0;
    cmd->compiled = 0;
    return Q1_OK;
}

static Q1_Status soft_cmd_matmul(Q1_Cmd cmd,
                                 Q1_Weight weight,
                                 const Q1_View* input,
                                 const Q1_View* output,
                                 uint32_t rows,
                                 const Q1_Epilogue* epilogue) {
    if (!cmd || cmd->compiled)
        return Q1_EINVAL;

    Q1_Caps caps;
    soft_device_get_caps(cmd->owner, &caps);
    Q1_Status st = check_device_ownership(cmd->owner, weight, input, output, epilogue);
    if (st != Q1_OK)
        return st;

    size_t in_stride = 0, out_stride = 0;
    st = q1_validate_matmul(caps.align_bytes, caps.in_dtypes, caps.out_dtypes,
                            rows, weight->k, weight->n,
                            input, output, epilogue, &in_stride, &out_stride);
    if (st != Q1_OK)
        return st;

    if (cmd->count == cmd->cap) {
        size_t new_cap = cmd->cap ? cmd->cap * 2u : 8u;
        SoftOp* new_ops = realloc(cmd->ops, new_cap * sizeof *new_ops);
        if (!new_ops)
            return Q1_ENOMEM;
        cmd->ops = new_ops;
        cmd->cap = new_cap;
    }

    SoftOp* op = &cmd->ops[cmd->count++];
    memset(op, 0, sizeof *op);
    op->weight       = weight;
    op->input        = *input;
    op->output       = *output;
    op->in_stride    = in_stride;
    op->out_stride   = out_stride;
    op->rows         = rows;
    op->has_epilogue = q1_has_epilogue(epilogue);
    if (op->has_epilogue)
        op->epilogue = *epilogue;
    return Q1_OK;
}

static Q1_Status soft_cmd_compile(Q1_Cmd cmd) {
    if (!cmd || cmd->compiled || cmd->count == 0)
        return Q1_EINVAL;
    cmd->compiled = 1;
    return Q1_OK;
}

static Q1_Status soft_cmd_run(Q1_Cmd cmd) {
    if (!cmd || !cmd->compiled)
        return Q1_EINVAL;
    for (size_t i = 0; i < cmd->count; i++) {
        Q1_Status st = execute_soft_op(cmd->owner, &cmd->ops[i]);
        if (st != Q1_OK)
            return st;
    }
    cmd->owner->perf.submit_calls++;
    return Q1_OK;
}

static Q1_Status soft_matmul(Q1_Device device,
                             Q1_Weight weight,
                             const Q1_View* input,
                             const Q1_View* output,
                             uint32_t rows,
                             const Q1_Epilogue* epilogue) {
    if (!device)
        return Q1_EINVAL;

    Q1_Caps caps;
    soft_device_get_caps(device, &caps);
    Q1_Status st = check_device_ownership(device, weight, input, output, epilogue);
    if (st != Q1_OK)
        return st;

    size_t in_stride = 0, out_stride = 0;
    st = q1_validate_matmul(caps.align_bytes, caps.in_dtypes, caps.out_dtypes,
                            rows, weight->k, weight->n,
                            input, output, epilogue, &in_stride, &out_stride);
    if (st != Q1_OK)
        return st;

    SoftOp op = {0};
    op.weight       = weight;
    op.input        = *input;
    op.output       = *output;
    op.in_stride    = in_stride;
    op.out_stride   = out_stride;
    op.rows         = rows;
    op.has_epilogue = q1_has_epilogue(epilogue);
    if (op.has_epilogue)
        op.epilogue = *epilogue;

    st = execute_soft_op(device, &op);
    if (st == Q1_OK)
        device->perf.submit_calls++;
    return st;
}

static Q1_Driver soft_device_get_driver(Q1_Device device) {
    (void)device;
    return NULL;
}

static Q1_DrvMem soft_buffer_get_drv_mem(Q1_Buffer buffer) {
    (void)buffer;
    return NULL;
}

static Q1_DrvMem soft_cmd_get_insn_mem(Q1_Cmd cmd, size_t* out_byte_offset, uint32_t* out_insn_count) {
    (void)cmd;
    if (out_byte_offset) *out_byte_offset = 0u;
    if (out_insn_count)  *out_insn_count  = 0u;
    return NULL;
}

const Q1_AccelOps g_q1_accel_soft_ops = {
    .name               = "soft",
    .wrap_driver        = soft_wrap_driver,
    .device_close       = soft_device_close,
    .device_get_caps    = soft_device_get_caps,
    .device_get_perf    = soft_device_get_perf,
    .device_reset_perf  = soft_device_reset_perf,
    .weight_create      = soft_weight_create,
    .weight_destroy     = soft_weight_destroy,
    .weight_shape       = soft_weight_shape,
    .buffer_alloc       = soft_buffer_alloc,
    .buffer_free        = soft_buffer_free,
    .buffer_ptr         = soft_buffer_ptr,
    .buffer_size        = soft_buffer_size,
    .buffer_sync        = soft_buffer_sync,
    .cmd_create         = soft_cmd_create,
    .cmd_destroy        = soft_cmd_destroy,
    .cmd_reset          = soft_cmd_reset,
    .cmd_matmul         = soft_cmd_matmul,
    .cmd_compile        = soft_cmd_compile,
    .cmd_run            = soft_cmd_run,
    .matmul             = soft_matmul,
    .device_get_driver  = soft_device_get_driver,
    .buffer_get_drv_mem = soft_buffer_get_drv_mem,
    .cmd_get_insn_mem   = soft_cmd_get_insn_mem
};
