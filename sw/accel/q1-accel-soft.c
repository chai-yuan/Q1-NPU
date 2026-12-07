#define _POSIX_C_SOURCE 200809L

#include "q1-accel-internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define SOFT_TILE_M 128u
#define SOFT_TILE_N 128u
#define SOFT_TILE_K 128u

struct q1_device {
    Q1_DeviceHeader hdr;
    size_t weight_count;
    size_t buffer_count;
    size_t cmd_count;
    Q1_Perf perf;

    /* 设备私有量化工作缓存，推理热路径复用，零动态分配。 */
    int8_t* q_scratch;
    float* scale_scratch;
    int32_t* sum_scratch;
    size_t scratch_elems;
    size_t scratch_groups;
};

struct q1_weight {
    Q1_ObjHeader hdr;
    Q1_Device owner;
    Q1_WeightFormat format;
    uint32_t n;
    uint32_t k;
    uint32_t group_size;
    uint32_t groups;
    uint8_t* bits;   /* [n][k / 8] 紧凑二值位 */
    float* scales;   /* [n][groups] 预解码为 FP32，消除每次推理重复转换 FP16 */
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

static Q1_Status ensure_scratch(Q1_Device dev, uint32_t rows, uint32_t k, uint32_t groups) {
    size_t need_elems  = (size_t)rows * k;
    size_t need_groups = (size_t)rows * groups;
    if (need_elems <= dev->scratch_elems && need_groups <= dev->scratch_groups)
        return Q1_OK;

    int8_t* new_q     = malloc(need_elems * sizeof(int8_t));
    float* new_scales = malloc(need_groups * sizeof(float));
    int32_t* new_sums = malloc(need_groups * sizeof(int32_t));
    if (!new_q || !new_scales || !new_sums) {
        free(new_q);
        free(new_scales);
        free(new_sums);
        return Q1_ENOMEM;
    }
    free(dev->q_scratch);
    free(dev->scale_scratch);
    free(dev->sum_scratch);
    dev->q_scratch      = new_q;
    dev->scale_scratch  = new_scales;
    dev->sum_scratch    = new_sums;
    dev->scratch_elems  = need_elems;
    dev->scratch_groups = need_groups;
    return Q1_OK;
}

static inline float load_input_f32(const uint8_t* row, uint32_t idx, Q1_DType dt) {
    if (dt == Q1_DTYPE_F32)
        return ((const float*)row)[idx];
    uint16_t raw = ((const uint16_t*)row)[idx];
    return dt == Q1_DTYPE_F16 ? q1_fp16_to_f32(raw) : q1_bf16_to_f32(raw);
}

static inline void store_output_f32(uint8_t* row, uint32_t idx, Q1_DType dt, float v) {
    if (dt == Q1_DTYPE_F32) {
        ((float*)row)[idx] = v;
        return;
    }
    ((uint16_t*)row)[idx] = dt == Q1_DTYPE_F16 ? q1_f32_to_fp16(v) : q1_f32_to_bf16(v);
}

/*
 * 64-Byte 半字节符号查找表（常驻 L1 Cache）：bit=1 映射为 +1，bit=0 映射为 -1。
 * 将位提取转化为纯 int8 乘加，使编译器在 x86 SSE/AVX 与 ARM NEON 下均可直接自动向量化。
 */
static const int8_t k_nibble_signs[16][4] = {
    {-1, -1, -1, -1}, {+1, -1, -1, -1}, {-1, +1, -1, -1}, {+1, +1, -1, -1},
    {-1, -1, +1, -1}, {+1, -1, +1, -1}, {-1, +1, +1, -1}, {+1, +1, +1, -1},
    {-1, -1, -1, +1}, {+1, -1, -1, +1}, {-1, +1, -1, +1}, {+1, +1, -1, +1},
    {-1, -1, +1, +1}, {+1, -1, +1, +1}, {-1, +1, +1, +1}, {+1, +1, +1, +1}
};

static inline int32_t dot_group_signed(const uint8_t* w_bytes, const int8_t* q, uint32_t group_bytes) {
    int32_t acc = 0;
    for (uint32_t b = 0; b < group_bytes; b++) {
        uint8_t byte = w_bytes[b];
        const int8_t* s0 = k_nibble_signs[byte & 0x0Fu];
        const int8_t* s1 = k_nibble_signs[byte >> 4];
        const int8_t* qp = q + ((size_t)b << 3);
        acc += (int32_t)s0[0] * qp[0] + (int32_t)s0[1] * qp[1] +
               (int32_t)s0[2] * qp[2] + (int32_t)s0[3] * qp[3] +
               (int32_t)s1[0] * qp[4] + (int32_t)s1[1] * qp[5] +
               (int32_t)s1[2] * qp[6] + (int32_t)s1[3] * qp[7];
    }
    return acc;
}

static Q1_Status execute_soft_op(Q1_Device dev, const SoftOp* op) {
    Q1_Weight w = op->weight;
    uint32_t M = op->rows;
    uint32_t N = w->n;
    uint32_t K = w->k;
    uint32_t G = w->group_size;
    uint32_t groups = w->groups;
    uint32_t grp_bytes = G >> 3;
    size_t w_row_bytes = K >> 3;

    Q1_Status st = ensure_scratch(dev, M, K, groups);
    if (st != Q1_OK)
        return st;

    const uint8_t* in_base = (const uint8_t*)op->input.buffer->data + op->input.offset;
    uint8_t* out_base      = (uint8_t*)op->output.buffer->data + op->output.offset;
    int is_i8     = (op->input.dtype == Q1_DTYPE_I8);
    int is_q8g128 = (op->input.dtype == Q1_DTYPE_Q8_G128);
    if (is_q8g128 && G != Q1_Q8_G128_GROUP)
        return Q1_ENOTSUP;

    /* 第一步：对输入矩阵 X[M][K] 仅做一次分组预量化与组内求和，供全部 N 个输出通道复用。 */
    for (uint32_t m = 0; m < M; m++) {
        const uint8_t* in_row = in_base + (size_t)m * op->in_stride;
        int8_t* q_row         = dev->q_scratch + (size_t)m * K;
        float* s_row          = dev->scale_scratch + (size_t)m * groups;
        int32_t* sum_row      = dev->sum_scratch + (size_t)m * groups;

        if (is_i8) {
            memcpy(q_row, in_row, K);
            for (uint32_t g = 0; g < groups; g++) {
                const int8_t* qg = q_row + (size_t)g * G;
                int32_t total = 0;
                for (uint32_t i = 0; i < G; i++)
                    total += (int32_t)qg[i];
                sum_row[g] = total;
                s_row[g]   = 1.0f;
            }
        } else if (is_q8g128) {
            for (uint32_t g = 0; g < groups; g++) {
                const uint8_t* blk = in_row + (size_t)g * Q1_Q8_G128_BLOCK_BYTES;
                uint16_t s_bf16;
                memcpy(&s_bf16, blk, 2u);
                /* 与 RTL 一致：次正规数按 FTZ 清零 */
                float sa = ((s_bf16 & 0x7f80u) == 0u) ? 0.0f : q1_bf16_to_f32(s_bf16);
                int8_t* qg = q_row + (size_t)g * G;
                memcpy(qg, blk + 8u, G);
                int32_t total = 0;
                for (uint32_t i = 0; i < G; i++)
                    total += (int32_t)qg[i];
                s_row[g]   = sa;
                sum_row[g] = total;
            }
        } else {
            for (uint32_t g = 0; g < groups; g++) {
                uint32_t base_k = g * G;
                float absmax = 0.0f;
                for (uint32_t i = 0; i < G; i++) {
                    float v = fabsf(load_input_f32(in_row, base_k + i, op->input.dtype));
                    if (v > absmax)
                        absmax = v;
                }
                if (!(absmax > 0.0f)) {
                    memset(q_row + base_k, 0, G);
                    s_row[g]   = 0.0f;
                    sum_row[g] = 0;
                } else {
                    float s_act = absmax / 127.0f;
                    float inv_s = 127.0f / absmax;
                    int32_t total = 0;
                    int8_t* qg = q_row + base_k;
                    for (uint32_t i = 0; i < G; i++) {
                        float v = load_input_f32(in_row, base_k + i, op->input.dtype) * inv_s;
                        /* 与 RTL quantize_int8_ftz 一致：向零截断至 [-127, 127]。 */
                        int32_t qi = (int32_t)v;
                        if (qi > 127)  qi = 127;
                        if (qi < -127) qi = -127;
                        qg[i] = (int8_t)qi;
                        total += qi;
                    }
                    s_row[g]   = s_act;
                    sum_row[g] = total;
                }
            }
        }
    }

    /* 第二步：计算分组缩放点积并累加写出。 */
    for (uint32_t m = 0; m < M; m++) {
        const int8_t* q_row = dev->q_scratch + (size_t)m * K;
        const float* s_row  = dev->scale_scratch + (size_t)m * groups;
        uint8_t* out_row    = out_base + (size_t)m * op->out_stride;

        for (uint32_t n = 0; n < N; n++) {
            const uint8_t* w_row = w->bits + (size_t)n * w_row_bytes;
            const float* ws_row  = w->scales + (size_t)n * groups;
            float acc = 0.0f;

            if (is_i8) {
                for (uint32_t g = 0; g < groups; g++) {
                    int32_t dot = dot_group_signed(w_row + (size_t)g * grp_bytes,
                                                   q_row + (size_t)g * G, grp_bytes);
                    acc += (float)dot * ws_row[g];
                }
            } else {
                for (uint32_t g = 0; g < groups; g++) {
                    float sa = s_row[g];
                    if (sa == 0.0f)
                        continue;
                    int32_t dot = dot_group_signed(w_row + (size_t)g * grp_bytes,
                                                   q_row + (size_t)g * G, grp_bytes);
                    acc += ((float)dot * ws_row[g]) * sa;
                }
            }
            store_output_f32(out_row, n, op->output.dtype, acc);
        }
    }

    /* 第三步：可选流式后处理。 */
    if (op->has_epilogue) {
        q1_exec_epilogue_sw(M, N, &op->output, op->out_stride, &op->epilogue);
        dev->perf.epilogue_sw_ops++;
    }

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
    free(device->sum_scratch);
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

    const uint8_t* src = (const uint8_t*)desc->data;
    for (uint32_t n = 0; n < desc->out_features; n++) {
        uint8_t* dst_bits = w->bits + (size_t)n * (desc->in_features >> 3);
        float* dst_scales = w->scales + (size_t)n * groups;
        for (uint32_t g = 0; g < groups; g++) {
            const uint8_t* blk = src + ((size_t)n * groups + g) * blk_bytes;
            uint16_t raw_scale = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            dst_scales[g] = q1_fp16_to_f32(raw_scale);
            memcpy(dst_bits + (size_t)g * grp_bits_bytes, blk + 2, grp_bits_bytes);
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
