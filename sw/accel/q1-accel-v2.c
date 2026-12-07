/*
 * q1-accel-v2.c —— 构建在 Q1_DrvOps + isa/v2/q1-isa-v2.h 之上的 hw/v2 加速后端。
 *
 * 全部驱动操作均通过注入的 drv_ops 完成，不直接依赖具体传输层符号，
 * 因此既可用于宿主静态库，也可直接编入 .so 模型推理包。
 */

#include "q1-accel-internal.h"
#include "../isa/v2/q1-isa-v2.h"

#include <stdlib.h>
#include <string.h>

struct q1_device {
    Q1_DeviceHeader hdr;
    Q1_Driver drv;
    const Q1_DrvOps* drv_ops;
    Q1_DrvInfo info;
    size_t weight_count;
    size_t buffer_count;
    size_t cmd_count;
    Q1_Perf perf;

    Q1_DrvMem eager_insn_mem;
    size_t eager_insn_cap;
};

struct q1_weight {
    Q1_ObjHeader hdr;
    Q1_Device owner;
    uint32_t n;
    uint32_t k;
    uint32_t n_tiles;
    uint32_t k_tiles;
    Q1_DrvMem mem;
    uint32_t* tile_addrs;
};

struct q1_buffer {
    Q1_ObjHeader hdr;
    Q1_Device owner;
    Q1_DrvMem mem;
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
} HwOp;

typedef struct {
    uint32_t insn_offset;
    uint32_t insn_count;
    uint32_t op_count;
    uint64_t logical_macs;
    int has_sw_epilogue;
    uint32_t epi_rows;
    uint32_t epi_cols_n;
    Q1_View epi_output;
    size_t epi_out_stride;
    Q1_Epilogue epilogue;
} HwSegment;

struct q1_cmd {
    Q1_ObjHeader hdr;
    Q1_Device owner;
    HwOp* ops;
    size_t op_count;
    size_t op_cap;

    int compiled;
    Q1_DrvMem insn_mem;
    HwSegment* segs;
    size_t seg_count;
};

static size_t max_insns_for_op(const Q1_DrvInfo* info, const HwOp* op) {
    uint32_t m_tiles = (op->rows + info->tile_m - 1u) / info->tile_m;
    uint32_t n_tiles = op->weight->n_tiles;
    uint32_t k_tiles = op->weight->k_tiles;
    return 2u + (size_t)m_tiles * n_tiles * (2u * k_tiles + 1u);
}

static uint32_t emit_matmul_insns(Q1_Device dev,
                                  const HwOp* op,
                                  uint8_t* dst_insns,
                                  uint32_t* io_src_stride,
                                  uint32_t* io_dst_stride,
                                  int* io_strides_valid) {
    const Q1_DrvInfo* info = &dev->info;
    const Q1_DrvOps* dops  = dev->drv_ops;
    const Q1_Weight w = op->weight;
    uint32_t count = 0;

    uint64_t input_mode = (op->input.dtype == Q1_DTYPE_I8)      ? Q1_V2_IN_MODE_I8
                        : (op->input.dtype == Q1_DTYPE_Q8_G128) ? Q1_V2_IN_MODE_Q8_G128
                        :                                         Q1_V2_IN_MODE_BF16;
    size_t tile_in_bytes = (op->input.dtype == Q1_DTYPE_Q8_G128)
                         ? Q1_Q8_G128_BLOCK_BYTES
                         : ((size_t)info->tile_k * Q1_DTypeSize(op->input.dtype));
    size_t out_elem = Q1_DTypeSize(op->output.dtype);

    uint32_t in_base  = (uint32_t)(dops->mem_phy_addr(op->input.buffer->mem) + op->input.offset);
    uint32_t out_base = (uint32_t)(dops->mem_phy_addr(op->output.buffer->mem) + op->output.offset);

    uint32_t tile_m = info->tile_m;
    uint32_t tile_n = info->tile_n;

    for (uint32_t m_off = 0; m_off < op->rows; m_off += tile_m) {
        uint32_t m_len = (op->rows - m_off < tile_m) ? (op->rows - m_off) : tile_m;
        uint32_t want_src_stride = (m_len > 1u) ? (uint32_t)op->in_stride : 0u;
        uint32_t want_dst_stride = (m_len > 1u) ? (uint32_t)op->out_stride : 0u;

        if (!*io_strides_valid || *io_src_stride != want_src_stride) {
            q1_v2_write_insn_le(dst_insns + (size_t)count++ * Q1_V2_INSN_BYTES,
                                q1_v2_insn_set_src_stride(want_src_stride));
            *io_src_stride = want_src_stride;
        }
        if (!*io_strides_valid || *io_dst_stride != want_dst_stride) {
            q1_v2_write_insn_le(dst_insns + (size_t)count++ * Q1_V2_INSN_BYTES,
                                q1_v2_insn_set_dst_stride(want_dst_stride));
            *io_dst_stride = want_dst_stride;
        }
        *io_strides_valid = 1;

        uint32_t row_in_base  = in_base  + (uint32_t)((size_t)m_off * op->in_stride);
        uint32_t row_out_base = out_base + (uint32_t)((size_t)m_off * op->out_stride);

        for (uint32_t nt = 0; nt < w->n_tiles; nt++) {
            uint32_t n_off = nt * tile_n;
            uint32_t n_len = (w->n - n_off < tile_n) ? (w->n - n_off) : tile_n;

            for (uint32_t kt = 0; kt < w->k_tiles; kt++) {
                uint32_t w_addr = w->tile_addrs[(size_t)nt * w->k_tiles + kt];
                q1_v2_write_insn_le(dst_insns + (size_t)count++ * Q1_V2_INSN_BYTES,
                                    q1_v2_insn_load_weight(w_addr, n_len));

                uint32_t x_addr = row_in_base + (uint32_t)((size_t)kt * tile_in_bytes);
                q1_v2_write_insn_le(dst_insns + (size_t)count++ * Q1_V2_INSN_BYTES,
                                    q1_v2_insn_compute(x_addr, m_len, kt != 0u, input_mode));
            }

            uint32_t y_addr = row_out_base + (uint32_t)((size_t)n_off * out_elem);
            q1_v2_write_insn_le(dst_insns + (size_t)count++ * Q1_V2_INSN_BYTES,
                                q1_v2_insn_writeback(y_addr));
        }
    }
    return count;
}

static Q1_Status check_ownership(Q1_Device dev, Q1_Weight w,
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

/* ---------------- 设备管理 ---------------- */

static Q1_Status v2_wrap_driver(Q1_Driver drv, const Q1_DrvOps* drv_ops, Q1_Device* out_device) {
    if (!out_device)
        return Q1_EINVAL;
    *out_device = NULL;
    if (!drv || !drv_ops)
        return Q1_EINVAL;

    Q1_DrvInfo info;
    Q1_Status st = drv_ops->get_info(drv, &info);
    if (st != Q1_OK || info.hw_id != Q1_HW_ID_V2 ||
        info.insn_bytes != Q1_V2_INSN_BYTES || info.tile_k != Q1_V2_TILE_K)
        return st != Q1_OK ? st : Q1_ENOTSUP;

    Q1_Device dev = calloc(1, sizeof *dev);
    if (!dev)
        return Q1_ENOMEM;
    dev->hdr.ops = &g_q1_accel_v2_ops;
    dev->drv     = drv;
    dev->drv_ops = drv_ops;
    dev->info    = info;
    *out_device  = dev;
    return Q1_OK;
}

static Q1_Status v2_device_close(Q1_Device device) {
    if (!device)
        return Q1_EINVAL;
    if (device->weight_count != 0 || device->buffer_count != 0 || device->cmd_count != 0)
        return Q1_EBUSY;

    if (device->eager_insn_mem)
        device->drv_ops->mem_free(device->eager_insn_mem);

    free(device);
    return Q1_OK;
}

static Q1_Status v2_device_get_caps(Q1_Device device, Q1_Caps* out_caps) {
    if (!device || !out_caps)
        return Q1_EINVAL;
    memset(out_caps, 0, sizeof *out_caps);
    out_caps->api_version    = Q1_ACCEL_API_VERSION;
    out_caps->align_bytes    = device->info.dma_align;
    out_caps->weight_formats = Q1_WEIGHT_FMT_BIT(Q1_WEIGHT_Q1_0_G128);
    out_caps->in_dtypes      = Q1_DTYPE_BIT(Q1_DTYPE_BF16) |
                               Q1_DTYPE_BIT(Q1_DTYPE_I8) |
                               Q1_DTYPE_BIT(Q1_DTYPE_Q8_G128);
    out_caps->out_dtypes     = Q1_DTYPE_BIT(Q1_DTYPE_BF16);
    out_caps->hw_epilogues   = 0u;
    out_caps->tile_m         = device->info.tile_m;
    out_caps->tile_n         = device->info.tile_n;
    out_caps->tile_k         = device->info.tile_k;
    return Q1_OK;
}

static Q1_Status v2_device_get_perf(Q1_Device device, Q1_Perf* out_perf) {
    if (!device || !out_perf)
        return Q1_EINVAL;
    *out_perf = device->perf;
    out_perf->hw_counter_count = 0u;
    if (device->drv_ops->perf_read) {
        size_t total = 0u;
        Q1_Status st = device->drv_ops->perf_read(device->drv,
                                                  out_perf->hw_counters,
                                                  Q1_MAX_HW_COUNTERS,
                                                  &total);
        if (st != Q1_OK)
            return st;
        out_perf->hw_counter_count = (uint32_t)(total < Q1_MAX_HW_COUNTERS ? total : Q1_MAX_HW_COUNTERS);
        const Q1_PerfCounter* cyc = Q1_PerfFindCounter(out_perf->hw_counters,
                                                       out_perf->hw_counter_count,
                                                       "cycles");
        if (cyc)
            out_perf->hw_cycles = cyc->value;
    }
    return Q1_OK;
}

static Q1_Status v2_device_reset_perf(Q1_Device device) {
    if (!device)
        return Q1_EINVAL;
    memset(&device->perf, 0, sizeof device->perf);
    if (device->drv_ops->perf_reset)
        return device->drv_ops->perf_reset(device->drv);
    return Q1_OK;
}

/* ---------------- 静态权重 ---------------- */

static Q1_Status v2_weight_create(Q1_Device device, const Q1_WeightDesc* desc, Q1_Weight* out_weight) {
    if (!out_weight)
        return Q1_EINVAL;
    *out_weight = NULL;
    if (!device || !desc || !desc->data || desc->out_features == 0 || desc->in_features == 0)
        return Q1_EINVAL;
    if (desc->format != Q1_WEIGHT_Q1_0_G128)
        return Q1_ENOTSUP;

    uint32_t tile_n = device->info.tile_n;
    uint32_t tile_k = device->info.tile_k;
    if ((desc->in_features % tile_k) != 0)
        return Q1_EINVAL;

    uint32_t k_tiles = desc->in_features / tile_k;
    uint32_t n_tiles = (desc->out_features + tile_n - 1u) / tile_n;
    if ((uint64_t)desc->out_features > SIZE_MAX / k_tiles)
        return Q1_EINVAL;

    size_t expected_bytes = (size_t)desc->out_features * k_tiles * Q1_V2_WEIGHT_REC_BYTES;
    if (desc->bytes != expected_bytes)
        return Q1_EINVAL;

    size_t total_dma_bytes = 0;
    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        uint32_t n_off = nt * tile_n;
        uint32_t n_len = (desc->out_features - n_off < tile_n) ? (desc->out_features - n_off) : tile_n;
        size_t chunk_bytes = Q1_ALIGN_UP((size_t)n_len * Q1_V2_WEIGHT_REC_BYTES, device->info.dma_align);
        total_dma_bytes += chunk_bytes * k_tiles;
    }

    Q1_Weight w = calloc(1, sizeof *w);
    if (!w)
        return Q1_ENOMEM;
    w->tile_addrs = malloc((size_t)n_tiles * k_tiles * sizeof(uint32_t));
    if (!w->tile_addrs) {
        free(w);
        return Q1_ENOMEM;
    }

    const Q1_DrvOps* dops = device->drv_ops;
    Q1_Status st = dops->mem_alloc(device->drv, total_dma_bytes, &w->mem);
    if (st != Q1_OK) {
        free(w->tile_addrs);
        free(w);
        return st;
    }

    uint8_t* dst_base      = (uint8_t*)dops->mem_ptr(w->mem);
    uint32_t phy_base      = (uint32_t)dops->mem_phy_addr(w->mem);
    const uint8_t* src_raw = (const uint8_t*)desc->data;
    size_t src_row_bytes   = (size_t)k_tiles * Q1_V2_WEIGHT_REC_BYTES;

    memset(dst_base, 0, total_dma_bytes);
    size_t cursor = 0;
    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        uint32_t n_off = nt * tile_n;
        uint32_t n_len = (desc->out_features - n_off < tile_n) ? (desc->out_features - n_off) : tile_n;
        size_t chunk_bytes = Q1_ALIGN_UP((size_t)n_len * Q1_V2_WEIGHT_REC_BYTES, device->info.dma_align);

        for (uint32_t kt = 0; kt < k_tiles; kt++) {
            w->tile_addrs[(size_t)nt * k_tiles + kt] = phy_base + (uint32_t)cursor;
            uint8_t* tile_dst = dst_base + cursor;
            for (uint32_t ch = 0; ch < n_len; ch++) {
                const uint8_t* src_rec = src_raw +
                                         (size_t)(n_off + ch) * src_row_bytes +
                                         (size_t)kt * Q1_V2_WEIGHT_REC_BYTES;
                memcpy(tile_dst + (size_t)ch * Q1_V2_WEIGHT_REC_BYTES, src_rec, Q1_V2_WEIGHT_REC_BYTES);
            }
            cursor += chunk_bytes;
        }
    }

    dops->mem_sync(w->mem, 0, total_dma_bytes, Q1_SYNC_TO_DEVICE);

    w->hdr.ops = &g_q1_accel_v2_ops;
    w->owner   = device;
    w->n       = desc->out_features;
    w->k       = desc->in_features;
    w->n_tiles = n_tiles;
    w->k_tiles = k_tiles;
    device->weight_count++;
    *out_weight = w;
    return Q1_OK;
}

static void v2_weight_destroy(Q1_Weight weight) {
    if (!weight)
        return;
    weight->owner->weight_count--;
    weight->owner->drv_ops->mem_free(weight->mem);
    free(weight->tile_addrs);
    free(weight);
}

static void v2_weight_shape(Q1_Weight weight, uint32_t* out_n, uint32_t* out_k) {
    if (out_n) *out_n = weight ? weight->n : 0u;
    if (out_k) *out_k = weight ? weight->k : 0u;
}

/* ---------------- 零拷贝共享缓冲区 ---------------- */

static Q1_Status v2_buffer_alloc(Q1_Device device, size_t bytes, Q1_Buffer* out_buffer) {
    if (!out_buffer)
        return Q1_EINVAL;
    *out_buffer = NULL;
    if (!device || bytes == 0)
        return Q1_EINVAL;

    Q1_Buffer buf = calloc(1, sizeof *buf);
    if (!buf)
        return Q1_ENOMEM;
    Q1_Status st = device->drv_ops->mem_alloc(device->drv, bytes, &buf->mem);
    if (st != Q1_OK) {
        free(buf);
        return st;
    }
    buf->hdr.ops = &g_q1_accel_v2_ops;
    buf->owner   = device;
    device->buffer_count++;
    *out_buffer = buf;
    return Q1_OK;
}

static void v2_buffer_free(Q1_Buffer buffer) {
    if (!buffer)
        return;
    buffer->owner->buffer_count--;
    buffer->owner->drv_ops->mem_free(buffer->mem);
    free(buffer);
}

static void* v2_buffer_ptr(Q1_Buffer buffer) {
    return buffer ? buffer->owner->drv_ops->mem_ptr(buffer->mem) : NULL;
}

static size_t v2_buffer_size(Q1_Buffer buffer) {
    return buffer ? buffer->owner->drv_ops->mem_size(buffer->mem) : 0u;
}

static Q1_Status v2_buffer_sync(Q1_Buffer buffer, size_t offset, size_t bytes, Q1_SyncDir dir) {
    if (!buffer)
        return Q1_EINVAL;
    return buffer->owner->drv_ops->mem_sync(buffer->mem, offset, bytes, dir);
}

/* ---------------- 命令录制、编译与重放 ---------------- */

static void free_compiled_cmd(Q1_Cmd cmd) {
    if (cmd->insn_mem) {
        cmd->owner->drv_ops->mem_free(cmd->insn_mem);
        cmd->insn_mem = NULL;
    }
    free(cmd->segs);
    cmd->segs      = NULL;
    cmd->seg_count = 0;
    cmd->compiled  = 0;
}

static Q1_Status v2_cmd_create(Q1_Device device, Q1_Cmd* out_cmd) {
    if (!out_cmd)
        return Q1_EINVAL;
    *out_cmd = NULL;
    if (!device)
        return Q1_EINVAL;

    Q1_Cmd cmd = calloc(1, sizeof *cmd);
    if (!cmd)
        return Q1_ENOMEM;
    cmd->hdr.ops = &g_q1_accel_v2_ops;
    cmd->owner   = device;
    device->cmd_count++;
    *out_cmd = cmd;
    return Q1_OK;
}

static void v2_cmd_destroy(Q1_Cmd cmd) {
    if (!cmd)
        return;
    free_compiled_cmd(cmd);
    free(cmd->ops);
    cmd->owner->cmd_count--;
    free(cmd);
}

static Q1_Status v2_cmd_reset(Q1_Cmd cmd) {
    if (!cmd)
        return Q1_EINVAL;
    free_compiled_cmd(cmd);
    cmd->op_count = 0;
    return Q1_OK;
}

static Q1_Status v2_cmd_matmul(Q1_Cmd cmd,
                               Q1_Weight weight,
                               const Q1_View* input,
                               const Q1_View* output,
                               uint32_t rows,
                               const Q1_Epilogue* epilogue) {
    if (!cmd || cmd->compiled)
        return Q1_EINVAL;

    Q1_Caps caps;
    v2_device_get_caps(cmd->owner, &caps);
    Q1_Status st = check_ownership(cmd->owner, weight, input, output, epilogue);
    if (st != Q1_OK)
        return st;

    size_t in_stride = 0, out_stride = 0;
    st = q1_validate_matmul(caps.align_bytes, caps.in_dtypes, caps.out_dtypes,
                            rows, weight->k, weight->n,
                            input, output, epilogue, &in_stride, &out_stride);
    if (st != Q1_OK)
        return st;

    if (cmd->op_count == cmd->op_cap) {
        size_t new_cap = cmd->op_cap ? cmd->op_cap * 2u : 8u;
        HwOp* new_ops = realloc(cmd->ops, new_cap * sizeof *new_ops);
        if (!new_ops)
            return Q1_ENOMEM;
        cmd->ops    = new_ops;
        cmd->op_cap = new_cap;
    }

    HwOp* op = &cmd->ops[cmd->op_count++];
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

static Q1_Status v2_cmd_compile(Q1_Cmd cmd) {
    if (!cmd || cmd->compiled || cmd->op_count == 0)
        return Q1_EINVAL;

    Q1_Device dev = cmd->owner;
    const Q1_DrvOps* dops = dev->drv_ops;
    size_t max_insns = 0;
    for (size_t i = 0; i < cmd->op_count; i++)
        max_insns += max_insns_for_op(&dev->info, &cmd->ops[i]);

    HwSegment* segs = calloc(cmd->op_count, sizeof *segs);
    if (!segs)
        return Q1_ENOMEM;

    Q1_DrvMem insn_mem = NULL;
    Q1_Status st = dops->mem_alloc(dev->drv, max_insns * Q1_V2_INSN_BYTES, &insn_mem);
    if (st != Q1_OK) {
        free(segs);
        return st;
    }

    uint8_t* insn_ptr = (uint8_t*)dops->mem_ptr(insn_mem);
    size_t seg_idx = 0;
    uint32_t total_emitted = 0;
    uint32_t cur_src_stride = 0, cur_dst_stride = 0;
    int strides_valid = 0;
    int open_seg = 0;

    for (size_t i = 0; i < cmd->op_count; i++) {
        const HwOp* op = &cmd->ops[i];
        if (!open_seg) {
            segs[seg_idx].insn_offset  = total_emitted * Q1_V2_INSN_BYTES;
            segs[seg_idx].insn_count   = 0;
            segs[seg_idx].op_count     = 0;
            segs[seg_idx].logical_macs = 0;
            strides_valid = 0;
            open_seg = 1;
        }

        uint32_t n_insns = emit_matmul_insns(dev, op,
                                             insn_ptr + (size_t)total_emitted * Q1_V2_INSN_BYTES,
                                             &cur_src_stride, &cur_dst_stride, &strides_valid);
        total_emitted += n_insns;
        segs[seg_idx].insn_count   += n_insns;
        segs[seg_idx].op_count     += 1u;
        segs[seg_idx].logical_macs += (uint64_t)op->rows * op->weight->n * op->weight->k;

        if (op->has_epilogue) {
            segs[seg_idx].has_sw_epilogue = 1;
            segs[seg_idx].epi_rows        = op->rows;
            segs[seg_idx].epi_cols_n      = op->weight->n;
            segs[seg_idx].epi_output      = op->output;
            segs[seg_idx].epi_out_stride  = op->out_stride;
            segs[seg_idx].epilogue        = op->epilogue;
            seg_idx++;
            open_seg = 0;
        }
    }
    if (open_seg)
        seg_idx++;

    dops->mem_sync(insn_mem, 0, (size_t)total_emitted * Q1_V2_INSN_BYTES, Q1_SYNC_TO_DEVICE);

    cmd->insn_mem  = insn_mem;
    cmd->segs      = segs;
    cmd->seg_count = seg_idx;
    cmd->compiled  = 1;
    return Q1_OK;
}

static void sync_epilogue_inputs_from_device(uint32_t align_bytes,
                                             uint32_t rows,
                                             uint32_t cols_n,
                                             const Q1_Epilogue* ep) {
    if (!ep)
        return;
    if (ep->scale.buffer) {
        size_t span = (size_t)cols_n * Q1_DTypeSize(ep->scale.dtype);
        Q1_BufferSync(ep->scale.buffer, ep->scale.offset, span, Q1_SYNC_FROM_DEVICE);
    }
    if (ep->bias.buffer) {
        size_t span = (size_t)cols_n * Q1_DTypeSize(ep->bias.dtype);
        Q1_BufferSync(ep->bias.buffer, ep->bias.offset, span, Q1_SYNC_FROM_DEVICE);
    }
    if (ep->fuse != Q1_FUSE_NONE && ep->aux.buffer) {
        size_t row_bytes  = (size_t)cols_n * Q1_DTypeSize(ep->aux.dtype);
        size_t aux_stride = ep->aux.row_stride
                          ? ep->aux.row_stride
                          : Q1_ALIGN_UP(row_bytes, align_bytes);
        size_t span = (size_t)(rows - 1u) * aux_stride + row_bytes;
        Q1_BufferSync(ep->aux.buffer, ep->aux.offset, span, Q1_SYNC_FROM_DEVICE);
    }
}

static Q1_Status v2_cmd_run(Q1_Cmd cmd) {
    if (!cmd || !cmd->compiled)
        return Q1_EINVAL;

    Q1_Device dev = cmd->owner;
    const Q1_DrvOps* dops = dev->drv_ops;
    for (size_t s = 0; s < cmd->seg_count; s++) {
        const HwSegment* seg = &cmd->segs[s];
        Q1_Status st = dops->submit(dev->drv, cmd->insn_mem,
                                    seg->insn_offset, seg->insn_count, NULL);
        if (st != Q1_OK)
            return st;

        dev->perf.submit_calls++;
        dev->perf.matmul_ops   += seg->op_count;
        dev->perf.logical_macs += seg->logical_macs;
        dev->perf.hw_insns     += seg->insn_count;

        if (seg->has_sw_epilogue) {
            size_t span = (size_t)(seg->epi_rows - 1u) * seg->epi_out_stride +
                          (size_t)seg->epi_cols_n * Q1_DTypeSize(seg->epi_output.dtype);
            Q1_BufferSync(seg->epi_output.buffer, seg->epi_output.offset, span, Q1_SYNC_FROM_DEVICE);
            sync_epilogue_inputs_from_device(dev->info.dma_align, seg->epi_rows,
                                             seg->epi_cols_n, &seg->epilogue);
            q1_exec_epilogue_sw(seg->epi_rows, seg->epi_cols_n,
                                &seg->epi_output, seg->epi_out_stride, &seg->epilogue);
            Q1_BufferSync(seg->epi_output.buffer, seg->epi_output.offset, span, Q1_SYNC_TO_DEVICE);
            dev->perf.epilogue_sw_ops++;
        }
    }
    return Q1_OK;
}

static Q1_Status v2_matmul(Q1_Device device,
                           Q1_Weight weight,
                           const Q1_View* input,
                           const Q1_View* output,
                           uint32_t rows,
                           const Q1_Epilogue* epilogue) {
    if (!device)
        return Q1_EINVAL;

    Q1_Caps caps;
    v2_device_get_caps(device, &caps);
    Q1_Status st = check_ownership(device, weight, input, output, epilogue);
    if (st != Q1_OK)
        return st;

    size_t in_stride = 0, out_stride = 0;
    st = q1_validate_matmul(caps.align_bytes, caps.in_dtypes, caps.out_dtypes,
                            rows, weight->k, weight->n,
                            input, output, epilogue, &in_stride, &out_stride);
    if (st != Q1_OK)
        return st;

    HwOp op = {0};
    op.weight       = weight;
    op.input        = *input;
    op.output       = *output;
    op.in_stride    = in_stride;
    op.out_stride   = out_stride;
    op.rows         = rows;
    op.has_epilogue = q1_has_epilogue(epilogue);
    if (op.has_epilogue)
        op.epilogue = *epilogue;

    const Q1_DrvOps* dops = device->drv_ops;
    size_t need_bytes = max_insns_for_op(&device->info, &op) * Q1_V2_INSN_BYTES;
    if (need_bytes > device->eager_insn_cap) {
        Q1_DrvMem new_mem = NULL;
        st = dops->mem_alloc(device->drv, need_bytes, &new_mem);
        if (st != Q1_OK)
            return st;
        if (device->eager_insn_mem)
            dops->mem_free(device->eager_insn_mem);
        device->eager_insn_mem = new_mem;
        device->eager_insn_cap = need_bytes;
    }

    uint32_t src_stride = 0, dst_stride = 0;
    int strides_valid = 0;
    uint32_t n_insns = emit_matmul_insns(device, &op,
                                         (uint8_t*)dops->mem_ptr(device->eager_insn_mem),
                                         &src_stride, &dst_stride, &strides_valid);
    dops->mem_sync(device->eager_insn_mem, 0, (size_t)n_insns * Q1_V2_INSN_BYTES, Q1_SYNC_TO_DEVICE);

    st = dops->submit(device->drv, device->eager_insn_mem, 0, n_insns, NULL);
    if (st != Q1_OK)
        return st;

    device->perf.submit_calls++;
    device->perf.matmul_ops++;
    device->perf.logical_macs += (uint64_t)rows * weight->n * weight->k;
    device->perf.hw_insns     += n_insns;

    if (op.has_epilogue) {
        size_t span = (size_t)(rows - 1u) * out_stride +
                      (size_t)weight->n * Q1_DTypeSize(output->dtype);
        Q1_BufferSync(output->buffer, output->offset, span, Q1_SYNC_FROM_DEVICE);
        sync_epilogue_inputs_from_device(device->info.dma_align, rows, weight->n, &op.epilogue);
        q1_exec_epilogue_sw(rows, weight->n, output, out_stride, &op.epilogue);
        Q1_BufferSync(output->buffer, output->offset, span, Q1_SYNC_TO_DEVICE);
        device->perf.epilogue_sw_ops++;
    }
    return Q1_OK;
}

static Q1_Driver v2_device_get_driver(Q1_Device device) {
    return device ? device->drv : NULL;
}

static Q1_DrvMem v2_buffer_get_drv_mem(Q1_Buffer buffer) {
    return buffer ? buffer->mem : NULL;
}

static Q1_DrvMem v2_cmd_get_insn_mem(Q1_Cmd cmd, size_t* out_byte_offset, uint32_t* out_insn_count) {
    if (out_byte_offset) *out_byte_offset = 0u;
    if (out_insn_count)  *out_insn_count  = 0u;
    if (!cmd || !cmd->compiled || cmd->seg_count != 1u || cmd->segs[0].has_sw_epilogue)
        return NULL;
    if (out_byte_offset) *out_byte_offset = cmd->segs[0].insn_offset;
    if (out_insn_count)  *out_insn_count  = cmd->segs[0].insn_count;
    return cmd->insn_mem;
}

const Q1_AccelOps g_q1_accel_v2_ops = {
    .name               = "v2",
    .wrap_driver        = v2_wrap_driver,
    .device_close       = v2_device_close,
    .device_get_caps    = v2_device_get_caps,
    .device_get_perf    = v2_device_get_perf,
    .device_reset_perf  = v2_device_reset_perf,
    .weight_create      = v2_weight_create,
    .weight_destroy     = v2_weight_destroy,
    .weight_shape       = v2_weight_shape,
    .buffer_alloc       = v2_buffer_alloc,
    .buffer_free        = v2_buffer_free,
    .buffer_ptr         = v2_buffer_ptr,
    .buffer_size        = v2_buffer_size,
    .buffer_sync        = v2_buffer_sync,
    .cmd_create         = v2_cmd_create,
    .cmd_destroy        = v2_cmd_destroy,
    .cmd_reset          = v2_cmd_reset,
    .cmd_matmul         = v2_cmd_matmul,
    .cmd_compile        = v2_cmd_compile,
    .cmd_run            = v2_cmd_run,
    .matmul             = v2_matmul,
    .device_get_driver  = v2_device_get_driver,
    .buffer_get_drv_mem = v2_buffer_get_drv_mem,
    .cmd_get_insn_mem   = v2_cmd_get_insn_mem
};
