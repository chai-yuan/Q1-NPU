/*
 * q1-accel-hw.c —— 构建在 q1-driver.h 之上的硬件命令流编译与执行后端。
 *
 * 核心职责：
 * 1. Q1_WeightCreate：直接将 GGUF Q1_0 18B 原始块一次性重排进连续的 DMA Tile 内存（零中间拆装）；
 * 2. Q1_CmdCompile  ：把连续的 MatMul 算子编译为紧凑的 64-bit 硬件指令流（跨算子复用 Stride 寄存器、
 *                     自动切分 M/N/K 二维分块，零 bounce scratch 拷贝）；
 * 3. Q1_CmdRun      ：直接通过 Q1_DrvSubmit 发射已固化的指令流，对硬件尚未原生支持的 Epilogue
 *                     阶段在主机映射缓冲区上透明衔接。
 */

#include "q1-accel-internal.h"

#include <stdlib.h>
#include <string.h>

/* 当前 v2 硬件 64-bit 原子指令操作码（对应 bnn_top_controller.sv） */
#define ISA_OP_SET_SRC_STRIDE 0x01ull
#define ISA_OP_SET_DST_STRIDE 0x02ull
#define ISA_OP_LOAD_WEIGHT    0x10ull
#define ISA_OP_COMPUTE        0x20ull
#define ISA_OP_WRITEBACK      0x30ull

#define Q1_G128_RECORD_BYTES  18u

struct q1_device {
    Q1_Driver drv;
    Q1_DrvInfo info;
    size_t weight_count;
    size_t buffer_count;
    size_t cmd_count;
    Q1_Perf perf;

    /* 供即时单算子 Q1_MatMul 复用的内部命令流句柄，避免每次临时分配 Q1_DrvMem。 */
    Q1_DrvMem eager_insn_mem;
    size_t eager_insn_cap;
};

struct q1_weight {
    Q1_Device owner;
    uint32_t n;
    uint32_t k;
    uint32_t n_tiles;
    uint32_t k_tiles;
    Q1_DrvMem mem;          /* 单一连续 DMA 分配，消除成千上万次碎片化块分配 */
    uint32_t* tile_addrs;   /* [n_tiles * k_tiles] 每个 16B 对齐分块的设备物理地址 */
};

struct q1_buffer {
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

/*
 * 编译后的执行段：
 * 连续不含软件兜底 Epilogue 的多个 MatMul 会自动合并进同一个纯硬件指令段（单次 DrvSubmit）！
 */
typedef struct {
    uint32_t insn_offset;   /* 在 cmd->insn_mem 中的字节偏移 */
    uint32_t insn_count;    /* 指令条数 */
    uint32_t op_count;      /* 本段包含的 MatMul 算子数 */
    uint64_t logical_macs;  /* 本段包含的逻辑乘加总数 */
    int has_sw_epilogue;    /* 本段末尾是否紧跟一次主机软件 Epilogue */
    uint32_t epi_rows;
    uint32_t epi_cols_n;
    Q1_View epi_output;
    size_t epi_out_stride;
    Q1_Epilogue epilogue;
} HwSegment;

struct q1_cmd {
    Q1_Device owner;
    HwOp* ops;
    size_t op_count;
    size_t op_cap;

    int compiled;
    Q1_DrvMem insn_mem;
    HwSegment* segs;
    size_t seg_count;
};

static inline void write_u64_le(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; i++)
        p[i] = (uint8_t)(v >> (i * 8));
}

/* 计算单个 MatMul 最多需要的 64-bit 指令条数上界。 */
static size_t max_insns_for_op(const Q1_DrvInfo* info, const HwOp* op) {
    uint32_t m_tiles = (op->rows + info->tile_m - 1u) / info->tile_m;
    uint32_t n_tiles = op->weight->n_tiles;
    uint32_t k_tiles = op->weight->k_tiles;
    /* 最多 2 条 SET_STRIDE + 每个 (mt, nt) 块 (2 * k_tiles + 1 条 WRITEBACK) */
    return 2u + (size_t)m_tiles * n_tiles * (2u * k_tiles + 1u);
}

/*
 * 将一个 MatMul 算子的二维分块指令序列追加到指令缓冲中。
 * 利用 *io_src_stride / *io_dst_stride 跨算子消除重复的 SET_STRIDE 指令。
 */
static uint32_t emit_matmul_insns(const Q1_DrvInfo* info,
                                  const HwOp* op,
                                  uint8_t* dst_insns,
                                  uint32_t* io_src_stride,
                                  uint32_t* io_dst_stride,
                                  int* io_strides_valid) {
    const Q1_Weight w = op->weight;
    uint32_t count = 0;
    uint64_t input_mode = (op->input.dtype == Q1_DTYPE_I8)      ? 1ull
                        : (op->input.dtype == Q1_DTYPE_Q8_G128) ? 2ull
                        :                                         0ull;
    size_t tile_in_bytes = (op->input.dtype == Q1_DTYPE_Q8_G128)
                         ? Q1_Q8_G128_BLOCK_BYTES
                         : ((size_t)info->tile_k * Q1_DTypeSize(op->input.dtype));
    size_t out_elem = Q1_DTypeSize(op->output.dtype);

    uint32_t in_base  = (uint32_t)(Q1_DrvMemPhyAddr(op->input.buffer->mem) + op->input.offset);
    uint32_t out_base = (uint32_t)(Q1_DrvMemPhyAddr(op->output.buffer->mem) + op->output.offset);

    uint32_t tile_m = info->tile_m;
    uint32_t tile_n = info->tile_n;

    for (uint32_t m_off = 0; m_off < op->rows; m_off += tile_m) {
        uint32_t m_len = (op->rows - m_off < tile_m) ? (op->rows - m_off) : tile_m;
        uint32_t want_src_stride = (m_len > 1u) ? (uint32_t)op->in_stride : 0u;
        uint32_t want_dst_stride = (m_len > 1u) ? (uint32_t)op->out_stride : 0u;

        if (!*io_strides_valid || *io_src_stride != want_src_stride) {
            uint64_t inst = ((uint64_t)want_src_stride << 32) | ISA_OP_SET_SRC_STRIDE;
            write_u64_le(dst_insns + (size_t)count++ * 8u, inst);
            *io_src_stride = want_src_stride;
        }
        if (!*io_strides_valid || *io_dst_stride != want_dst_stride) {
            uint64_t inst = ((uint64_t)want_dst_stride << 32) | ISA_OP_SET_DST_STRIDE;
            write_u64_le(dst_insns + (size_t)count++ * 8u, inst);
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
                uint64_t load_inst = ((uint64_t)w_addr << 32) |
                                     ((uint64_t)n_len << 16) |
                                     ISA_OP_LOAD_WEIGHT;
                write_u64_le(dst_insns + (size_t)count++ * 8u, load_inst);

                uint32_t x_addr = row_in_base + (uint32_t)((size_t)kt * tile_in_bytes);
                uint64_t comp_inst = ((uint64_t)x_addr << 32) |
                                     (kt != 0u ? (1ull << 24) : 0ull) |
                                     (input_mode << 25) |
                                     ((uint64_t)m_len << 8) |
                                     ISA_OP_COMPUTE;
                write_u64_le(dst_insns + (size_t)count++ * 8u, comp_inst);
            }

            uint32_t y_addr = row_out_base + (uint32_t)((size_t)n_off * out_elem);
            uint64_t wb_inst = ((uint64_t)y_addr << 32) | ISA_OP_WRITEBACK;
            write_u64_le(dst_insns + (size_t)count++ * 8u, wb_inst);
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

Q1_Status Q1_DeviceOpen(uint32_t device_index, Q1_Device* out_device) {
    if (!out_device)
        return Q1_EINVAL;
    *out_device = NULL;

    Q1_Driver drv = NULL;
    Q1_Status st = Q1_DrvOpen(device_index, &drv);
    if (st != Q1_OK)
        return st;

    Q1_DrvInfo info;
    st = Q1_DrvGetInfo(drv, &info);
    if (st != Q1_OK || info.insn_bytes != 8u || info.tile_k != 128u) {
        Q1_DrvClose(drv);
        return st != Q1_OK ? st : Q1_ENOTSUP;
    }

    Q1_Device dev = calloc(1, sizeof *dev);
    if (!dev) {
        Q1_DrvClose(drv);
        return Q1_ENOMEM;
    }
    dev->drv  = drv;
    dev->info = info;
    *out_device = dev;
    return Q1_OK;
}

Q1_Status Q1_DeviceClose(Q1_Device device) {
    if (!device)
        return Q1_EINVAL;
    if (device->weight_count != 0 || device->buffer_count != 0 || device->cmd_count != 0)
        return Q1_EBUSY;

    if (device->eager_insn_mem)
        Q1_DrvMemFree(device->eager_insn_mem);

    Q1_Status st = Q1_DrvClose(device->drv);
    free(device);
    return st;
}

Q1_Status Q1_DeviceGetCaps(Q1_Device device, Q1_Caps* out_caps) {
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
    out_caps->hw_epilogues   = 0u; /* 当前 hw/v2 暂未硬化后处理，由后端软件透明完成 */
    out_caps->tile_m         = device->info.tile_m;
    out_caps->tile_n         = device->info.tile_n;
    out_caps->tile_k         = device->info.tile_k;
    return Q1_OK;
}

Q1_Status Q1_DeviceGetPerf(Q1_Device device, Q1_Perf* out_perf) {
    if (!device || !out_perf)
        return Q1_EINVAL;
    *out_perf = device->perf;
    return Q1_OK;
}

Q1_Status Q1_DeviceResetPerf(Q1_Device device) {
    if (!device)
        return Q1_EINVAL;
    memset(&device->perf, 0, sizeof device->perf);
    return Q1_OK;
}

/* ---------------- 静态权重（直接从 Q1_0 原始 18B 块流排入设备 Tile） ---------------- */

Q1_Status Q1_WeightCreate(Q1_Device device, const Q1_WeightDesc* desc, Q1_Weight* out_weight) {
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

    size_t expected_bytes = (size_t)desc->out_features * k_tiles * Q1_G128_RECORD_BYTES;
    if (desc->bytes != expected_bytes)
        return Q1_EINVAL;

    /* 计算单一连续 DMA 内存所需字节数（每个 (nt, kt) 分块按 dma_align 对齐）。 */
    size_t total_dma_bytes = 0;
    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        uint32_t n_off = nt * tile_n;
        uint32_t n_len = (desc->out_features - n_off < tile_n) ? (desc->out_features - n_off) : tile_n;
        size_t chunk_bytes = Q1_ALIGN_UP((size_t)n_len * Q1_G128_RECORD_BYTES, device->info.dma_align);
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

    Q1_Status st = Q1_DrvMemAlloc(device->drv, total_dma_bytes, &w->mem);
    if (st != Q1_OK) {
        free(w->tile_addrs);
        free(w);
        return st;
    }

    uint8_t* dst_base      = (uint8_t*)Q1_DrvMemPtr(w->mem);
    uint32_t phy_base      = (uint32_t)Q1_DrvMemPhyAddr(w->mem);
    const uint8_t* src_raw = (const uint8_t*)desc->data;
    size_t src_row_bytes   = (size_t)k_tiles * Q1_G128_RECORD_BYTES;

    memset(dst_base, 0, total_dma_bytes);
    size_t cursor = 0;
    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        uint32_t n_off = nt * tile_n;
        uint32_t n_len = (desc->out_features - n_off < tile_n) ? (desc->out_features - n_off) : tile_n;
        size_t chunk_bytes = Q1_ALIGN_UP((size_t)n_len * Q1_G128_RECORD_BYTES, device->info.dma_align);

        for (uint32_t kt = 0; kt < k_tiles; kt++) {
            w->tile_addrs[(size_t)nt * k_tiles + kt] = phy_base + (uint32_t)cursor;
            uint8_t* tile_dst = dst_base + cursor;
            /* 直接拷贝原始 18B Q1_0 块，无需拆解/重装 scale 与 bits！ */
            for (uint32_t ch = 0; ch < n_len; ch++) {
                const uint8_t* src_rec = src_raw +
                                         (size_t)(n_off + ch) * src_row_bytes +
                                         (size_t)kt * Q1_G128_RECORD_BYTES;
                memcpy(tile_dst + (size_t)ch * Q1_G128_RECORD_BYTES, src_rec, Q1_G128_RECORD_BYTES);
            }
            cursor += chunk_bytes;
        }
    }

    Q1_DrvMemSync(w->mem, 0, total_dma_bytes, Q1_SYNC_TO_DEVICE);

    w->owner   = device;
    w->n       = desc->out_features;
    w->k       = desc->in_features;
    w->n_tiles = n_tiles;
    w->k_tiles = k_tiles;
    device->weight_count++;
    *out_weight = w;
    return Q1_OK;
}

void Q1_WeightDestroy(Q1_Weight weight) {
    if (!weight)
        return;
    weight->owner->weight_count--;
    Q1_DrvMemFree(weight->mem);
    free(weight->tile_addrs);
    free(weight);
}

void Q1_WeightShape(Q1_Weight weight, uint32_t* out_n, uint32_t* out_k) {
    if (out_n) *out_n = weight ? weight->n : 0u;
    if (out_k) *out_k = weight ? weight->k : 0u;
}

/* ---------------- 零拷贝共享缓冲区 ---------------- */

Q1_Status Q1_BufferAlloc(Q1_Device device, size_t bytes, Q1_Buffer* out_buffer) {
    if (!out_buffer)
        return Q1_EINVAL;
    *out_buffer = NULL;
    if (!device || bytes == 0)
        return Q1_EINVAL;

    Q1_Buffer buf = calloc(1, sizeof *buf);
    if (!buf)
        return Q1_ENOMEM;
    Q1_Status st = Q1_DrvMemAlloc(device->drv, bytes, &buf->mem);
    if (st != Q1_OK) {
        free(buf);
        return st;
    }
    buf->owner = device;
    device->buffer_count++;
    *out_buffer = buf;
    return Q1_OK;
}

void Q1_BufferFree(Q1_Buffer buffer) {
    if (!buffer)
        return;
    buffer->owner->buffer_count--;
    Q1_DrvMemFree(buffer->mem);
    free(buffer);
}

void* Q1_BufferPtr(Q1_Buffer buffer) {
    return buffer ? Q1_DrvMemPtr(buffer->mem) : NULL;
}

size_t Q1_BufferSize(Q1_Buffer buffer) {
    return buffer ? Q1_DrvMemSize(buffer->mem) : 0u;
}

Q1_Status Q1_BufferSync(Q1_Buffer buffer, size_t offset, size_t bytes, Q1_SyncDir dir) {
    if (!buffer)
        return Q1_EINVAL;
    return Q1_DrvMemSync(buffer->mem, offset, bytes, dir);
}

/* ---------------- 命令录制、编译与重放 ---------------- */

static void free_compiled_cmd(Q1_Cmd cmd) {
    if (cmd->insn_mem) {
        Q1_DrvMemFree(cmd->insn_mem);
        cmd->insn_mem = NULL;
    }
    free(cmd->segs);
    cmd->segs      = NULL;
    cmd->seg_count = 0;
    cmd->compiled  = 0;
}

Q1_Status Q1_CmdCreate(Q1_Device device, Q1_Cmd* out_cmd) {
    if (!out_cmd)
        return Q1_EINVAL;
    *out_cmd = NULL;
    if (!device)
        return Q1_EINVAL;

    Q1_Cmd cmd = calloc(1, sizeof *cmd);
    if (!cmd)
        return Q1_ENOMEM;
    cmd->owner = device;
    device->cmd_count++;
    *out_cmd = cmd;
    return Q1_OK;
}

void Q1_CmdDestroy(Q1_Cmd cmd) {
    if (!cmd)
        return;
    free_compiled_cmd(cmd);
    free(cmd->ops);
    cmd->owner->cmd_count--;
    free(cmd);
}

Q1_Status Q1_CmdReset(Q1_Cmd cmd) {
    if (!cmd)
        return Q1_EINVAL;
    free_compiled_cmd(cmd);
    cmd->op_count = 0;
    return Q1_OK;
}

Q1_Status Q1_CmdMatMul(Q1_Cmd cmd,
                       Q1_Weight weight,
                       const Q1_View* input,
                       const Q1_View* output,
                       uint32_t rows,
                       const Q1_Epilogue* epilogue) {
    if (!cmd || cmd->compiled)
        return Q1_EINVAL;

    Q1_Caps caps;
    Q1_DeviceGetCaps(cmd->owner, &caps);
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

Q1_Status Q1_CmdCompile(Q1_Cmd cmd) {
    if (!cmd || cmd->compiled || cmd->op_count == 0)
        return Q1_EINVAL;

    Q1_Device dev = cmd->owner;
    size_t max_insns = 0;
    for (size_t i = 0; i < cmd->op_count; i++)
        max_insns += max_insns_for_op(&dev->info, &cmd->ops[i]);

    HwSegment* segs = calloc(cmd->op_count, sizeof *segs);
    if (!segs)
        return Q1_ENOMEM;

    Q1_DrvMem insn_mem = NULL;
    Q1_Status st = Q1_DrvMemAlloc(dev->drv, max_insns * 8u, &insn_mem);
    if (st != Q1_OK) {
        free(segs);
        return st;
    }

    uint8_t* insn_ptr = (uint8_t*)Q1_DrvMemPtr(insn_mem);
    size_t seg_idx = 0;
    uint32_t total_emitted = 0;
    uint32_t cur_src_stride = 0, cur_dst_stride = 0;
    int strides_valid = 0;
    int open_seg = 0;

    for (size_t i = 0; i < cmd->op_count; i++) {
        const HwOp* op = &cmd->ops[i];
        if (!open_seg) {
            segs[seg_idx].insn_offset = total_emitted * 8u;
            segs[seg_idx].insn_count  = 0;
            segs[seg_idx].op_count    = 0;
            segs[seg_idx].logical_macs = 0;
            strides_valid = 0; /* 新提交段首算子显式刷新硬件步长寄存器 */
            open_seg = 1;
        }

        uint32_t n_insns = emit_matmul_insns(&dev->info, op,
                                             insn_ptr + (size_t)total_emitted * 8u,
                                             &cur_src_stride, &cur_dst_stride, &strides_valid);
        total_emitted += n_insns;
        segs[seg_idx].insn_count   += n_insns;
        segs[seg_idx].op_count     += 1u;
        segs[seg_idx].logical_macs += (uint64_t)op->rows * op->weight->n * op->weight->k;

        /* 若当前算子携带主机软件兜底 Epilogue，则在此处切段，待硬件算完本段后执行软件后处理。 */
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

    Q1_DrvMemSync(insn_mem, 0, (size_t)total_emitted * 8u, Q1_SYNC_TO_DEVICE);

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

Q1_Status Q1_CmdRun(Q1_Cmd cmd) {
    if (!cmd || !cmd->compiled)
        return Q1_EINVAL;

    Q1_Device dev = cmd->owner;
    for (size_t s = 0; s < cmd->seg_count; s++) {
        const HwSegment* seg = &cmd->segs[s];
        uint64_t cycles = 0;
        Q1_Status st = Q1_DrvSubmit(dev->drv, cmd->insn_mem,
                                    seg->insn_offset, seg->insn_count, &cycles);
        if (st != Q1_OK)
            return st;

        dev->perf.submit_calls++;
        dev->perf.matmul_ops   += seg->op_count;
        dev->perf.logical_macs += seg->logical_macs;
        dev->perf.hw_insns     += seg->insn_count;
        dev->perf.hw_cycles    += cycles;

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

Q1_Status Q1_MatMul(Q1_Device device,
                    Q1_Weight weight,
                    const Q1_View* input,
                    const Q1_View* output,
                    uint32_t rows,
                    const Q1_Epilogue* epilogue) {
    if (!device)
        return Q1_EINVAL;

    Q1_Caps caps;
    Q1_DeviceGetCaps(device, &caps);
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

    size_t need_bytes = max_insns_for_op(&device->info, &op) * 8u;
    if (need_bytes > device->eager_insn_cap) {
        Q1_DrvMem new_mem = NULL;
        st = Q1_DrvMemAlloc(device->drv, need_bytes, &new_mem);
        if (st != Q1_OK)
            return st;
        if (device->eager_insn_mem)
            Q1_DrvMemFree(device->eager_insn_mem);
        device->eager_insn_mem = new_mem;
        device->eager_insn_cap = need_bytes;
    }

    uint32_t src_stride = 0, dst_stride = 0;
    int strides_valid = 0;
    uint32_t n_insns = emit_matmul_insns(&device->info, &op,
                                         (uint8_t*)Q1_DrvMemPtr(device->eager_insn_mem),
                                         &src_stride, &dst_stride, &strides_valid);
    Q1_DrvMemSync(device->eager_insn_mem, 0, (size_t)n_insns * 8u, Q1_SYNC_TO_DEVICE);

    uint64_t cycles = 0;
    st = Q1_DrvSubmit(device->drv, device->eager_insn_mem, 0, n_insns, &cycles);
    if (st != Q1_OK)
        return st;

    device->perf.submit_calls++;
    device->perf.matmul_ops++;
    device->perf.logical_macs += (uint64_t)rows * weight->n * weight->k;
    device->perf.hw_insns     += n_insns;
    device->perf.hw_cycles    += cycles;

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

/* ---------------- 底层逃生通道 ---------------- */

Q1_Driver Q1_DeviceGetDriver(Q1_Device device) {
    return device ? device->drv : NULL;
}

Q1_DrvMem Q1_BufferGetDrvMem(Q1_Buffer buffer) {
    return buffer ? buffer->mem : NULL;
}

Q1_DrvMem Q1_CmdGetInsnMem(Q1_Cmd cmd, size_t* out_byte_offset, uint32_t* out_insn_count) {
    if (out_byte_offset) *out_byte_offset = 0u;
    if (out_insn_count)  *out_insn_count  = 0u;
    if (!cmd || !cmd->compiled || cmd->seg_count != 1u || cmd->segs[0].has_sw_epilogue)
        return NULL;
    if (out_byte_offset) *out_byte_offset = cmd->segs[0].insn_offset;
    if (out_insn_count)  *out_insn_count  = cmd->segs[0].insn_count;
    return cmd->insn_mem;
}
