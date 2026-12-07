/*
 * q1-accel-v3.c —— 构建在 Q1_DrvOps + isa/v3/q1-isa-v3.h 之上的 hw/v3 加速后端。
 *
 * 特点：
 * 1. 全部驱动调用经注入的 drv_ops 完成，零底层传输符号依赖，可直接编入 .so 推理包；
 * 2. 原生硬件卸载全部 7 种 Epilogue（Scale / Bias / ReLU / SiLU / GELU / ADD / MUL），
 *    设备打开时预计算并常驻 SiLU 与 GELU 的 66 项 FP16 PWL LUT；
 * 3. 编译产物按 SPEC §5.4 保守充分条件（单段各 FIFO <= 32 条）自动切段，
 *    并在提交前经过 q1_v3_verify_stream() 自检，防止非法字段、死锁或信号量溢出。
 */

#include "q1-accel-internal.h"
#include "../isa/v3/q1-isa-v3.h"
#include "../isa/v3/q1-v3-verify.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define V3_PWL_SLOT_BYTES   272u /* Q1_ALIGN_UP(264, 16) */
#define V3_MAX_Q_PER_SEG    (Q1_V3_FIFO_DEPTH - 1u) /* 留 1 槽给 OP_FINISH */

struct q1_device {
    Q1_DeviceHeader hdr;
    Q1_Driver drv;
    const Q1_DrvOps* drv_ops;
    Q1_DrvInfo info;
    size_t weight_count;
    size_t buffer_count;
    size_t cmd_count;
    Q1_Perf perf;

    /* 常驻 DMA 的 PWL LUT 表（[0]=SiLU, [1]=GELU） */
    Q1_DrvMem pwl_mem;
    uint32_t pwl_silu_addr;
    uint32_t pwl_gelu_addr;

    /* 供即时单算子 Q1_MatMul 复用的内部指令缓冲 */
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
    uint32_t* nt_base_addrs;  /* [n_tiles] 每个 N-tile 起始物理地址 */
    uint32_t* nt_chunk_bytes; /* [n_tiles] 该 N-tile 内相邻 K-tile 的字节步长 */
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
} V3Op;

typedef struct {
    uint32_t insn_offset;
    uint32_t insn_count;
    uint32_t op_count;
    uint64_t logical_macs;
} V3Segment;

struct q1_cmd {
    Q1_ObjHeader hdr;
    Q1_Device owner;
    V3Op* ops;
    size_t op_count;
    size_t op_cap;

    int compiled;
    Q1_DrvMem insn_mem;
    V3Segment* segs;
    size_t seg_count;
};

/* ---------------- PWL LUT 生成（66 项 {b_fp16, k_fp16}） ---------------- */

static float eval_act_ref(float x, Q1_ActType act) {
    if (act == Q1_ACT_SILU)
        return x / (1.0f + expf(-x));
    if (act == Q1_ACT_GELU)
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    return x;
}

static void fill_pwl_lut(uint8_t* dst, Q1_ActType act) {
    for (uint32_t i = 0; i < 64u; i++) {
        float x0 = -8.0f + 0.25f * (float)i;
        float x1 = x0 + 0.25f;
        float y0 = eval_act_ref(x0, act);
        float y1 = eval_act_ref(x1, act);
        float k  = (y1 - y0) / 0.25f;
        float b  = y0 - k * x0;
        uint16_t k_h = q1_f32_to_fp16(k);
        uint16_t b_h = q1_f32_to_fp16(b);
        dst[i * 4u + 0u] = (uint8_t)(k_h & 0xFFu);
        dst[i * 4u + 1u] = (uint8_t)(k_h >> 8);
        dst[i * 4u + 2u] = (uint8_t)(b_h & 0xFFu);
        dst[i * 4u + 3u] = (uint8_t)(b_h >> 8);
    }
    /* idx 64: x < -8.0 => (k=0, b=0) */
    uint16_t h0 = q1_f32_to_fp16(0.0f);
    uint16_t h1 = q1_f32_to_fp16(1.0f);
    dst[64u * 4u + 0u] = (uint8_t)(h0 & 0xFFu);
    dst[64u * 4u + 1u] = (uint8_t)(h0 >> 8);
    dst[64u * 4u + 2u] = (uint8_t)(h0 & 0xFFu);
    dst[64u * 4u + 3u] = (uint8_t)(h0 >> 8);
    /* idx 65: x >= +8.0 => (k=1, b=0) for SiLU / GELU */
    dst[65u * 4u + 0u] = (uint8_t)(h1 & 0xFFu);
    dst[65u * 4u + 1u] = (uint8_t)(h1 >> 8);
    dst[65u * 4u + 2u] = (uint8_t)(h0 & 0xFFu);
    dst[65u * 4u + 3u] = (uint8_t)(h0 >> 8);
}

/* ---------------- 动态指令缓冲与保守切段发射器 ---------------- */

typedef struct {
    uint8_t* insns;
    uint32_t insn_count;
    uint32_t insn_cap;

    V3Segment* segs;
    size_t seg_count;
    size_t seg_cap;

    /* 当前开放段状态 */
    int      seg_open;
    uint32_t seg_start_insn;
    uint32_t q_load;
    uint32_t q_comp;
    uint32_t q_store;
    int      has_prev_tile;   /* 本段内是否已有前一个 tile 的 STORE */
    Q1_ActType loaded_pwl;    /* 本段内已装载的 PWL 类型 */
} V3EmitBuf;

static void emit_buf_free(V3EmitBuf* eb) {
    free(eb->insns);
    free(eb->segs);
    memset(eb, 0, sizeof *eb);
}

static int emit_push_insn(V3EmitBuf* eb, Q1_V3Insn insn, uint32_t target_q) {
    if (eb->insn_count == eb->insn_cap) {
        uint32_t new_cap = eb->insn_cap ? eb->insn_cap * 2u : 64u;
        uint8_t* p = realloc(eb->insns, (size_t)new_cap * Q1_V3_INSN_BYTES);
        if (!p)
            return 0;
        eb->insns    = p;
        eb->insn_cap = new_cap;
    }
    q1_v3_write_insn_le(eb->insns + (size_t)eb->insn_count * Q1_V3_INSN_BYTES, insn);
    eb->insn_count++;
    if (target_q == Q1_V3_QUEUE_LOAD)         eb->q_load++;
    else if (target_q == Q1_V3_QUEUE_COMPUTE) eb->q_comp++;
    else                                      eb->q_store++;
    return 1;
}

static int emit_ensure_seg_open(V3EmitBuf* eb) {
    if (eb->seg_open)
        return 1;
    if (eb->seg_count == eb->seg_cap) {
        size_t new_cap = eb->seg_cap ? eb->seg_cap * 2u : 8u;
        V3Segment* p = realloc(eb->segs, new_cap * sizeof *p);
        if (!p)
            return 0;
        eb->segs    = p;
        eb->seg_cap = new_cap;
    }
    V3Segment* seg = &eb->segs[eb->seg_count];
    memset(seg, 0, sizeof *seg);
    seg->insn_offset   = eb->insn_count * Q1_V3_INSN_BYTES;
    eb->seg_start_insn = eb->insn_count;
    eb->q_load         = 0;
    eb->q_comp         = 0;
    eb->q_store        = 0;
    eb->has_prev_tile  = 0;
    eb->loaded_pwl     = Q1_ACT_NONE;
    eb->seg_open       = 1;
    return 1;
}

static int emit_close_seg(V3EmitBuf* eb) {
    if (!eb->seg_open)
        return 1;
    if (!emit_push_insn(eb, q1_v3_insn_finish(0u), Q1_V3_QUEUE_STORE))
        return 0;

    V3Segment* seg = &eb->segs[eb->seg_count];
    seg->insn_count = eb->insn_count - eb->seg_start_insn;

    Q1_V3VerifyResult vr;
    if (!q1_v3_verify_stream(eb->insns + seg->insn_offset, seg->insn_count, 1, &vr))
        return 0;

    eb->seg_count++;
    eb->seg_open = 0;
    return 1;
}

static uint32_t act_fmt_from_dtype(Q1_DType dt) {
    if (dt == Q1_DTYPE_I8)      return Q1_V3_ACT_FMT_INT8;
    if (dt == Q1_DTYPE_Q8_G128) return Q1_V3_ACT_FMT_Q8_G128;
    return Q1_V3_ACT_FMT_BF16;
}

static Q1_Status emit_v3_op(Q1_Device dev, const V3Op* op, V3EmitBuf* eb) {
    const Q1_DrvOps* dops = dev->drv_ops;
    const Q1_Weight w = op->weight;
    const Q1_Epilogue* ep = op->has_epilogue ? &op->epilogue : NULL;

    uint32_t act_fmt = act_fmt_from_dtype(op->input.dtype);
    size_t tile_in_bytes = (op->input.dtype == Q1_DTYPE_Q8_G128)
                         ? Q1_Q8_G128_BLOCK_BYTES
                         : ((size_t)Q1_V3_TILE_K * Q1_DTypeSize(op->input.dtype));
    size_t out_elem = Q1_DTypeSize(op->output.dtype);

    uint32_t in_base  = (uint32_t)(dops->mem_phy_addr(op->input.buffer->mem)  + op->input.offset);
    uint32_t out_base = (uint32_t)(dops->mem_phy_addr(op->output.buffer->mem) + op->output.offset);

    uint32_t scale_base = (ep && ep->scale.buffer)
                        ? (uint32_t)(dops->mem_phy_addr(ep->scale.buffer->mem) + ep->scale.offset)
                        : 0u;
    uint32_t bias_base  = (ep && ep->bias.buffer)
                        ? (uint32_t)(dops->mem_phy_addr(ep->bias.buffer->mem) + ep->bias.offset)
                        : 0u;
    uint32_t aux_base   = (ep && ep->fuse != Q1_FUSE_NONE && ep->aux.buffer)
                        ? (uint32_t)(dops->mem_phy_addr(ep->aux.buffer->mem) + ep->aux.offset)
                        : 0u;
    size_t aux_stride = 0;
    if (ep && ep->fuse != Q1_FUSE_NONE && ep->aux.buffer) {
        aux_stride = ep->aux.row_stride
                   ? ep->aux.row_stride
                   : Q1_DefaultStride(w->n, ep->aux.dtype);
    }

    uint32_t act_mode = Q1_V3_ACT_MODE_NONE;
    int need_pwl = 0;
    if (ep) {
        if (ep->act == Q1_ACT_RELU) {
            act_mode = Q1_V3_ACT_MODE_RELU;
        } else if (ep->act == Q1_ACT_SILU || ep->act == Q1_ACT_GELU) {
            act_mode = Q1_V3_ACT_MODE_PWL_LUT;
            need_pwl = 1;
        }
    }
    uint32_t fuse_mode = (ep && ep->fuse == Q1_FUSE_ADD) ? Q1_V3_FUSE_ADD
                       : (ep && ep->fuse == Q1_FUSE_MUL) ? Q1_V3_FUSE_MUL
                       :                                   Q1_V3_FUSE_NONE;
    uint32_t scale_en = (ep && ep->scale.buffer) ? 1u : 0u;
    uint32_t bias_en  = (ep && ep->bias.buffer)  ? 1u : 0u;
    uint32_t aux_loads_per_tile = scale_en + bias_en + (fuse_mode != Q1_V3_FUSE_NONE ? 1u : 0u);

    /* 不同算子之间保持清晰段边界，杜绝跨算子 DDR RAW 与 PWL 覆盖冒险。 */
    if (eb->seg_open && !emit_close_seg(eb))
        return Q1_EIO;

    int op_accounted = 0;

    for (uint32_t m_off = 0; m_off < op->rows; m_off += Q1_V3_MAX_ROWS) {
        uint32_t m_len = (op->rows - m_off < Q1_V3_MAX_ROWS) ? (op->rows - m_off) : Q1_V3_MAX_ROWS;
        int act_resident = ((uint32_t)m_len * w->k_tiles <= Q1_V3_ACT_SLOTS);

        uint32_t max_k_per_gemm = act_resident
                                ? Q1_V3_WGT_SLOTS
                                : (Q1_V3_ACT_SLOTS / m_len);
        if (max_k_per_gemm > Q1_V3_WGT_SLOTS)
            max_k_per_gemm = Q1_V3_WGT_SLOTS;

        uint32_t k_passes = (w->k_tiles + max_k_per_gemm - 1u) / max_k_per_gemm;
        uint32_t row_in_base  = in_base  + (uint32_t)((size_t)m_off * op->in_stride);
        uint32_t row_out_base = out_base + (uint32_t)((size_t)m_off * op->out_stride);
        uint32_t row_aux_base = aux_base + (uint32_t)((size_t)m_off * aux_stride);
        uint32_t x_stride     = (m_len > 1u) ? (uint32_t)op->in_stride : 0u;

        /* 每个 M-tile 按 32 深保守队列上限分批发射 N-tiles，每批内全双缓冲流水。 */
        uint32_t nt = 0;
        while (nt < w->n_tiles) {
            if (!emit_ensure_seg_open(eb))
                return Q1_ENOMEM;

            /* 段首：若启用 PWL LUT，先装填（Load 顺序执行，首条 WGT 的 push_next / Aux 的 push_prev 覆盖就绪） */
            if (need_pwl) {
                uint32_t lut_addr = (ep->act == Q1_ACT_SILU) ? dev->pwl_silu_addr : dev->pwl_gelu_addr;
                if (!emit_push_insn(eb,
                        q1_v3_insn_load(Q1_V3_DEP_NONE, Q1_V3_DST_PWL_LUT, 0u, 0u,
                                        0u, 1u, Q1_V3_PWL_ENTRIES, 0u, lut_addr, 0u),
                        Q1_V3_QUEUE_LOAD))
                    return Q1_ENOMEM;
                eb->loaded_pwl = ep->act;
            }

            /* 若当前 M-tile 激活可常驻 Act Bank 0，段首一次性加载全部 K 块！ */
            if (act_resident) {
                if (!emit_push_insn(eb,
                        q1_v3_insn_load(Q1_V3_DEP_NONE, Q1_V3_DST_ACT, 0u, act_fmt,
                                        0u, m_len, w->k_tiles, m_len, row_in_base, x_stride),
                        Q1_V3_QUEUE_LOAD))
                    return Q1_ENOMEM;
            }

            uint32_t tile_load_cost  = (act_resident ? k_passes : (k_passes * 2u)) + aux_loads_per_tile;
            uint32_t tile_comp_cost  = k_passes;
            uint32_t tile_store_cost = 1u;

            uint32_t local_t  = 0; /* 本段内已发射的 N-tile 序号（控制 Acc/Aux Ping-Pong） */
            uint32_t wgt_step = 0; /* 本段内已发射的 K-pass 序号（控制 Wgt/(非驻留Act) Ping-Pong） */

            while (nt < w->n_tiles) {
                if (local_t > 0 &&
                    (eb->q_load  + tile_load_cost  > V3_MAX_Q_PER_SEG ||
                     eb->q_comp  + tile_comp_cost  > V3_MAX_Q_PER_SEG ||
                     eb->q_store + tile_store_cost > V3_MAX_Q_PER_SEG)) {
                    break;
                }

                uint32_t n_off    = nt * Q1_V3_MAX_COLS;
                uint32_t n_len    = (w->n - n_off < Q1_V3_MAX_COLS) ? (w->n - n_off) : Q1_V3_MAX_COLS;
                uint32_t acc_bank = local_t & 1u;
                uint32_t aux_bank = local_t & 1u;

                for (uint32_t pass = 0; pass < k_passes; pass++) {
                    uint32_t kt      = pass * max_k_per_gemm;
                    uint32_t k_chunk = (w->k_tiles - kt < max_k_per_gemm) ? (w->k_tiles - kt) : max_k_per_gemm;
                    uint32_t wb      = wgt_step & 1u;
                    uint32_t ab      = act_resident ? 0u : wb;
                    uint32_t act_slot = act_resident ? (kt * m_len) : 0u;

                    /* Wgt (与非驻留 Act) 双缓冲：wgt_step >= 2 时等待前前轮 GEMM 释放同一 bank */
                    uint32_t wait_comp_dep = (wgt_step >= 2u) ? Q1_V3_DEP_POP_NEXT : Q1_V3_DEP_NONE;

                    if (!act_resident) {
                        uint32_t x_addr = row_in_base + (uint32_t)((size_t)kt * tile_in_bytes);
                        if (!emit_push_insn(eb,
                                q1_v3_insn_load(wait_comp_dep, Q1_V3_DST_ACT, ab, act_fmt,
                                                0u, m_len, k_chunk, m_len, x_addr, x_stride),
                                Q1_V3_QUEUE_LOAD))
                            return Q1_ENOMEM;
                        wait_comp_dep = Q1_V3_DEP_NONE;
                    }

                    uint32_t w_addr = w->nt_base_addrs[nt] + kt * w->nt_chunk_bytes[nt];
                    if (!emit_push_insn(eb,
                            q1_v3_insn_load(wait_comp_dep | Q1_V3_DEP_PUSH_NEXT,
                                            Q1_V3_DST_WGT, wb, 0u,
                                            0u, k_chunk, n_len, 0u, w_addr, 0u),
                            Q1_V3_QUEUE_LOAD))
                        return Q1_ENOMEM;

                    uint32_t gemm_dep = Q1_V3_DEP_POP_PREV | Q1_V3_DEP_PUSH_PREV;
                    if (pass == 0 && local_t >= 2u)
                        gemm_dep |= Q1_V3_DEP_POP_NEXT; /* 等待前前个 N-tile 的 STORE 释放同一 Acc Bank */
                    if (pass + 1u == k_passes)
                        gemm_dep |= Q1_V3_DEP_PUSH_NEXT; /* 累加完毕，通知 STORE 排空该 Acc Bank */

                    if (!emit_push_insn(eb,
                            q1_v3_insn_gemm(gemm_dep, ab, wb, acc_bank, pass > 0 ? 1u : 0u,
                                            k_chunk, m_len, n_len, act_slot, m_len, 0u),
                            Q1_V3_QUEUE_COMPUTE))
                        return Q1_ENOMEM;

                    wgt_step++;
                }

                /* Aux (Scale / Bias / AuxMat) 双缓冲加载到 aux_bank */
                if (aux_loads_per_tile > 0) {
                    uint32_t epi_idx = 0;
                    if (scale_en) {
                        epi_idx++;
                        uint32_t dep = Q1_V3_DEP_NONE;
                        if (epi_idx == 1u && local_t >= 2u) dep |= Q1_V3_DEP_POP_PREV;
                        if (epi_idx == aux_loads_per_tile)  dep |= Q1_V3_DEP_PUSH_PREV;
                        uint32_t s_addr = scale_base + (uint32_t)((size_t)n_off * out_elem);
                        if (!emit_push_insn(eb,
                                q1_v3_insn_load(dep, Q1_V3_DST_AUX_SCALE_BIAS, aux_bank, Q1_V3_AUX_FMT_SCALE,
                                                0u, 1u, n_len, 0u, s_addr, 0u),
                                Q1_V3_QUEUE_LOAD))
                            return Q1_ENOMEM;
                    }
                    if (bias_en) {
                        epi_idx++;
                        uint32_t dep = Q1_V3_DEP_NONE;
                        if (epi_idx == 1u && local_t >= 2u) dep |= Q1_V3_DEP_POP_PREV;
                        if (epi_idx == aux_loads_per_tile)  dep |= Q1_V3_DEP_PUSH_PREV;
                        uint32_t b_addr = bias_base + (uint32_t)((size_t)n_off * out_elem);
                        if (!emit_push_insn(eb,
                                q1_v3_insn_load(dep, Q1_V3_DST_AUX_SCALE_BIAS, aux_bank, Q1_V3_AUX_FMT_BIAS,
                                                0u, 1u, n_len, 0u, b_addr, 0u),
                                Q1_V3_QUEUE_LOAD))
                            return Q1_ENOMEM;
                    }
                    if (fuse_mode != Q1_V3_FUSE_NONE) {
                        epi_idx++;
                        uint32_t dep = Q1_V3_DEP_NONE;
                        if (epi_idx == 1u && local_t >= 2u) dep |= Q1_V3_DEP_POP_PREV;
                        if (epi_idx == aux_loads_per_tile)  dep |= Q1_V3_DEP_PUSH_PREV;
                        uint32_t a_addr = row_aux_base + (uint32_t)((size_t)n_off * out_elem);
                        uint32_t a_stride = (m_len > 1u) ? (uint32_t)aux_stride : 0u;
                        if (!emit_push_insn(eb,
                                q1_v3_insn_load(dep, Q1_V3_DST_AUX_MAT, aux_bank, 0u,
                                                0u, m_len, n_len, 0u, a_addr, a_stride),
                                Q1_V3_QUEUE_LOAD))
                            return Q1_ENOMEM;
                    }
                }

                /* OP_STORE：排空 acc_bank (+ aux_bank) 写回 DDR，并释放令牌给 t+2 */
                uint32_t store_dep = Q1_V3_DEP_POP_PREV | Q1_V3_DEP_PUSH_PREV;
                if (aux_loads_per_tile > 0)
                    store_dep |= Q1_V3_DEP_POP_NEXT | Q1_V3_DEP_PUSH_NEXT;

                uint32_t y_addr   = row_out_base + (uint32_t)((size_t)n_off * out_elem);
                uint32_t y_stride = (m_len > 1u) ? (uint32_t)op->out_stride : 0u;
                if (!emit_push_insn(eb,
                        q1_v3_insn_store(store_dep, acc_bank, aux_bank, scale_en, bias_en,
                                         act_mode, fuse_mode, Q1_V3_OUT_FMT_BF16,
                                         m_len, n_len, y_addr, y_stride),
                        Q1_V3_QUEUE_STORE))
                    return Q1_ENOMEM;

                if (!op_accounted) {
                    eb->segs[eb->seg_count].op_count     += 1u;
                    eb->segs[eb->seg_count].logical_macs += (uint64_t)op->rows * w->n * w->k;
                    op_accounted = 1;
                }

                local_t++;
                nt++;
            }

            if (!emit_close_seg(eb))
                return Q1_EIO;
        }
    }
    return Q1_OK;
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

static Q1_Status v3_wrap_driver(Q1_Driver drv, const Q1_DrvOps* drv_ops, Q1_Device* out_device) {
    if (!out_device)
        return Q1_EINVAL;
    *out_device = NULL;
    if (!drv || !drv_ops)
        return Q1_EINVAL;

    Q1_DrvInfo info;
    Q1_Status st = drv_ops->get_info(drv, &info);
    if (st != Q1_OK || info.hw_id != Q1_HW_ID_V3 ||
        info.insn_bytes != Q1_V3_INSN_BYTES || info.tile_k != Q1_V3_TILE_K)
        return st != Q1_OK ? st : Q1_ENOTSUP;

    Q1_Device dev = calloc(1, sizeof *dev);
    if (!dev)
        return Q1_ENOMEM;

    size_t pwl_total = (size_t)V3_PWL_SLOT_BYTES * 2u;
    st = drv_ops->mem_alloc(drv, pwl_total, &dev->pwl_mem);
    if (st != Q1_OK) {
        free(dev);
        return st;
    }
    uint8_t* pwl_ptr = (uint8_t*)drv_ops->mem_ptr(dev->pwl_mem);
    memset(pwl_ptr, 0, pwl_total);
    fill_pwl_lut(pwl_ptr, Q1_ACT_SILU);
    fill_pwl_lut(pwl_ptr + V3_PWL_SLOT_BYTES, Q1_ACT_GELU);
    drv_ops->mem_sync(dev->pwl_mem, 0, pwl_total, Q1_SYNC_TO_DEVICE);

    uint32_t pwl_base = (uint32_t)drv_ops->mem_phy_addr(dev->pwl_mem);
    dev->pwl_silu_addr = pwl_base;
    dev->pwl_gelu_addr = pwl_base + V3_PWL_SLOT_BYTES;

    dev->hdr.ops = &g_q1_accel_v3_ops;
    dev->drv     = drv;
    dev->drv_ops = drv_ops;
    dev->info    = info;
    *out_device  = dev;
    return Q1_OK;
}

static Q1_Status v3_device_close(Q1_Device device) {
    if (!device)
        return Q1_EINVAL;
    if (device->weight_count != 0 || device->buffer_count != 0 || device->cmd_count != 0)
        return Q1_EBUSY;

    if (device->eager_insn_mem)
        device->drv_ops->mem_free(device->eager_insn_mem);
    if (device->pwl_mem)
        device->drv_ops->mem_free(device->pwl_mem);

    free(device);
    return Q1_OK;
}

static Q1_Status v3_device_get_caps(Q1_Device device, Q1_Caps* out_caps) {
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
    out_caps->hw_epilogues   = Q1_HW_EPI_SCALE | Q1_HW_EPI_BIAS |
                               Q1_HW_EPI_RELU  | Q1_HW_EPI_SILU | Q1_HW_EPI_GELU |
                               Q1_HW_EPI_ADD   | Q1_HW_EPI_MUL;
    out_caps->tile_m         = device->info.tile_m;
    out_caps->tile_n         = device->info.tile_n;
    out_caps->tile_k         = device->info.tile_k;
    return Q1_OK;
}

static Q1_Status v3_device_get_perf(Q1_Device device, Q1_Perf* out_perf) {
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

static Q1_Status v3_device_reset_perf(Q1_Device device) {
    if (!device)
        return Q1_EINVAL;
    memset(&device->perf, 0, sizeof device->perf);
    if (device->drv_ops->perf_reset)
        return device->drv_ops->perf_reset(device->drv);
    return Q1_OK;
}

/* ---------------- 静态权重 ---------------- */

static Q1_Status v3_weight_create(Q1_Device device, const Q1_WeightDesc* desc, Q1_Weight* out_weight) {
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

    size_t expected_bytes = (size_t)desc->out_features * k_tiles * Q1_V3_WEIGHT_REC_BYTES;
    if (desc->bytes != expected_bytes)
        return Q1_EINVAL;

    size_t total_dma_bytes = 0;
    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        uint32_t n_off = nt * tile_n;
        uint32_t n_len = (desc->out_features - n_off < tile_n) ? (desc->out_features - n_off) : tile_n;
        size_t chunk_bytes = Q1_ALIGN_UP((size_t)n_len * Q1_V3_WEIGHT_REC_BYTES, device->info.dma_align);
        total_dma_bytes += chunk_bytes * k_tiles;
    }

    Q1_Weight w = calloc(1, sizeof *w);
    if (!w)
        return Q1_ENOMEM;
    w->nt_base_addrs  = malloc((size_t)n_tiles * sizeof(uint32_t));
    w->nt_chunk_bytes = malloc((size_t)n_tiles * sizeof(uint32_t));
    if (!w->nt_base_addrs || !w->nt_chunk_bytes) {
        free(w->nt_base_addrs);
        free(w->nt_chunk_bytes);
        free(w);
        return Q1_ENOMEM;
    }

    const Q1_DrvOps* dops = device->drv_ops;
    Q1_Status st = dops->mem_alloc(device->drv, total_dma_bytes, &w->mem);
    if (st != Q1_OK) {
        free(w->nt_base_addrs);
        free(w->nt_chunk_bytes);
        free(w);
        return st;
    }

    uint8_t* dst_base      = (uint8_t*)dops->mem_ptr(w->mem);
    uint32_t phy_base      = (uint32_t)dops->mem_phy_addr(w->mem);
    const uint8_t* src_raw = (const uint8_t*)desc->data;
    size_t src_row_bytes   = (size_t)k_tiles * Q1_V3_WEIGHT_REC_BYTES;

    memset(dst_base, 0, total_dma_bytes);
    size_t cursor = 0;
    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        uint32_t n_off = nt * tile_n;
        uint32_t n_len = (desc->out_features - n_off < tile_n) ? (desc->out_features - n_off) : tile_n;
        size_t chunk_bytes = Q1_ALIGN_UP((size_t)n_len * Q1_V3_WEIGHT_REC_BYTES, device->info.dma_align);

        w->nt_base_addrs[nt]  = phy_base + (uint32_t)cursor;
        w->nt_chunk_bytes[nt] = (uint32_t)chunk_bytes;

        for (uint32_t kt = 0; kt < k_tiles; kt++) {
            uint8_t* tile_dst = dst_base + cursor;
            for (uint32_t ch = 0; ch < n_len; ch++) {
                const uint8_t* src_rec = src_raw +
                                         (size_t)(n_off + ch) * src_row_bytes +
                                         (size_t)kt * Q1_V3_WEIGHT_REC_BYTES;
                memcpy(tile_dst + (size_t)ch * Q1_V3_WEIGHT_REC_BYTES, src_rec, Q1_V3_WEIGHT_REC_BYTES);
            }
            cursor += chunk_bytes;
        }
    }

    dops->mem_sync(w->mem, 0, total_dma_bytes, Q1_SYNC_TO_DEVICE);

    w->hdr.ops = &g_q1_accel_v3_ops;
    w->owner   = device;
    w->n       = desc->out_features;
    w->k       = desc->in_features;
    w->n_tiles = n_tiles;
    w->k_tiles = k_tiles;
    device->weight_count++;
    *out_weight = w;
    return Q1_OK;
}

static void v3_weight_destroy(Q1_Weight weight) {
    if (!weight)
        return;
    weight->owner->weight_count--;
    weight->owner->drv_ops->mem_free(weight->mem);
    free(weight->nt_base_addrs);
    free(weight->nt_chunk_bytes);
    free(weight);
}

static void v3_weight_shape(Q1_Weight weight, uint32_t* out_n, uint32_t* out_k) {
    if (out_n) *out_n = weight ? weight->n : 0u;
    if (out_k) *out_k = weight ? weight->k : 0u;
}

/* ---------------- 零拷贝共享缓冲区 ---------------- */

static Q1_Status v3_buffer_alloc(Q1_Device device, size_t bytes, Q1_Buffer* out_buffer) {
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
    buf->hdr.ops = &g_q1_accel_v3_ops;
    buf->owner   = device;
    device->buffer_count++;
    *out_buffer = buf;
    return Q1_OK;
}

static void v3_buffer_free(Q1_Buffer buffer) {
    if (!buffer)
        return;
    buffer->owner->buffer_count--;
    buffer->owner->drv_ops->mem_free(buffer->mem);
    free(buffer);
}

static void* v3_buffer_ptr(Q1_Buffer buffer) {
    return buffer ? buffer->owner->drv_ops->mem_ptr(buffer->mem) : NULL;
}

static size_t v3_buffer_size(Q1_Buffer buffer) {
    return buffer ? buffer->owner->drv_ops->mem_size(buffer->mem) : 0u;
}

static Q1_Status v3_buffer_sync(Q1_Buffer buffer, size_t offset, size_t bytes, Q1_SyncDir dir) {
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

static Q1_Status v3_cmd_create(Q1_Device device, Q1_Cmd* out_cmd) {
    if (!out_cmd)
        return Q1_EINVAL;
    *out_cmd = NULL;
    if (!device)
        return Q1_EINVAL;

    Q1_Cmd cmd = calloc(1, sizeof *cmd);
    if (!cmd)
        return Q1_ENOMEM;
    cmd->hdr.ops = &g_q1_accel_v3_ops;
    cmd->owner   = device;
    device->cmd_count++;
    *out_cmd = cmd;
    return Q1_OK;
}

static void v3_cmd_destroy(Q1_Cmd cmd) {
    if (!cmd)
        return;
    free_compiled_cmd(cmd);
    free(cmd->ops);
    cmd->owner->cmd_count--;
    free(cmd);
}

static Q1_Status v3_cmd_reset(Q1_Cmd cmd) {
    if (!cmd)
        return Q1_EINVAL;
    free_compiled_cmd(cmd);
    cmd->op_count = 0;
    return Q1_OK;
}

static Q1_Status v3_cmd_matmul(Q1_Cmd cmd,
                               Q1_Weight weight,
                               const Q1_View* input,
                               const Q1_View* output,
                               uint32_t rows,
                               const Q1_Epilogue* epilogue) {
    if (!cmd || cmd->compiled)
        return Q1_EINVAL;

    Q1_Caps caps = {0};
    v3_device_get_caps(cmd->owner, &caps);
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
        V3Op* new_ops = realloc(cmd->ops, new_cap * sizeof *new_ops);
        if (!new_ops)
            return Q1_ENOMEM;
        cmd->ops    = new_ops;
        cmd->op_cap = new_cap;
    }

    V3Op* op = &cmd->ops[cmd->op_count++];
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

static Q1_Status v3_cmd_compile(Q1_Cmd cmd) {
    if (!cmd || cmd->compiled || cmd->op_count == 0)
        return Q1_EINVAL;

    Q1_Device dev = cmd->owner;
    const Q1_DrvOps* dops = dev->drv_ops;

    V3EmitBuf eb;
    memset(&eb, 0, sizeof eb);

    for (size_t i = 0; i < cmd->op_count; i++) {
        Q1_Status st = emit_v3_op(dev, &cmd->ops[i], &eb);
        if (st != Q1_OK) {
            emit_buf_free(&eb);
            return st;
        }
    }
    if (!emit_close_seg(&eb)) {
        emit_buf_free(&eb);
        return Q1_EIO;
    }

    size_t total_bytes = (size_t)eb.insn_count * Q1_V3_INSN_BYTES;
    Q1_DrvMem insn_mem = NULL;
    Q1_Status st = dops->mem_alloc(dev->drv, total_bytes, &insn_mem);
    if (st != Q1_OK) {
        emit_buf_free(&eb);
        return st;
    }
    memcpy(dops->mem_ptr(insn_mem), eb.insns, total_bytes);
    dops->mem_sync(insn_mem, 0, total_bytes, Q1_SYNC_TO_DEVICE);

    free(eb.insns);
    cmd->insn_mem  = insn_mem;
    cmd->segs      = eb.segs;
    cmd->seg_count = eb.seg_count;
    cmd->compiled  = 1;
    return Q1_OK;
}

static Q1_Status v3_cmd_run(Q1_Cmd cmd) {
    if (!cmd || !cmd->compiled)
        return Q1_EINVAL;

    Q1_Device dev = cmd->owner;
    const Q1_DrvOps* dops = dev->drv_ops;
    for (size_t s = 0; s < cmd->seg_count; s++) {
        const V3Segment* seg = &cmd->segs[s];
        Q1_Status st = dops->submit(dev->drv, cmd->insn_mem,
                                    seg->insn_offset, seg->insn_count, NULL);
        if (st != Q1_OK)
            return st;

        dev->perf.submit_calls++;
        dev->perf.matmul_ops   += seg->op_count;
        dev->perf.logical_macs += seg->logical_macs;
        dev->perf.hw_insns     += seg->insn_count;
    }
    return Q1_OK;
}

static Q1_Status v3_matmul(Q1_Device device,
                           Q1_Weight weight,
                           const Q1_View* input,
                           const Q1_View* output,
                           uint32_t rows,
                           const Q1_Epilogue* epilogue) {
    if (!device)
        return Q1_EINVAL;

    Q1_Caps caps;
    v3_device_get_caps(device, &caps);
    Q1_Status st = check_ownership(device, weight, input, output, epilogue);
    if (st != Q1_OK)
        return st;

    size_t in_stride = 0, out_stride = 0;
    st = q1_validate_matmul(caps.align_bytes, caps.in_dtypes, caps.out_dtypes,
                            rows, weight->k, weight->n,
                            input, output, epilogue, &in_stride, &out_stride);
    if (st != Q1_OK)
        return st;

    V3Op op = {0};
    op.weight       = weight;
    op.input        = *input;
    op.output       = *output;
    op.in_stride    = in_stride;
    op.out_stride   = out_stride;
    op.rows         = rows;
    op.has_epilogue = q1_has_epilogue(epilogue);
    if (op.has_epilogue)
        op.epilogue = *epilogue;

    V3EmitBuf eb;
    memset(&eb, 0, sizeof eb);
    st = emit_v3_op(device, &op, &eb);
    if (st != Q1_OK || !emit_close_seg(&eb)) {
        emit_buf_free(&eb);
        return st != Q1_OK ? st : Q1_EIO;
    }

    const Q1_DrvOps* dops = device->drv_ops;
    size_t total_bytes = (size_t)eb.insn_count * Q1_V3_INSN_BYTES;
    if (total_bytes > device->eager_insn_cap) {
        Q1_DrvMem new_mem = NULL;
        st = dops->mem_alloc(device->drv, total_bytes, &new_mem);
        if (st != Q1_OK) {
            emit_buf_free(&eb);
            return st;
        }
        if (device->eager_insn_mem)
            dops->mem_free(device->eager_insn_mem);
        device->eager_insn_mem = new_mem;
        device->eager_insn_cap = total_bytes;
    }

    memcpy(dops->mem_ptr(device->eager_insn_mem), eb.insns, total_bytes);
    dops->mem_sync(device->eager_insn_mem, 0, total_bytes, Q1_SYNC_TO_DEVICE);

    for (size_t s = 0; s < eb.seg_count; s++) {
        const V3Segment* seg = &eb.segs[s];
        st = dops->submit(device->drv, device->eager_insn_mem,
                          seg->insn_offset, seg->insn_count, NULL);
        if (st != Q1_OK) {
            emit_buf_free(&eb);
            return st;
        }
        device->perf.submit_calls++;
        device->perf.matmul_ops   += seg->op_count;
        device->perf.logical_macs += seg->logical_macs;
        device->perf.hw_insns     += seg->insn_count;
    }

    emit_buf_free(&eb);
    return Q1_OK;
}

static Q1_Driver v3_device_get_driver(Q1_Device device) {
    return device ? device->drv : NULL;
}

static Q1_DrvMem v3_buffer_get_drv_mem(Q1_Buffer buffer) {
    return buffer ? buffer->mem : NULL;
}

static Q1_DrvMem v3_cmd_get_insn_mem(Q1_Cmd cmd, size_t* out_byte_offset, uint32_t* out_insn_count) {
    if (out_byte_offset) *out_byte_offset = 0u;
    if (out_insn_count)  *out_insn_count  = 0u;
    if (!cmd || !cmd->compiled || cmd->seg_count != 1u)
        return NULL;
    if (out_byte_offset) *out_byte_offset = cmd->segs[0].insn_offset;
    if (out_insn_count)  *out_insn_count  = cmd->segs[0].insn_count;
    return cmd->insn_mem;
}

const Q1_AccelOps g_q1_accel_v3_ops = {
    .name               = "v3",
    .wrap_driver        = v3_wrap_driver,
    .device_close       = v3_device_close,
    .device_get_caps    = v3_device_get_caps,
    .device_get_perf    = v3_device_get_perf,
    .device_reset_perf  = v3_device_reset_perf,
    .weight_create      = v3_weight_create,
    .weight_destroy     = v3_weight_destroy,
    .weight_shape       = v3_weight_shape,
    .buffer_alloc       = v3_buffer_alloc,
    .buffer_free        = v3_buffer_free,
    .buffer_ptr         = v3_buffer_ptr,
    .buffer_size        = v3_buffer_size,
    .buffer_sync        = v3_buffer_sync,
    .cmd_create         = v3_cmd_create,
    .cmd_destroy        = v3_cmd_destroy,
    .cmd_reset          = v3_cmd_reset,
    .cmd_matmul         = v3_cmd_matmul,
    .cmd_compile        = v3_cmd_compile,
    .cmd_run            = v3_cmd_run,
    .matmul             = v3_matmul,
    .device_get_driver  = v3_device_get_driver,
    .buffer_get_drv_mem = v3_buffer_get_drv_mem,
    .cmd_get_insn_mem   = v3_cmd_get_insn_mem
};
