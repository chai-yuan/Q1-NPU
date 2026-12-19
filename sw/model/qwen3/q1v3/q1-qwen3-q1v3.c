/*
 * q1-qwen3-q1v3.c —— 面向 Q1-NPU hw/v3 的专用 Qwen3 硬件推理包 (.so / .a)。
 *
 * 设计特点（完全绕过 accel/ 通用层，直接驱动 hw/v3 裸指令流）：
 * 1. required_hw_id = Q1_HW_ID_V3，仅链接 util/ 与 isa/v3/q1-v3-verify.c，零 accel 符号依赖；
 * 2. 直接通过宿主注入的 (Q1_Driver, const Q1_DrvOps*) 完成权重重排、DMA Arena 分配、
 *    128-bit 指令流提交，并通过 drv_ops->perf_read / perf_reset 读取 v3 硬件性能计数器；
 * 3. 针对 hw/v3 微架构特性做三项定向优化：
 *    - Q8_G128 激活压缩：RMSNorm 与 GQA Attention 输出直接打包为 Q8_G128（136B/128 维，
 *      较 BF16 减少 47% DDR 读带宽并免除片上在线量化）；FFN up 输出启用硬件原生
 *      OP_STORE(OUT_FMT_Q8_G128) 直写，供 down_proj 免量化读取；
 *    - 激活驻留与 QKV 融合：同一行块的多个 segment 可复用 Act Bank 0，
 *      Q / K / V 共享单次 OP_LOAD(ACT)，跨算子连续 Ping-Pong 双缓冲发射；
 *    - 自适应 act_resident 默认 Prefill Batch：未显式指定 --batch 时自动选取满足全层
 *      M * (max_K / 128) <= 128 的最大 4 倍数行块，避免 down_proj 触发非驻留重读。
 */

#define _POSIX_C_SOURCE 200809L

#include "../../llm.h"
#include "../../../isa/v3/q1-isa-v3.h"
#include "../../../isa/v3/q1-v3-verify.h"
#include "../../../util/q1-bpe.h"
#include "../../../util/q1-fp.h"
#include "../../../util/q1-gguf.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define QWEN3_GROUP       128u
#define QWEN3_MAX_LAYERS  128u
#define QWEN3_MAX_HEADS   256u
#define QWEN3_MAX_VOCAB   (1u << 20)
#define QWEN3_PI          3.14159265358979323846
#define V3_MAX_STORES_PER_SEG (Q1_V3_FIFO_DEPTH - 1u) /* Store 还要容纳 OP_FINISH */
#define V3_PWL_SLOT_BYTES     272u /* Q1_ALIGN_UP(264, 16) */
#define V3_Q8_G128_BYTES      136u

typedef struct {
    uint16_t scale_bf16;
    uint16_t reserved[3];
    int8_t   qs[128];
} V3BlockQ8G128;

static _Thread_local char g_v3_err[256];

static Q1_Status set_err(Q1_Status st, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_v3_err, sizeof g_v3_err, fmt, ap);
    va_end(ap);
    return st;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

/* ---------------- 底层 v3 权重与编译指令流 ---------------- */

typedef struct {
    uint32_t n;
    uint32_t k;
    uint32_t n_tiles;
    uint32_t k_tiles;
    Q1_DrvMem mem;
    uint32_t* nt_base_addrs;
    uint32_t* nt_chunk_bytes;
} V3Weight;

typedef struct {
    uint32_t insn_offset;
    uint32_t insn_count;
    uint32_t op_count;
    uint64_t logical_macs;
} V3Seg;

typedef struct {
    Q1_DrvMem insn_mem;
    V3Seg*    segs;
    size_t    seg_count;
} V3CompiledCmd;

typedef struct {
    uint8_t* insns;
    uint32_t insn_count;
    uint32_t insn_cap;

    V3Seg*   segs;
    size_t   seg_count;
    size_t   seg_cap;

    int      seg_open;
    uint32_t seg_start_insn;
    uint32_t q_load;
    uint32_t q_comp;
    uint32_t q_store;
} V3EmitBuf;

typedef struct {
    const V3Weight* weight;
    uint32_t        in_addr;
    uint32_t        in_stride;
    uint32_t        act_fmt;    /* Q1_V3_ACT_FMT_* */
    uint32_t        out_addr;
    uint32_t        out_stride;
    uint32_t        out_fmt;    /* Q1_V3_OUT_FMT_* */
    uint32_t        rows;
    uint32_t        act_mode;   /* Q1_V3_ACT_MODE_* */
    uint32_t        fuse_mode;  /* Q1_V3_FUSE_* */
    uint32_t        aux_addr;
    uint32_t        aux_stride;
} V3MatMulSpec;

typedef struct {
    float* attn_norm;
    float* ffn_norm;
    float* q_norm;
    float* k_norm;

    V3Weight wq, wk, wv, wo;
    V3Weight w_gate, w_up, w_down;

    /* Decode (M=1) 预编译指令流 */
    V3CompiledCmd cmd_qkv;
    V3CompiledCmd cmd_wo;
    V3CompiledCmd cmd_ffn;
} V3Layer;

struct q1_llm_ctx {
    Q1_Driver        drv;
    const Q1_DrvOps* dops;
    Q1_DrvInfo       drv_info;
    Q1_Bpe*          bpe;

    Q1_LlmConfig cfg;
    int          enable_stats;
    uint32_t     kv_dim;
    float        eps;
    float        rope_base;
    float        rope_freq_scale;
    float        rope_mscale;
    int32_t      rope_corr0;
    int32_t      rope_corr1;
    int          rope_yarn;

    /* 常驻 SiLU PWL LUT DMA 缓冲 */
    Q1_DrvMem pwl_mem;
    uint32_t  pwl_silu_addr;

    /* Prefill 动态复用指令缓冲 */
    Q1_DrvMem eager_insn_mem;
    size_t    eager_insn_cap;

    uint8_t*      emb_q1_0;
    float*        final_norm;
    V3Weight      lm_head;
    V3CompiledCmd cmd_lm_head;
    V3Layer*      layers;

    /* 单一零拷贝设备工作区 Arena */
    Q1_DrvMem ws;
    uint32_t  ws_phy;
    size_t    stride_c_bf16;
    size_t    stride_kv_bf16;
    size_t    stride_ff_bf16;
    size_t    stride_v_bf16;
    size_t    stride_c_q8;
    size_t    stride_ff_q8;

    size_t off_x;
    size_t off_tmp;
    size_t off_norm_q8;
    size_t off_q;
    size_t off_k;
    size_t off_v;
    size_t off_attn_q8;
    size_t off_gate;
    size_t off_up_q8;
    size_t off_logits;

    /* CPU 侧临时缓冲、KV Cache 与 RoPE 表 */
    float*    row_f32_scratch;
    uint16_t* k_cache;
    uint16_t* v_cache;
    float*    rope_cos;
    float*    rope_sin;
    float*    attn_scores;
    float*    sample_logits;

    uint32_t    pos;
    Q1_LlmStats stats;
};

/* ---------------- PWL LUT 与 EmitBuf 工具 ---------------- */

static void fill_silu_pwl_lut(uint8_t* dst) {
    for (uint32_t i = 0; i < 64u; i++) {
        float x0 = -8.0f + 0.25f * (float)i;
        float x1 = x0 + 0.25f;
        float y0 = x0 / (1.0f + expf(-x0));
        float y1 = x1 / (1.0f + expf(-x1));
        float k  = (y1 - y0) / 0.25f;
        float b  = y0 - k * x0;
        uint16_t k_h = q1_f32_to_fp16(k);
        uint16_t b_h = q1_f32_to_fp16(b);
        dst[i * 4u + 0u] = (uint8_t)(k_h & 0xFFu);
        dst[i * 4u + 1u] = (uint8_t)(k_h >> 8);
        dst[i * 4u + 2u] = (uint8_t)(b_h & 0xFFu);
        dst[i * 4u + 3u] = (uint8_t)(b_h >> 8);
    }
    uint16_t h0 = q1_f32_to_fp16(0.0f);
    uint16_t h1 = q1_f32_to_fp16(1.0f);
    dst[64u * 4u + 0u] = (uint8_t)(h0 & 0xFFu);
    dst[64u * 4u + 1u] = (uint8_t)(h0 >> 8);
    dst[64u * 4u + 2u] = (uint8_t)(h0 & 0xFFu);
    dst[64u * 4u + 3u] = (uint8_t)(h0 >> 8);
    dst[65u * 4u + 0u] = (uint8_t)(h1 & 0xFFu);
    dst[65u * 4u + 1u] = (uint8_t)(h1 >> 8);
    dst[65u * 4u + 2u] = (uint8_t)(h0 & 0xFFu);
    dst[65u * 4u + 3u] = (uint8_t)(h0 >> 8);
}

static void emit_buf_free(V3EmitBuf* eb) {
    free(eb->insns);
    free(eb->segs);
    memset(eb, 0, sizeof *eb);
}

static int emit_push(V3EmitBuf* eb, Q1_V3Insn insn, uint32_t target_q) {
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

static int emit_open_seg(V3EmitBuf* eb) {
    if (eb->seg_open)
        return 1;
    if (eb->seg_count == eb->seg_cap) {
        size_t new_cap = eb->seg_cap ? eb->seg_cap * 2u : 8u;
        V3Seg* p = realloc(eb->segs, new_cap * sizeof *p);
        if (!p)
            return 0;
        eb->segs    = p;
        eb->seg_cap = new_cap;
    }
    V3Seg* seg = &eb->segs[eb->seg_count];
    memset(seg, 0, sizeof *seg);
    seg->insn_offset   = eb->insn_count * Q1_V3_INSN_BYTES;
    eb->seg_start_insn = eb->insn_count;
    eb->q_load         = 0u;
    eb->q_comp         = 0u;
    eb->q_store        = 0u;
    eb->seg_open       = 1;
    return 1;
}

static Q1_Status emit_close_seg(V3EmitBuf* eb) {
    if (!eb->seg_open)
        return Q1_OK;
    if (!emit_push(eb, q1_v3_insn_finish(0u), Q1_V3_QUEUE_STORE))
        return Q1_ENOMEM;

    V3Seg* seg = &eb->segs[eb->seg_count];
    seg->insn_count = eb->insn_count - eb->seg_start_insn;

    Q1_V3VerifyResult vr;
    if (!q1_v3_verify_stream(eb->insns + seg->insn_offset, seg->insn_count, 1, &vr)) {
        return set_err(Q1_EIO, "v3 stream verify failed at insn %u: %s",
                       vr.fail_index, vr.reason);
    }

    eb->seg_count++;
    eb->seg_open = 0;
    return Q1_OK;
}

/*
 * 发射单个 MatMul 算子（支持 Q8_G128 / BF16 输入、硬件 PWL SiLU、ADD/MUL 融合、
 * 以及 BF16 / Q8_G128 输出）。
 */
static Q1_Status emit_single_matmul(const struct q1_llm_ctx* ctx,
                                    const V3MatMulSpec* sp,
                                    V3EmitBuf* eb) {
    const V3Weight* w = sp->weight;
    size_t tile_in_bytes = (sp->act_fmt == Q1_V3_ACT_FMT_Q8_G128)
                         ? V3_Q8_G128_BYTES
                         : ((size_t)Q1_V3_TILE_K * 2u);
    size_t tile_out_bytes = (sp->out_fmt == Q1_V3_OUT_FMT_Q8_G128)
                          ? V3_Q8_G128_BYTES
                          : ((size_t)Q1_V3_MAX_COLS * 2u);
    int need_pwl = (sp->act_mode == Q1_V3_ACT_MODE_PWL_LUT);
    int need_aux = (sp->fuse_mode != Q1_V3_FUSE_NONE);

    if (eb->seg_open) {
        Q1_Status st = emit_close_seg(eb);
        if (st != Q1_OK)
            return st;
    }

    int op_accounted = 0;

    for (uint32_t m_off = 0; m_off < sp->rows; m_off += Q1_V3_MAX_ROWS) {
        uint32_t m_len = (sp->rows - m_off < Q1_V3_MAX_ROWS) ? (sp->rows - m_off) : Q1_V3_MAX_ROWS;
        int act_resident = ((uint32_t)m_len * w->k_tiles <= Q1_V3_ACT_SLOTS);
        uint32_t max_k_per_gemm = act_resident ? Q1_V3_WGT_SLOTS : (Q1_V3_ACT_SLOTS / m_len);
        if (max_k_per_gemm > Q1_V3_WGT_SLOTS)
            max_k_per_gemm = Q1_V3_WGT_SLOTS;

        uint32_t k_passes    = (w->k_tiles + max_k_per_gemm - 1u) / max_k_per_gemm;
        uint32_t row_in_base = sp->in_addr  + m_off * sp->in_stride;
        uint32_t row_out_base = sp->out_addr + m_off * sp->out_stride;
        uint32_t row_aux_base = sp->aux_addr + m_off * sp->aux_stride;
        uint32_t x_stride    = (m_len > 1u) ? sp->in_stride  : 0u;
        uint32_t y_stride    = (m_len > 1u) ? sp->out_stride : 0u;
        uint32_t a_stride    = (m_len > 1u) ? sp->aux_stride : 0u;

        uint32_t tile_load_cost  = (act_resident ? k_passes : (k_passes * 2u)) + (need_aux ? 1u : 0u);
        uint32_t tile_comp_cost  = k_passes;
        uint32_t tile_store_cost = 1u;

        uint32_t nt = 0;
        while (nt < w->n_tiles) {
            if (!emit_open_seg(eb))
                return Q1_ENOMEM;

            /* PWL LUT 为全局只读表，段间不失效；仅在首个 N-tile 段加载一次，
             * 消除后续 segment 对同一 264B 表的重复 DMA（且不参与信号量，无依赖风险）。 */
            if (need_pwl && nt == 0u && m_off == 0u) {
                if (!emit_push(eb,
                        q1_v3_insn_load(Q1_V3_DEP_NONE, Q1_V3_DST_PWL_LUT, 0u, 0u,
                                        0u, 1u, Q1_V3_PWL_ENTRIES, 0u, ctx->pwl_silu_addr, 0u),
                        Q1_V3_QUEUE_LOAD))
                    return Q1_ENOMEM;
            }
            /* LAUNCH 清零信号量，但保留 Act SRAM。本行块的后续段只读该 bank，
             * 首段的 FINISH 已保证激活装载完成。 */
            if (act_resident && nt == 0u) {
                if (!emit_push(eb,
                        q1_v3_insn_load(Q1_V3_DEP_NONE, Q1_V3_DST_ACT, 0u, sp->act_fmt,
                                        0u, m_len, w->k_tiles, m_len, row_in_base, x_stride),
                        Q1_V3_QUEUE_LOAD))
                    return Q1_ENOMEM;
            }

            uint32_t local_t  = 0;
            uint32_t wgt_step = 0;

            while (nt < w->n_tiles) {
                if (local_t > 0 &&
                    (eb->q_load  + tile_load_cost  > Q1_V3_FIFO_DEPTH ||
                     eb->q_comp  + tile_comp_cost  > Q1_V3_FIFO_DEPTH ||
                     eb->q_store + tile_store_cost > V3_MAX_STORES_PER_SEG)) {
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
                    uint32_t wait_comp = (wgt_step >= 2u) ? Q1_V3_DEP_POP_NEXT : Q1_V3_DEP_NONE;

                    if (!act_resident) {
                        uint32_t x_addr = row_in_base + (uint32_t)((size_t)kt * tile_in_bytes);
                        if (!emit_push(eb,
                                q1_v3_insn_load(wait_comp, Q1_V3_DST_ACT, ab, sp->act_fmt,
                                                0u, m_len, k_chunk, m_len, x_addr, x_stride),
                                Q1_V3_QUEUE_LOAD))
                            return Q1_ENOMEM;
                        wait_comp = Q1_V3_DEP_NONE;
                    }

                    uint32_t w_addr = w->nt_base_addrs[nt] + kt * w->nt_chunk_bytes[nt];
                    if (!emit_push(eb,
                            q1_v3_insn_load(wait_comp | Q1_V3_DEP_PUSH_NEXT,
                                            Q1_V3_DST_WGT, wb, 0u,
                                            0u, k_chunk, n_len, 0u, w_addr, 0u),
                            Q1_V3_QUEUE_LOAD))
                        return Q1_ENOMEM;

                    uint32_t gemm_dep = Q1_V3_DEP_POP_PREV | Q1_V3_DEP_PUSH_PREV;
                    if (pass == 0 && local_t >= 2u)
                        gemm_dep |= Q1_V3_DEP_POP_NEXT;
                    if (pass + 1u == k_passes)
                        gemm_dep |= Q1_V3_DEP_PUSH_NEXT;

                    if (!emit_push(eb,
                            q1_v3_insn_gemm(gemm_dep, ab, wb, acc_bank, pass > 0 ? 1u : 0u,
                                            k_chunk, m_len, n_len, act_slot, m_len, 0u),
                            Q1_V3_QUEUE_COMPUTE))
                        return Q1_ENOMEM;

                    wgt_step++;
                }

                if (need_aux) {
                    uint32_t dep = Q1_V3_DEP_PUSH_PREV;
                    if (local_t >= 2u)
                        dep |= Q1_V3_DEP_POP_PREV;
                    uint32_t a_addr = row_aux_base + n_off * 2u;
                    if (!emit_push(eb,
                            q1_v3_insn_load(dep, Q1_V3_DST_AUX_MAT, aux_bank, 0u,
                                            0u, m_len, n_len, 0u, a_addr, a_stride),
                            Q1_V3_QUEUE_LOAD))
                        return Q1_ENOMEM;
                }

                uint32_t store_dep = Q1_V3_DEP_POP_PREV | Q1_V3_DEP_PUSH_PREV;
                if (need_aux)
                    store_dep |= Q1_V3_DEP_POP_NEXT | Q1_V3_DEP_PUSH_NEXT;

                uint32_t y_addr = row_out_base + (uint32_t)((size_t)nt * tile_out_bytes);
                if (!emit_push(eb,
                        q1_v3_insn_store(store_dep, acc_bank, aux_bank, 0u, 0u,
                                         sp->act_mode, sp->fuse_mode, sp->out_fmt,
                                         m_len, n_len, y_addr, y_stride),
                        Q1_V3_QUEUE_STORE))
                    return Q1_ENOMEM;

                if (!op_accounted) {
                    eb->segs[eb->seg_count].op_count     += 1u;
                    eb->segs[eb->seg_count].logical_macs += (uint64_t)sp->rows * w->n * w->k;
                    op_accounted = 1;
                }

                local_t++;
                nt++;
            }

            Q1_Status st = emit_close_seg(eb);
            if (st != Q1_OK)
                return st;
        }
    }
    return Q1_OK;
}

/*
 * 融合发射共享同一份常驻输入激活的多路无依赖投影（用于 Q + K + V）：
 * 当满足 m_len * k_tiles <= 128 时，仅在首段加载 1 次 ACT 至 Act Bank 0，
 * 随后跨 Q/K/V 连续双缓冲流水执行全部 N-tiles，减少 2 次 ACT 重读与 2 次管线排空。
 */
static Q1_Status emit_fused_shared_act(const struct q1_llm_ctx* ctx,
                                       const V3MatMulSpec* specs,
                                       size_t n_specs,
                                       V3EmitBuf* eb) {
    if (n_specs == 0)
        return Q1_OK;

    uint32_t rows    = specs[0].rows;
    uint32_t k_tiles = specs[0].weight->k_tiles;
    if (rows > Q1_V3_MAX_ROWS || rows * k_tiles > Q1_V3_ACT_SLOTS) {
        for (size_t i = 0; i < n_specs; i++) {
            Q1_Status st = emit_single_matmul(ctx, &specs[i], eb);
            if (st != Q1_OK)
                return st;
        }
        return Q1_OK;
    }

    if (eb->seg_open) {
        Q1_Status st = emit_close_seg(eb);
        if (st != Q1_OK)
            return st;
    }

    uint32_t k_passes = (k_tiles + Q1_V3_WGT_SLOTS - 1u) / Q1_V3_WGT_SLOTS;
    uint32_t x_stride = (rows > 1u) ? specs[0].in_stride : 0u;
    uint32_t local_t  = 0u;
    uint32_t wgt_step = 0u;

    for (size_t s = 0; s < n_specs; s++) {
        const V3MatMulSpec* sp = &specs[s];
        const V3Weight* w      = sp->weight;
        uint32_t y_stride      = (rows > 1u) ? sp->out_stride : 0u;
        int op_accounted       = 0;

        for (uint32_t nt = 0; nt < w->n_tiles; nt++) {
            if (!eb->seg_open ||
                (local_t > 0 &&
                 (eb->q_load  + k_passes > Q1_V3_FIFO_DEPTH ||
                  eb->q_comp  + k_passes > Q1_V3_FIFO_DEPTH ||
                  eb->q_store + 1u       > V3_MAX_STORES_PER_SEG))) {
                if (eb->seg_open) {
                    Q1_Status st = emit_close_seg(eb);
                    if (st != Q1_OK)
                        return st;
                }
                if (!emit_open_seg(eb))
                    return Q1_ENOMEM;
                if (s == 0u && nt == 0u && !emit_push(eb,
                        q1_v3_insn_load(Q1_V3_DEP_NONE, Q1_V3_DST_ACT, 0u, sp->act_fmt,
                                        0u, rows, k_tiles, rows, sp->in_addr, x_stride),
                        Q1_V3_QUEUE_LOAD))
                    return Q1_ENOMEM;
                local_t  = 0u;
                wgt_step = 0u;
            }

            uint32_t n_off    = nt * Q1_V3_MAX_COLS;
            uint32_t n_len    = (w->n - n_off < Q1_V3_MAX_COLS) ? (w->n - n_off) : Q1_V3_MAX_COLS;
            uint32_t acc_bank = local_t & 1u;

            for (uint32_t pass = 0; pass < k_passes; pass++) {
                uint32_t kt      = pass * Q1_V3_WGT_SLOTS;
                uint32_t k_chunk = (k_tiles - kt < Q1_V3_WGT_SLOTS) ? (k_tiles - kt) : Q1_V3_WGT_SLOTS;
                uint32_t wb      = wgt_step & 1u;
                uint32_t wait_comp = (wgt_step >= 2u) ? Q1_V3_DEP_POP_NEXT : Q1_V3_DEP_NONE;

                uint32_t w_addr = w->nt_base_addrs[nt] + kt * w->nt_chunk_bytes[nt];
                if (!emit_push(eb,
                        q1_v3_insn_load(wait_comp | Q1_V3_DEP_PUSH_NEXT,
                                        Q1_V3_DST_WGT, wb, 0u,
                                        0u, k_chunk, n_len, 0u, w_addr, 0u),
                        Q1_V3_QUEUE_LOAD))
                    return Q1_ENOMEM;

                uint32_t gemm_dep = Q1_V3_DEP_POP_PREV | Q1_V3_DEP_PUSH_PREV;
                if (pass == 0 && local_t >= 2u)
                    gemm_dep |= Q1_V3_DEP_POP_NEXT;
                if (pass + 1u == k_passes)
                    gemm_dep |= Q1_V3_DEP_PUSH_NEXT;

                if (!emit_push(eb,
                        q1_v3_insn_gemm(gemm_dep, 0u, wb, acc_bank, pass > 0 ? 1u : 0u,
                                        k_chunk, rows, n_len, kt * rows, rows, 0u),
                        Q1_V3_QUEUE_COMPUTE))
                    return Q1_ENOMEM;

                wgt_step++;
            }

            uint32_t y_addr = sp->out_addr + n_off * 2u;
            if (!emit_push(eb,
                    q1_v3_insn_store(Q1_V3_DEP_POP_PREV | Q1_V3_DEP_PUSH_PREV,
                                     acc_bank, 0u, 0u, 0u,
                                     Q1_V3_ACT_MODE_NONE, Q1_V3_FUSE_NONE, Q1_V3_OUT_FMT_BF16,
                                     rows, n_len, y_addr, y_stride),
                    Q1_V3_QUEUE_STORE))
                return Q1_ENOMEM;

            if (!op_accounted) {
                eb->segs[eb->seg_count].op_count     += 1u;
                eb->segs[eb->seg_count].logical_macs += (uint64_t)rows * w->n * w->k;
                op_accounted = 1;
            }
            local_t++;
        }
    }

    return emit_close_seg(eb);
}

static Q1_Status finalize_compiled_cmd(struct q1_llm_ctx* ctx, V3EmitBuf* eb, V3CompiledCmd* out) {
    size_t total_bytes = (size_t)eb->insn_count * Q1_V3_INSN_BYTES;
    Q1_DrvMem mem = NULL;
    Q1_Status st = ctx->dops->mem_alloc(ctx->drv, total_bytes, &mem);
    if (st != Q1_OK)
        return st;
    memcpy(ctx->dops->mem_ptr(mem), eb->insns, total_bytes);
    ctx->dops->mem_sync(mem, 0, total_bytes, Q1_SYNC_TO_DEVICE);

    free(eb->insns);
    out->insn_mem  = mem;
    out->segs      = eb->segs;
    out->seg_count = eb->seg_count;
    memset(eb, 0, sizeof *eb);
    return Q1_OK;
}

static void destroy_compiled_cmd(struct q1_llm_ctx* ctx, V3CompiledCmd* cmd) {
    if (cmd->insn_mem)
        ctx->dops->mem_free(cmd->insn_mem);
    free(cmd->segs);
    memset(cmd, 0, sizeof *cmd);
}

static Q1_Status run_compiled_cmd(struct q1_llm_ctx* ctx, const V3CompiledCmd* cmd) {
    for (size_t s = 0; s < cmd->seg_count; s++) {
        const V3Seg* seg = &cmd->segs[s];
        uint64_t t_sub = ctx->enable_stats ? now_ns() : 0u;
        Q1_Status st = ctx->dops->submit(ctx->drv, cmd->insn_mem,
                                         seg->insn_offset, seg->insn_count, NULL);
        uint64_t sub_ns = ctx->enable_stats ? (now_ns() - t_sub) : 0u;
        if (st != Q1_OK)
            return st;
        ctx->stats.perf.submit_calls++;
        ctx->stats.perf.matmul_ops   += seg->op_count;
        ctx->stats.perf.logical_macs += seg->logical_macs;
        ctx->stats.perf.hw_insns     += seg->insn_count;
        ctx->stats.perf.hw_submit_ns += sub_ns;
    }
    return Q1_OK;
}

static Q1_Status run_eager_buf(struct q1_llm_ctx* ctx, V3EmitBuf* eb) {
    size_t total_bytes = (size_t)eb->insn_count * Q1_V3_INSN_BYTES;
    if (total_bytes > ctx->eager_insn_cap) {
        Q1_DrvMem mem = NULL;
        Q1_Status st = ctx->dops->mem_alloc(ctx->drv, total_bytes, &mem);
        if (st != Q1_OK)
            return st;
        if (ctx->eager_insn_mem)
            ctx->dops->mem_free(ctx->eager_insn_mem);
        ctx->eager_insn_mem = mem;
        ctx->eager_insn_cap = total_bytes;
    }

    memcpy(ctx->dops->mem_ptr(ctx->eager_insn_mem), eb->insns, total_bytes);
    ctx->dops->mem_sync(ctx->eager_insn_mem, 0, total_bytes, Q1_SYNC_TO_DEVICE);

    for (size_t s = 0; s < eb->seg_count; s++) {
        const V3Seg* seg = &eb->segs[s];
        uint64_t t_sub = ctx->enable_stats ? now_ns() : 0u;
        Q1_Status st = ctx->dops->submit(ctx->drv, ctx->eager_insn_mem,
                                         seg->insn_offset, seg->insn_count, NULL);
        uint64_t sub_ns = ctx->enable_stats ? (now_ns() - t_sub) : 0u;
        if (st != Q1_OK)
            return st;
        ctx->stats.perf.submit_calls++;
        ctx->stats.perf.matmul_ops   += seg->op_count;
        ctx->stats.perf.logical_macs += seg->logical_macs;
        ctx->stats.perf.hw_insns     += seg->insn_count;
        ctx->stats.perf.hw_submit_ns += sub_ns;
    }
    return Q1_OK;
}

/* ---------------- CPU 侧轻量算子（含直接量化至 Q8_G128） ---------------- */

static void quantize_f32_row_to_q8_g128(const float* src, uint32_t cols, uint8_t* dst) {
    uint32_t groups = cols / QWEN3_GROUP;
    for (uint32_t g = 0; g < groups; g++) {
        const float* x = src + (size_t)g * QWEN3_GROUP;
        V3BlockQ8G128* blk = (V3BlockQ8G128*)(dst + (size_t)g * V3_Q8_G128_BYTES);
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < QWEN3_GROUP; i++) {
            float a = fabsf(x[i]);
            if (a > max_abs)
                max_abs = a;
        }
        float scale = max_abs / 127.0f;
        uint16_t scale_bf16 = q1_f32_to_bf16(scale);
        float s_eff = q1_bf16_to_f32(scale_bf16);
        float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
        blk->scale_bf16  = scale_bf16;
        blk->reserved[0] = 0u;
        blk->reserved[1] = 0u;
        blk->reserved[2] = 0u;
        for (uint32_t i = 0; i < QWEN3_GROUP; i++) {
            float qf = roundf(x[i] * inv_s);
            if (qf > 127.0f)  qf = 127.0f;
            if (qf < -127.0f) qf = -127.0f;
            blk->qs[i] = (int8_t)qf;
        }
    }
}

static void embed_tokens_bf16(const struct q1_llm_ctx* ctx,
                              const int32_t* tokens, uint32_t rows,
                              uint8_t* dst_base) {
    uint32_t groups = ctx->cfg.hidden_size / QWEN3_GROUP;
    size_t emb_row_bytes = (size_t)groups * Q1_V3_WEIGHT_REC_BYTES;
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t* src_row = ctx->emb_q1_0 + (size_t)(uint32_t)tokens[r] * emb_row_bytes;
        uint16_t* dst_row = (uint16_t*)(dst_base + (size_t)r * ctx->stride_c_bf16);
        for (uint32_t g = 0; g < groups; g++) {
            const uint8_t* blk = src_row + (size_t)g * Q1_V3_WEIGHT_REC_BYTES;
            uint16_t raw_s = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float s = q1_fp16_to_f32(raw_s);
            uint16_t pos_b = q1_f32_to_bf16(s);
            uint16_t neg_b = q1_f32_to_bf16(-s);
            const uint8_t* bits = blk + 2u;
            uint16_t* out_g = dst_row + (size_t)g * QWEN3_GROUP;
            for (uint32_t j = 0; j < QWEN3_GROUP; j++)
                out_g[j] = ((bits[j >> 3] >> (j & 7u)) & 1u) ? pos_b : neg_b;
        }
    }
}

static void rmsnorm_bf16_to_q8(const uint8_t* src_base, size_t src_stride,
                               uint8_t* dst_q8_base, size_t dst_q8_stride,
                               float* tmp_row,
                               const float* weight, uint32_t rows, uint32_t cols, float eps) {
    for (uint32_t r = 0; r < rows; r++) {
        const uint16_t* x = (const uint16_t*)(src_base + (size_t)r * src_stride);
        float sum = 0.0f;
        for (uint32_t i = 0; i < cols; i++) {
            float v = q1_bf16_to_f32(x[i]);
            tmp_row[i] = v;
            sum += v * v;
        }
        float inv_rms = 1.0f / sqrtf(sum / (float)cols + eps);
        for (uint32_t i = 0; i < cols; i++)
            tmp_row[i] = tmp_row[i] * inv_rms * weight[i];
        quantize_f32_row_to_q8_g128(tmp_row, cols, dst_q8_base + (size_t)r * dst_q8_stride);
    }
}

static void qk_norm_and_rope_bf16(uint8_t* vec_base, size_t row_stride,
                                  uint32_t rows, uint32_t n_heads, uint32_t head_dim,
                                  const float* head_norm, float eps,
                                  const float* rope_cos_tbl, const float* rope_sin_tbl,
                                  uint32_t start_pos) {
    uint32_t half = head_dim >> 1;
    for (uint32_t r = 0; r < rows; r++) {
        uint16_t* row = (uint16_t*)(vec_base + (size_t)r * row_stride);
        const float* cos_p = rope_cos_tbl + (size_t)(start_pos + r) * half;
        const float* sin_p = rope_sin_tbl + (size_t)(start_pos + r) * half;

        for (uint32_t h = 0; h < n_heads; h++) {
            uint16_t* hd = row + (size_t)h * head_dim;
            float sum = 0.0f;
            for (uint32_t i = 0; i < head_dim; i++) {
                float v = q1_bf16_to_f32(hd[i]);
                sum += v * v;
            }
            float inv_rms = 1.0f / sqrtf(sum / (float)head_dim + eps);
            for (uint32_t j = 0; j < half; j++) {
                float a = q1_bf16_to_f32(hd[j])        * inv_rms * head_norm[j];
                float b = q1_bf16_to_f32(hd[j + half]) * inv_rms * head_norm[j + half];
                hd[j]        = q1_f32_to_bf16(a * cos_p[j] - b * sin_p[j]);
                hd[j + half] = q1_f32_to_bf16(a * sin_p[j] + b * cos_p[j]);
            }
        }
    }
}

static void causal_gqa_to_q8(struct q1_llm_ctx* ctx, uint32_t layer_idx,
                             uint32_t start_pos, uint32_t rows,
                             const uint8_t* q_base,
                             const uint8_t* k_base,
                             const uint8_t* v_base,
                             uint8_t* attn_q8_base) {
    uint32_t H      = ctx->cfg.n_heads;
    uint32_t Hk     = ctx->cfg.n_kv_heads;
    uint32_t HD     = ctx->cfg.head_dim;
    uint32_t kv_dim = ctx->kv_dim;
    uint32_t kv_mul = H / Hk;
    float scale     = 1.0f / sqrtf((float)HD);

    uint16_t* layer_k = ctx->k_cache + (size_t)layer_idx * ctx->cfg.max_seq_len * kv_dim;
    uint16_t* layer_v = ctx->v_cache + (size_t)layer_idx * ctx->cfg.max_seq_len * kv_dim;

    for (uint32_t r = 0; r < rows; r++) {
        memcpy(layer_k + (size_t)(start_pos + r) * kv_dim,
               k_base + (size_t)r * ctx->stride_kv_bf16,
               (size_t)kv_dim * sizeof(uint16_t));
        memcpy(layer_v + (size_t)(start_pos + r) * kv_dim,
               v_base + (size_t)r * ctx->stride_kv_bf16,
               (size_t)kv_dim * sizeof(uint16_t));
    }

    float* scores  = ctx->attn_scores;
    float* tmp_row = ctx->row_f32_scratch;

    for (uint32_t r = 0; r < rows; r++) {
        uint32_t cur_pos = start_pos + r;
        const uint16_t* q_row = (const uint16_t*)(q_base + (size_t)r * ctx->stride_c_bf16);

        for (uint32_t h = 0; h < H; h++) {
            uint32_t kvh = h / kv_mul;
            float q_local[256];
            for (uint32_t i = 0; i < HD; i++)
                q_local[i] = q1_bf16_to_f32(q_row[h * HD + i]);

            float max_score = -INFINITY;
            for (uint32_t t = 0; t <= cur_pos; t++) {
                const uint16_t* k_vec = layer_k + (size_t)t * kv_dim + (size_t)kvh * HD;
                float dot = 0.0f;
                for (uint32_t i = 0; i < HD; i++)
                    dot += q_local[i] * q1_bf16_to_f32(k_vec[i]);
                float sc = dot * scale;
                scores[t] = sc;
                if (sc > max_score)
                    max_score = sc;
            }

            float sum_exp = 0.0f;
            for (uint32_t t = 0; t <= cur_pos; t++) {
                float p = expf(scores[t] - max_score);
                scores[t] = p;
                sum_exp += p;
            }
            float inv_sum = 1.0f / sum_exp;

            float* out_h = tmp_row + (size_t)h * HD;
            memset(out_h, 0, (size_t)HD * sizeof(float));
            for (uint32_t t = 0; t <= cur_pos; t++) {
                float prob = scores[t] * inv_sum;
                const uint16_t* v_vec = layer_v + (size_t)t * kv_dim + (size_t)kvh * HD;
                for (uint32_t i = 0; i < HD; i++)
                    out_h[i] += prob * q1_bf16_to_f32(v_vec[i]);
            }
        }

        quantize_f32_row_to_q8_g128(tmp_row, ctx->cfg.hidden_size,
                                    attn_q8_base + (size_t)r * ctx->stride_c_q8);
    }
}

/* ---------------- 权重上传与模型加载 ---------------- */

typedef struct {
    void*  data;
    size_t cap;
} ScratchBuf;

static Q1_Status scratch_ensure(ScratchBuf* s, size_t need) {
    if (need <= s->cap)
        return Q1_OK;
    void* next = realloc(s->data, need);
    if (!next)
        return Q1_ENOMEM;
    s->data = next;
    s->cap  = need;
    return Q1_OK;
}

static Q1_Status upload_v3_weight(struct q1_llm_ctx* ctx,
                                  const uint8_t* src_raw, size_t bytes,
                                  uint32_t out_n, uint32_t in_k,
                                  V3Weight* w) {
    uint32_t k_tiles = in_k / Q1_V3_TILE_K;
    uint32_t n_tiles = (out_n + Q1_V3_MAX_COLS - 1u) / Q1_V3_MAX_COLS;
    size_t expected  = (size_t)out_n * k_tiles * Q1_V3_WEIGHT_REC_BYTES;
    if (bytes != expected)
        return Q1_EINVAL;

    size_t total_dma = 0;
    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        uint32_t n_off = nt * Q1_V3_MAX_COLS;
        uint32_t n_len = (out_n - n_off < Q1_V3_MAX_COLS) ? (out_n - n_off) : Q1_V3_MAX_COLS;
        size_t chunk = Q1_ALIGN_UP((size_t)n_len * Q1_V3_WEIGHT_REC_BYTES, ctx->drv_info.dma_align);
        total_dma += chunk * k_tiles;
    }

    w->nt_base_addrs  = malloc((size_t)n_tiles * sizeof(uint32_t));
    w->nt_chunk_bytes = malloc((size_t)n_tiles * sizeof(uint32_t));
    if (!w->nt_base_addrs || !w->nt_chunk_bytes) {
        free(w->nt_base_addrs);
        free(w->nt_chunk_bytes);
        memset(w, 0, sizeof *w);
        return Q1_ENOMEM;
    }

    Q1_Status st = ctx->dops->mem_alloc(ctx->drv, total_dma, &w->mem);
    if (st != Q1_OK) {
        free(w->nt_base_addrs);
        free(w->nt_chunk_bytes);
        memset(w, 0, sizeof *w);
        return st;
    }

    uint8_t* dst_base    = (uint8_t*)ctx->dops->mem_ptr(w->mem);
    uint32_t phy_base    = (uint32_t)ctx->dops->mem_phy_addr(w->mem);
    size_t src_row_bytes = (size_t)k_tiles * Q1_V3_WEIGHT_REC_BYTES;

    size_t cursor = 0;
    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        uint32_t n_off = nt * Q1_V3_MAX_COLS;
        uint32_t n_len = (out_n - n_off < Q1_V3_MAX_COLS) ? (out_n - n_off) : Q1_V3_MAX_COLS;
        size_t chunk = Q1_ALIGN_UP((size_t)n_len * Q1_V3_WEIGHT_REC_BYTES, ctx->drv_info.dma_align);
        w->nt_base_addrs[nt]  = phy_base + (uint32_t)cursor;
        w->nt_chunk_bytes[nt] = (uint32_t)chunk;

        for (uint32_t kt = 0; kt < k_tiles; kt++) {
            uint8_t* dst_blk = dst_base + cursor;
            size_t valid_bytes = (size_t)n_len * Q1_V3_WEIGHT_REC_BYTES;
            for (uint32_t r = 0; r < n_len; r++) {
                const uint8_t* src_rec = src_raw + (size_t)(n_off + r) * src_row_bytes +
                                         (size_t)kt * Q1_V3_WEIGHT_REC_BYTES;
                memcpy(dst_blk + (size_t)r * Q1_V3_WEIGHT_REC_BYTES, src_rec, Q1_V3_WEIGHT_REC_BYTES);
            }
            if (chunk > valid_bytes)
                memset(dst_blk + valid_bytes, 0, chunk - valid_bytes);
            cursor += chunk;
        }
    }

    ctx->dops->mem_sync(w->mem, 0, total_dma, Q1_SYNC_TO_DEVICE);
    w->n       = out_n;
    w->k       = in_k;
    w->n_tiles = n_tiles;
    w->k_tiles = k_tiles;
    return Q1_OK;
}

static void destroy_v3_weight(struct q1_llm_ctx* ctx, V3Weight* w) {
    if (w->mem)
        ctx->dops->mem_free(w->mem);
    free(w->nt_base_addrs);
    free(w->nt_chunk_bytes);
    memset(w, 0, sizeof *w);
}

static Q1_Status load_v3_weight(struct q1_llm_ctx* ctx, const Q1_Gguf* gguf, ScratchBuf* scratch,
                                V3Weight* out_w, uint32_t in_k, uint32_t out_n,
                                const char* fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);

    const Q1_GgufTensor* t = Q1_GgufFindTensor(gguf, name);
    if (!t || t->type != Q1_GGUF_TYPE_Q1_0 || t->rank != 2 ||
        t->dims[0] != in_k || t->dims[1] != out_n) {
        return set_err(Q1_EINVAL, "missing or invalid Q1_0 tensor '%s' (%u->%u)", name, in_k, out_n);
    }
    Q1_Status st = scratch_ensure(scratch, t->bytes);
    if (st != Q1_OK)
        return set_err(st, "OOM reading tensor '%s'", name);
    st = Q1_GgufReadTensor(gguf, t, scratch->data, scratch->cap);
    if (st != Q1_OK)
        return set_err(st, "Q1_GgufReadTensor('%s'): %s", name, Q1_StatusString(st));
    st = upload_v3_weight(ctx, (const uint8_t*)scratch->data, t->bytes, out_n, in_k, out_w);
    if (st != Q1_OK)
        return set_err(st, "upload_v3_weight('%s'): %s", name, Q1_StatusString(st));
    return Q1_OK;
}

static Q1_Status init_rope_tables(struct q1_llm_ctx* ctx) {
    uint32_t half = ctx->cfg.head_dim >> 1;
    uint32_t max_seq = ctx->cfg.max_seq_len;
    ctx->rope_cos = malloc((size_t)max_seq * half * sizeof(float));
    ctx->rope_sin = malloc((size_t)max_seq * half * sizeof(float));
    if (!ctx->rope_cos || !ctx->rope_sin)
        return set_err(Q1_ENOMEM, "OOM for RoPE tables");

    for (uint32_t pos = 0; pos < max_seq; pos++) {
        for (uint32_t j = 0; j < half; j++) {
            float theta_extrap = (float)pos *
                                 powf(ctx->rope_base, -2.0f * (float)j / (float)ctx->cfg.head_dim);
            float theta = ctx->rope_freq_scale * theta_extrap;
            if (ctx->rope_yarn) {
                float span  = (float)(ctx->rope_corr1 - ctx->rope_corr0);
                float denom = span > 0.001f ? span : 0.001f;
                float y     = ((float)j - (float)ctx->rope_corr0) / denom;
                float ramp  = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
                theta = (ctx->rope_freq_scale * theta_extrap) * (1.0f - ramp) + theta_extrap * ramp;
            }
            ctx->rope_cos[(size_t)pos * half + j] = cosf(theta) * ctx->rope_mscale;
            ctx->rope_sin[(size_t)pos * half + j] = sinf(theta) * ctx->rope_mscale;
        }
    }
    return Q1_OK;
}

static void make_qkv_specs(const struct q1_llm_ctx* ctx, const V3Layer* blk, uint32_t rows,
                           V3MatMulSpec out[3]) {
    memset(out, 0, 3 * sizeof(V3MatMulSpec));
    out[0].weight     = &blk->wq;
    out[0].in_addr    = ctx->ws_phy + (uint32_t)ctx->off_norm_q8;
    out[0].in_stride  = (uint32_t)ctx->stride_c_q8;
    out[0].act_fmt    = Q1_V3_ACT_FMT_Q8_G128;
    out[0].out_addr   = ctx->ws_phy + (uint32_t)ctx->off_q;
    out[0].out_stride = (uint32_t)ctx->stride_c_bf16;
    out[0].out_fmt    = Q1_V3_OUT_FMT_BF16;
    out[0].rows       = rows;

    out[1]            = out[0];
    out[1].weight     = &blk->wk;
    out[1].out_addr   = ctx->ws_phy + (uint32_t)ctx->off_k;
    out[1].out_stride = (uint32_t)ctx->stride_kv_bf16;

    out[2]            = out[0];
    out[2].weight     = &blk->wv;
    out[2].out_addr   = ctx->ws_phy + (uint32_t)ctx->off_v;
    out[2].out_stride = (uint32_t)ctx->stride_kv_bf16;
}

static void make_wo_spec(const struct q1_llm_ctx* ctx, const V3Layer* blk, uint32_t rows,
                         V3MatMulSpec* out) {
    memset(out, 0, sizeof *out);
    out->weight     = &blk->wo;
    out->in_addr    = ctx->ws_phy + (uint32_t)ctx->off_attn_q8;
    out->in_stride  = (uint32_t)ctx->stride_c_q8;
    out->act_fmt    = Q1_V3_ACT_FMT_Q8_G128;
    out->out_addr   = ctx->ws_phy + (uint32_t)ctx->off_tmp;
    out->out_stride = (uint32_t)ctx->stride_c_bf16;
    out->out_fmt    = Q1_V3_OUT_FMT_BF16;
    out->rows       = rows;
    out->fuse_mode  = Q1_V3_FUSE_ADD;
    out->aux_addr   = ctx->ws_phy + (uint32_t)ctx->off_x;
    out->aux_stride = (uint32_t)ctx->stride_c_bf16;
}

static void make_ffn_specs(const struct q1_llm_ctx* ctx, const V3Layer* blk, uint32_t rows,
                           V3MatMulSpec out[3]) {
    memset(out, 0, 3 * sizeof(V3MatMulSpec));

    /* gate: Q8_G128 norm -> SiLU -> BF16 vgate */
    out[0].weight     = &blk->w_gate;
    out[0].in_addr    = ctx->ws_phy + (uint32_t)ctx->off_norm_q8;
    out[0].in_stride  = (uint32_t)ctx->stride_c_q8;
    out[0].act_fmt    = Q1_V3_ACT_FMT_Q8_G128;
    out[0].out_addr   = ctx->ws_phy + (uint32_t)ctx->off_gate;
    out[0].out_stride = (uint32_t)ctx->stride_ff_bf16;
    out[0].out_fmt    = Q1_V3_OUT_FMT_BF16;
    out[0].rows       = rows;
    out[0].act_mode   = Q1_V3_ACT_MODE_PWL_LUT;

    /* up: Q8_G128 norm -> MUL(vgate) -> 硬件直出 Q8_G128 vup */
    out[1].weight     = &blk->w_up;
    out[1].in_addr    = ctx->ws_phy + (uint32_t)ctx->off_norm_q8;
    out[1].in_stride  = (uint32_t)ctx->stride_c_q8;
    out[1].act_fmt    = Q1_V3_ACT_FMT_Q8_G128;
    out[1].out_addr   = ctx->ws_phy + (uint32_t)ctx->off_up_q8;
    out[1].out_stride = (uint32_t)ctx->stride_ff_q8;
    out[1].out_fmt    = Q1_V3_OUT_FMT_Q8_G128;
    out[1].rows       = rows;
    out[1].fuse_mode  = Q1_V3_FUSE_MUL;
    out[1].aux_addr   = ctx->ws_phy + (uint32_t)ctx->off_gate;
    out[1].aux_stride = (uint32_t)ctx->stride_ff_bf16;

    /* down: Q8_G128 vup -> ADD(vtmp) -> BF16 vx */
    out[2].weight     = &blk->w_down;
    out[2].in_addr    = ctx->ws_phy + (uint32_t)ctx->off_up_q8;
    out[2].in_stride  = (uint32_t)ctx->stride_ff_q8;
    out[2].act_fmt    = Q1_V3_ACT_FMT_Q8_G128;
    out[2].out_addr   = ctx->ws_phy + (uint32_t)ctx->off_x;
    out[2].out_stride = (uint32_t)ctx->stride_c_bf16;
    out[2].out_fmt    = Q1_V3_OUT_FMT_BF16;
    out[2].rows       = rows;
    out[2].fuse_mode  = Q1_V3_FUSE_ADD;
    out[2].aux_addr   = ctx->ws_phy + (uint32_t)ctx->off_tmp;
    out[2].aux_stride = (uint32_t)ctx->stride_c_bf16;
}

static Q1_Status compile_decode_cmds(struct q1_llm_ctx* ctx) {
    V3EmitBuf eb;
    for (uint32_t l = 0; l < ctx->cfg.n_layers; l++) {
        V3Layer* blk = &ctx->layers[l];

        /* 1. 融合 QKV（共享 Act Bank 0） */
        memset(&eb, 0, sizeof eb);
        V3MatMulSpec qkv[3];
        make_qkv_specs(ctx, blk, 1u, qkv);
        Q1_Status st = emit_fused_shared_act(ctx, qkv, 3u, &eb);
        if (st == Q1_OK) st = finalize_compiled_cmd(ctx, &eb, &blk->cmd_qkv);
        if (st != Q1_OK) { emit_buf_free(&eb); return st; }

        /* 2. WO + ADD */
        memset(&eb, 0, sizeof eb);
        V3MatMulSpec wo;
        make_wo_spec(ctx, blk, 1u, &wo);
        st = emit_single_matmul(ctx, &wo, &eb);
        if (st == Q1_OK) st = finalize_compiled_cmd(ctx, &eb, &blk->cmd_wo);
        if (st != Q1_OK) { emit_buf_free(&eb); return st; }

        /* 3. FFN: gate[SiLU] -> up[MUL, Q8_G128] -> down[ADD] */
        memset(&eb, 0, sizeof eb);
        V3MatMulSpec ffn[3];
        make_ffn_specs(ctx, blk, 1u, ffn);
        for (size_t i = 0; i < 3u && st == Q1_OK; i++)
            st = emit_single_matmul(ctx, &ffn[i], &eb);
        if (st == Q1_OK) st = finalize_compiled_cmd(ctx, &eb, &blk->cmd_ffn);
        if (st != Q1_OK) { emit_buf_free(&eb); return st; }
    }

    /* 4. lm_head (1 x V) */
    memset(&eb, 0, sizeof eb);
    V3MatMulSpec lm;
    memset(&lm, 0, sizeof lm);
    lm.weight     = &ctx->lm_head;
    lm.in_addr    = ctx->ws_phy + (uint32_t)ctx->off_norm_q8;
    lm.in_stride  = (uint32_t)ctx->stride_c_q8;
    lm.act_fmt    = Q1_V3_ACT_FMT_Q8_G128;
    lm.out_addr   = ctx->ws_phy + (uint32_t)ctx->off_logits;
    lm.out_stride = (uint32_t)ctx->stride_v_bf16;
    lm.out_fmt    = Q1_V3_OUT_FMT_BF16;
    lm.rows       = 1u;
    Q1_Status st = emit_single_matmul(ctx, &lm, &eb);
    if (st == Q1_OK) st = finalize_compiled_cmd(ctx, &eb, &ctx->cmd_lm_head);
    if (st != Q1_OK) { emit_buf_free(&eb); return st; }
    return Q1_OK;
}

/* ---------------- Q1_LlmOps 生命周期与推理实现 ---------------- */

static void q1v3_close(Q1_LlmCtx ctx) {
    if (!ctx)
        return;
    if (ctx->layers) {
        for (uint32_t l = 0; l < ctx->cfg.n_layers; l++) {
            V3Layer* blk = &ctx->layers[l];
            destroy_compiled_cmd(ctx, &blk->cmd_qkv);
            destroy_compiled_cmd(ctx, &blk->cmd_wo);
            destroy_compiled_cmd(ctx, &blk->cmd_ffn);
            destroy_v3_weight(ctx, &blk->wq);
            destroy_v3_weight(ctx, &blk->wk);
            destroy_v3_weight(ctx, &blk->wv);
            destroy_v3_weight(ctx, &blk->wo);
            destroy_v3_weight(ctx, &blk->w_gate);
            destroy_v3_weight(ctx, &blk->w_up);
            destroy_v3_weight(ctx, &blk->w_down);
            free(blk->attn_norm);
            free(blk->ffn_norm);
            free(blk->q_norm);
            free(blk->k_norm);
        }
        free(ctx->layers);
    }
    destroy_compiled_cmd(ctx, &ctx->cmd_lm_head);
    destroy_v3_weight(ctx, &ctx->lm_head);
    if (ctx->eager_insn_mem)
        ctx->dops->mem_free(ctx->eager_insn_mem);
    if (ctx->pwl_mem)
        ctx->dops->mem_free(ctx->pwl_mem);
    if (ctx->ws)
        ctx->dops->mem_free(ctx->ws);
    free(ctx->emb_q1_0);
    free(ctx->final_norm);
    free(ctx->row_f32_scratch);
    free(ctx->k_cache);
    free(ctx->v_cache);
    free(ctx->rope_cos);
    free(ctx->rope_sin);
    free(ctx->attn_scores);
    free(ctx->sample_logits);
    Q1_BpeDestroy(ctx->bpe);
    free(ctx);
}

static Q1_Status q1v3_open(Q1_Driver drv, const Q1_DrvOps* drv_ops,
                           const char* model_path, const Q1_LlmOptions* opts,
                           Q1_LlmCtx* out_ctx) {
    g_v3_err[0] = '\0';
    if (!out_ctx)
        return Q1_EINVAL;
    *out_ctx = NULL;
    if (!drv || !drv_ops || !model_path)
        return set_err(Q1_EINVAL, "qwen3_q1v3 requires a valid hw/v3 driver");

    Q1_DrvInfo info;
    Q1_Status st = drv_ops->get_info(drv, &info);
    if (st != Q1_OK)
        return set_err(st, "drv_ops->get_info failed: %s", Q1_StatusString(st));
    if (info.hw_id != Q1_HW_ID_V3 || info.insn_bytes != Q1_V3_INSN_BYTES)
        return set_err(Q1_ENOTSUP, "qwen3_q1v3 requires Q1V3 hardware (got 0x%08x)", info.hw_id);

    uint64_t t_start = now_ns();
    Q1_LlmOptions effective_opts;
    Q1_LlmOptionsInit(&effective_opts);
    if (opts)
        effective_opts = *opts;
    if (effective_opts.compute_dtype != Q1_DTYPE_BF16)
        return set_err(Q1_ENOTSUP, "qwen3_q1v3 only supports BF16 (+ internal Q8_G128) mode");

    struct q1_llm_ctx* ctx = calloc(1, sizeof *ctx);
    if (!ctx)
        return set_err(Q1_ENOMEM, "out of memory");
    ctx->drv               = drv;
    ctx->dops              = drv_ops;
    ctx->drv_info          = info;
    ctx->enable_stats      = effective_opts.enable_stats;
    ctx->cfg.compute_dtype = Q1_DTYPE_BF16;

    Q1_Gguf* gguf = NULL;
    ScratchBuf scratch = { NULL, 0 };

    /* 预分配并上传常驻 SiLU PWL LUT */
    st = drv_ops->mem_alloc(drv, V3_PWL_SLOT_BYTES, &ctx->pwl_mem);
    if (st != Q1_OK) {
        set_err(st, "mem_alloc(pwl_mem): %s", Q1_StatusString(st));
        goto fail;
    }
    {
        uint8_t* p = (uint8_t*)drv_ops->mem_ptr(ctx->pwl_mem);
        memset(p, 0, V3_PWL_SLOT_BYTES);
        fill_silu_pwl_lut(p);
        drv_ops->mem_sync(ctx->pwl_mem, 0, V3_PWL_SLOT_BYTES, Q1_SYNC_TO_DEVICE);
        ctx->pwl_silu_addr = (uint32_t)drv_ops->mem_phy_addr(ctx->pwl_mem);
    }

    st = Q1_GgufOpen(model_path, &gguf);
    if (st != Q1_OK) {
        set_err(st, "failed to open GGUF '%s'", model_path);
        goto fail;
    }

    const char* arch = NULL;
    if (Q1_GgufGetStr(gguf, "general.architecture", &arch) != Q1_OK ||
        strcmp(arch, "qwen3") != 0) {
        st = set_err(Q1_ENOTSUP, "expected general.architecture=='qwen3'");
        goto fail;
    }

    uint32_t val_len = 0;
    if (Q1_GgufGetU32(gguf, "qwen3.block_count", &ctx->cfg.n_layers) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.embedding_length", &ctx->cfg.hidden_size) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.feed_forward_length", &ctx->cfg.ffn_size) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.head_count", &ctx->cfg.n_heads) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.head_count_kv", &ctx->cfg.n_kv_heads) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.key_length", &ctx->cfg.head_dim) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.value_length", &val_len) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.context_length", &ctx->cfg.train_ctx_len) != Q1_OK ||
        Q1_GgufGetF32(gguf, "qwen3.attention.layer_norm_rms_epsilon", &ctx->eps) != Q1_OK ||
        Q1_GgufGetF32(gguf, "qwen3.rope.freq_base", &ctx->rope_base) != Q1_OK) {
        st = set_err(Q1_EINVAL, "missing required Qwen3 GGUF metadata keys");
        goto fail;
    }

    const Q1_GgufTensor* emb = Q1_GgufFindTensor(gguf, "token_embd.weight");
    if (!emb || emb->type != Q1_GGUF_TYPE_Q1_0 || emb->rank != 2 ||
        emb->dims[0] != ctx->cfg.hidden_size || emb->dims[1] == 0 || emb->dims[1] > QWEN3_MAX_VOCAB) {
        st = set_err(Q1_EINVAL, "missing or invalid token_embd.weight");
        goto fail;
    }
    ctx->cfg.vocab_size = (uint32_t)emb->dims[1];

    if (ctx->cfg.n_layers == 0 || ctx->cfg.n_layers > QWEN3_MAX_LAYERS ||
        ctx->cfg.n_heads == 0 || ctx->cfg.n_heads > QWEN3_MAX_HEADS ||
        ctx->cfg.n_kv_heads == 0 || (ctx->cfg.n_heads % ctx->cfg.n_kv_heads) != 0 ||
        ctx->cfg.head_dim == 0 || ctx->cfg.head_dim > 256u || (ctx->cfg.head_dim % 2u) != 0 ||
        val_len != ctx->cfg.head_dim ||
        (uint64_t)ctx->cfg.n_heads * ctx->cfg.head_dim != ctx->cfg.hidden_size ||
        (ctx->cfg.hidden_size % QWEN3_GROUP) != 0 ||
        (ctx->cfg.ffn_size % QWEN3_GROUP) != 0) {
        st = set_err(Q1_EINVAL, "unsupported or inconsistent Qwen3 dimensions");
        goto fail;
    }
    ctx->kv_dim = ctx->cfg.n_kv_heads * ctx->cfg.head_dim;
    if ((ctx->kv_dim % QWEN3_GROUP) != 0) {
        st = set_err(Q1_EINVAL, "kv_dim (%u) not aligned to 128", ctx->kv_dim);
        goto fail;
    }

    /* 可选 YaRN / 线性 RoPE 缩放参数 */
    float rope_factor = 1.0f;
    (void)Q1_GgufGetF32(gguf, "qwen3.rope.scaling.factor", &rope_factor);
    if (rope_factor <= 0.0f) rope_factor = 1.0f;
    ctx->rope_freq_scale = 1.0f / rope_factor;
    ctx->rope_mscale     = 1.0f;
    ctx->rope_corr0      = 0;
    ctx->rope_corr1      = (int32_t)ctx->cfg.head_dim - 1;

    const char* rope_type = NULL;
    if (Q1_GgufGetStr(gguf, "qwen3.rope.scaling.type", &rope_type) == Q1_OK &&
        strcmp(rope_type, "yarn") == 0) {
        uint32_t orig_ctx = ctx->cfg.train_ctx_len;
        (void)Q1_GgufGetU32(gguf, "qwen3.rope.scaling.original_context_length", &orig_ctx);
        if (orig_ctx > 0) {
            ctx->rope_yarn = 1;
            double hd = (double)ctx->cfg.head_dim;
            double base = (double)ctx->rope_base;
            double s0 = floor(hd * log((double)orig_ctx / (64.0 * QWEN3_PI)) / (2.0 * log(base)));
            double s1 = ceil(hd * log((double)orig_ctx / (2.0 * QWEN3_PI)) / (2.0 * log(base)));
            ctx->rope_corr0  = s0 < 0.0 ? 0 : (s0 >= hd ? (int32_t)hd - 1 : (int32_t)s0);
            ctx->rope_corr1  = s1 < 0.0 ? 0 : (s1 >= hd ? (int32_t)hd - 1 : (int32_t)s1);
            ctx->rope_mscale = 1.0f + 0.1f * logf(rope_factor);
        }
    }

    uint32_t seq_len = effective_opts.max_seq_len;
    if (seq_len == 0)
        seq_len = ctx->cfg.train_ctx_len < 1024u ? ctx->cfg.train_ctx_len : 1024u;
    if (seq_len > ctx->cfg.train_ctx_len) {
        st = set_err(Q1_EINVAL, "max_seq_len exceeds train_ctx_len");
        goto fail;
    }
    ctx->cfg.max_seq_len = seq_len;

    /* 未显式指定 batch 时，自动选取可让全层（含 down_proj）常驻 Act Bank 的最大 4 倍数行块 */
    uint32_t batch_len = effective_opts.max_batch_len;
    if (batch_len == 0) {
        uint32_t max_k = ctx->cfg.ffn_size > ctx->cfg.hidden_size
                       ? ctx->cfg.ffn_size : ctx->cfg.hidden_size;
        uint32_t max_k_tiles = max_k / Q1_V3_TILE_K;
        uint32_t res_m = Q1_V3_ACT_SLOTS / max_k_tiles;
        if (res_m > Q1_V3_MAX_ROWS) res_m = Q1_V3_MAX_ROWS;
        res_m = (res_m >= 4u) ? (res_m & ~3u) : (res_m ? res_m : 1u);
        batch_len = res_m;
    }
    if (batch_len > seq_len)
        batch_len = seq_len;
    ctx->cfg.max_batch_len = batch_len;

    st = Q1_BpeCreate(gguf, &ctx->bpe);
    if (st != Q1_OK) {
        set_err(st, "Q1_BpeCreate failed");
        goto fail;
    }

    st = Q1_GgufReadF32Tensor(gguf, &ctx->final_norm, ctx->cfg.hidden_size, "output_norm.weight");
    if (st != Q1_OK) {
        set_err(st, "failed to read output_norm.weight");
        goto fail;
    }

    ctx->emb_q1_0 = malloc(emb->bytes);
    if (!ctx->emb_q1_0) {
        st = set_err(Q1_ENOMEM, "OOM for token_embd.weight");
        goto fail;
    }
    st = Q1_GgufReadTensor(gguf, emb, ctx->emb_q1_0, emb->bytes);
    if (st != Q1_OK) {
        set_err(st, "failed to read token_embd.weight");
        goto fail;
    }
    st = upload_v3_weight(ctx, ctx->emb_q1_0, emb->bytes,
                          ctx->cfg.vocab_size, ctx->cfg.hidden_size, &ctx->lm_head);
    if (st != Q1_OK) {
        set_err(st, "upload_v3_weight(lm_head) failed");
        goto fail;
    }

    ctx->layers = calloc(ctx->cfg.n_layers, sizeof *ctx->layers);
    if (!ctx->layers) {
        st = set_err(Q1_ENOMEM, "OOM for layers");
        goto fail;
    }
    for (uint32_t l = 0; l < ctx->cfg.n_layers; l++) {
        V3Layer* blk = &ctx->layers[l];
        if (Q1_GgufReadF32Tensor(gguf, &blk->attn_norm, ctx->cfg.hidden_size, "blk.%u.attn_norm.weight", l) != Q1_OK ||
            Q1_GgufReadF32Tensor(gguf, &blk->ffn_norm,  ctx->cfg.hidden_size, "blk.%u.ffn_norm.weight",  l) != Q1_OK ||
            Q1_GgufReadF32Tensor(gguf, &blk->q_norm,    ctx->cfg.head_dim,    "blk.%u.attn_q_norm.weight", l) != Q1_OK ||
            Q1_GgufReadF32Tensor(gguf, &blk->k_norm,    ctx->cfg.head_dim,    "blk.%u.attn_k_norm.weight", l) != Q1_OK) {
            st = set_err(Q1_EINVAL, "failed to load norm weights for layer %u", l);
            goto fail;
        }
        if ((st = load_v3_weight(ctx, gguf, &scratch, &blk->wq,     ctx->cfg.hidden_size, ctx->cfg.hidden_size, "blk.%u.attn_q.weight", l)) != Q1_OK ||
            (st = load_v3_weight(ctx, gguf, &scratch, &blk->wk,     ctx->cfg.hidden_size, ctx->kv_dim,          "blk.%u.attn_k.weight", l)) != Q1_OK ||
            (st = load_v3_weight(ctx, gguf, &scratch, &blk->wv,     ctx->cfg.hidden_size, ctx->kv_dim,          "blk.%u.attn_v.weight", l)) != Q1_OK ||
            (st = load_v3_weight(ctx, gguf, &scratch, &blk->wo,     ctx->cfg.hidden_size, ctx->cfg.hidden_size, "blk.%u.attn_output.weight", l)) != Q1_OK ||
            (st = load_v3_weight(ctx, gguf, &scratch, &blk->w_gate, ctx->cfg.hidden_size, ctx->cfg.ffn_size,    "blk.%u.ffn_gate.weight", l)) != Q1_OK ||
            (st = load_v3_weight(ctx, gguf, &scratch, &blk->w_up,   ctx->cfg.hidden_size, ctx->cfg.ffn_size,    "blk.%u.ffn_up.weight", l)) != Q1_OK ||
            (st = load_v3_weight(ctx, gguf, &scratch, &blk->w_down, ctx->cfg.ffn_size,    ctx->cfg.hidden_size, "blk.%u.ffn_down.weight", l)) != Q1_OK) {
            goto fail;
        }
    }

    free(scratch.data);
    scratch.data = NULL;
    scratch.cap  = 0;
    Q1_GgufClose(gguf);
    gguf = NULL;

    /* 分配单一零拷贝 DMA Arena（64B Cache Line 隔离） */
    uint32_t align = info.dma_align ? info.dma_align : Q1_ALIGN;
    size_t sub_align = align > 64u ? align : 64u;
    ctx->stride_c_bf16  = Q1_ALIGN_UP((size_t)ctx->cfg.hidden_size * 2u, align);
    ctx->stride_kv_bf16 = Q1_ALIGN_UP((size_t)ctx->kv_dim          * 2u, align);
    ctx->stride_ff_bf16 = Q1_ALIGN_UP((size_t)ctx->cfg.ffn_size    * 2u, align);
    ctx->stride_v_bf16  = Q1_ALIGN_UP((size_t)ctx->cfg.vocab_size  * 2u, align);
    ctx->stride_c_q8    = Q1_ALIGN_UP((size_t)(ctx->cfg.hidden_size / QWEN3_GROUP) * V3_Q8_G128_BYTES, align);
    ctx->stride_ff_q8   = Q1_ALIGN_UP((size_t)(ctx->cfg.ffn_size    / QWEN3_GROUP) * V3_Q8_G128_BYTES, align);

    size_t ws_bytes = 0;
    ctx->off_x       = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * ctx->stride_c_bf16,  sub_align);
    ctx->off_tmp     = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * ctx->stride_c_bf16,  sub_align);
    ctx->off_norm_q8 = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * ctx->stride_c_q8,    sub_align);
    ctx->off_q       = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * ctx->stride_c_bf16,  sub_align);
    ctx->off_k       = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * ctx->stride_kv_bf16, sub_align);
    ctx->off_v       = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * ctx->stride_kv_bf16, sub_align);
    ctx->off_attn_q8 = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * ctx->stride_c_q8,    sub_align);
    ctx->off_gate    = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * ctx->stride_ff_bf16, sub_align);
    ctx->off_up_q8   = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * ctx->stride_ff_q8,   sub_align);
    ctx->off_logits  = ws_bytes; ws_bytes += Q1_ALIGN_UP(ctx->stride_v_bf16,                      sub_align);

    st = drv_ops->mem_alloc(drv, ws_bytes, &ctx->ws);
    if (st != Q1_OK) {
        set_err(st, "mem_alloc(workspace %zu B): %s", ws_bytes, Q1_StatusString(st));
        goto fail;
    }
    ctx->ws_phy = (uint32_t)drv_ops->mem_phy_addr(ctx->ws);

    size_t kv_elems = (size_t)ctx->cfg.n_layers * seq_len * ctx->kv_dim;
    ctx->row_f32_scratch = malloc((size_t)ctx->cfg.hidden_size * sizeof(float));
    ctx->k_cache         = calloc(kv_elems, sizeof(uint16_t));
    ctx->v_cache         = calloc(kv_elems, sizeof(uint16_t));
    ctx->attn_scores     = malloc((size_t)seq_len * sizeof(float));
    if (!ctx->row_f32_scratch || !ctx->k_cache || !ctx->v_cache || !ctx->attn_scores) {
        st = set_err(Q1_ENOMEM, "OOM for KV cache / scratch");
        goto fail;
    }

    st = init_rope_tables(ctx);
    if (st == Q1_OK)
        st = compile_decode_cmds(ctx);
    if (st != Q1_OK)
        goto fail;

    if (drv_ops->perf_reset)
        (void)drv_ops->perf_reset(drv);
    ctx->stats.load_ns            = now_ns() - t_start;
    ctx->stats.perf.total_weights = ctx->cfg.n_layers * 7u + 1u;
    *out_ctx = ctx;
    return Q1_OK;

fail:
    free(scratch.data);
    Q1_GgufClose(gguf);
    q1v3_close(ctx);
    return st;
}

static Q1_Status forward_chunk(struct q1_llm_ctx* ctx,
                               const int32_t* tokens,
                               uint32_t rows,
                               uint32_t start_pos,
                               float* out_logits) {
    uint8_t* base = (uint8_t*)ctx->dops->mem_ptr(ctx->ws);
    int st_en     = ctx->enable_stats;
    uint64_t t0   = 0;

    if (st_en) t0 = now_ns();
    embed_tokens_bf16(ctx, tokens, rows, base + ctx->off_x);
    ctx->dops->mem_sync(ctx->ws, ctx->off_x, (size_t)rows * ctx->stride_c_bf16, Q1_SYNC_TO_DEVICE);
    if (st_en) ctx->stats.embed_ns += now_ns() - t0;

    for (uint32_t l = 0; l < ctx->cfg.n_layers; l++) {
        V3Layer* blk = &ctx->layers[l];

        /* 1. Attention Pre-RMSNorm -> Q8_G128 */
        if (st_en) t0 = now_ns();
        ctx->dops->mem_sync(ctx->ws, ctx->off_x, (size_t)rows * ctx->stride_c_bf16, Q1_SYNC_FROM_DEVICE);
        rmsnorm_bf16_to_q8(base + ctx->off_x, ctx->stride_c_bf16,
                           base + ctx->off_norm_q8, ctx->stride_c_q8,
                           ctx->row_f32_scratch,
                           blk->attn_norm, rows, ctx->cfg.hidden_size, ctx->eps);
        ctx->dops->mem_sync(ctx->ws, ctx->off_norm_q8, (size_t)rows * ctx->stride_c_q8, Q1_SYNC_TO_DEVICE);
        if (st_en) ctx->stats.norm_rope_ns += now_ns() - t0;

        /* 2. 融合 QKV 投影（共享常驻 Act Bank 0） */
        if (st_en) t0 = now_ns();
        Q1_Status st;
        if (rows == 1u) {
            st = run_compiled_cmd(ctx, &blk->cmd_qkv);
        } else {
            V3EmitBuf eb;
            memset(&eb, 0, sizeof eb);
            V3MatMulSpec qkv[3];
            make_qkv_specs(ctx, blk, rows, qkv);
            st = emit_fused_shared_act(ctx, qkv, 3u, &eb);
            if (st == Q1_OK) st = run_eager_buf(ctx, &eb);
            emit_buf_free(&eb);
        }
        if (st_en) ctx->stats.linear_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "QKV failed at layer %u: %s", l, Q1_StatusString(st));

        /* 3. QK-Norm + RoPE */
        if (st_en) t0 = now_ns();
        ctx->dops->mem_sync(ctx->ws, ctx->off_q, (size_t)rows * ctx->stride_c_bf16,  Q1_SYNC_FROM_DEVICE);
        ctx->dops->mem_sync(ctx->ws, ctx->off_k, (size_t)rows * ctx->stride_kv_bf16, Q1_SYNC_FROM_DEVICE);
        ctx->dops->mem_sync(ctx->ws, ctx->off_v, (size_t)rows * ctx->stride_kv_bf16, Q1_SYNC_FROM_DEVICE);

        qk_norm_and_rope_bf16(base + ctx->off_q, ctx->stride_c_bf16, rows,
                              ctx->cfg.n_heads, ctx->cfg.head_dim, blk->q_norm, ctx->eps,
                              ctx->rope_cos, ctx->rope_sin, start_pos);
        qk_norm_and_rope_bf16(base + ctx->off_k, ctx->stride_kv_bf16, rows,
                              ctx->cfg.n_kv_heads, ctx->cfg.head_dim, blk->k_norm, ctx->eps,
                              ctx->rope_cos, ctx->rope_sin, start_pos);
        if (st_en) ctx->stats.norm_rope_ns += now_ns() - t0;

        /* 4. 因果 GQA Attention -> 直接输出 Q8_G128 */
        if (st_en) t0 = now_ns();
        causal_gqa_to_q8(ctx, l, start_pos, rows,
                         base + ctx->off_q, base + ctx->off_k, base + ctx->off_v,
                         base + ctx->off_attn_q8);
        ctx->dops->mem_sync(ctx->ws, ctx->off_attn_q8, (size_t)rows * ctx->stride_c_q8, Q1_SYNC_TO_DEVICE);
        if (st_en) ctx->stats.attn_ns += now_ns() - t0;

        /* 5. WO + 残差 vx -> vtmp */
        if (st_en) t0 = now_ns();
        if (rows == 1u) {
            st = run_compiled_cmd(ctx, &blk->cmd_wo);
        } else {
            V3EmitBuf eb;
            memset(&eb, 0, sizeof eb);
            V3MatMulSpec wo;
            make_wo_spec(ctx, blk, rows, &wo);
            st = emit_single_matmul(ctx, &wo, &eb);
            if (st == Q1_OK) st = run_eager_buf(ctx, &eb);
            emit_buf_free(&eb);
        }
        if (st_en) ctx->stats.linear_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "WO failed at layer %u: %s", l, Q1_StatusString(st));

        /* 6. FFN Pre-RMSNorm -> Q8_G128 */
        if (st_en) t0 = now_ns();
        ctx->dops->mem_sync(ctx->ws, ctx->off_tmp, (size_t)rows * ctx->stride_c_bf16, Q1_SYNC_FROM_DEVICE);
        rmsnorm_bf16_to_q8(base + ctx->off_tmp, ctx->stride_c_bf16,
                           base + ctx->off_norm_q8, ctx->stride_c_q8,
                           ctx->row_f32_scratch,
                           blk->ffn_norm, rows, ctx->cfg.hidden_size, ctx->eps);
        ctx->dops->mem_sync(ctx->ws, ctx->off_norm_q8, (size_t)rows * ctx->stride_c_q8, Q1_SYNC_TO_DEVICE);
        if (st_en) ctx->stats.norm_rope_ns += now_ns() - t0;

        /* 7. SwiGLU FFN（gate[SiLU] -> up[MUL, 硬件直出 Q8_G128] -> down[ADD vtmp]） */
        if (st_en) t0 = now_ns();
        if (rows == 1u) {
            st = run_compiled_cmd(ctx, &blk->cmd_ffn);
        } else {
            V3EmitBuf eb;
            memset(&eb, 0, sizeof eb);
            V3MatMulSpec ffn[3];
            make_ffn_specs(ctx, blk, rows, ffn);
            st = Q1_OK;
            for (size_t i = 0; i < 3u && st == Q1_OK; i++)
                st = emit_single_matmul(ctx, &ffn[i], &eb);
            if (st == Q1_OK) st = run_eager_buf(ctx, &eb);
            emit_buf_free(&eb);
        }
        if (st_en) ctx->stats.linear_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "FFN failed at layer %u: %s", l, Q1_StatusString(st));
    }

    if (out_logits) {
        size_t last_off = ctx->off_x + (size_t)(rows - 1u) * ctx->stride_c_bf16;
        if (st_en) t0 = now_ns();
        ctx->dops->mem_sync(ctx->ws, last_off, ctx->stride_c_bf16, Q1_SYNC_FROM_DEVICE);
        rmsnorm_bf16_to_q8(base + last_off, ctx->stride_c_bf16,
                           base + ctx->off_norm_q8, ctx->stride_c_q8,
                           ctx->row_f32_scratch,
                           ctx->final_norm, 1u, ctx->cfg.hidden_size, ctx->eps);
        ctx->dops->mem_sync(ctx->ws, ctx->off_norm_q8, ctx->stride_c_q8, Q1_SYNC_TO_DEVICE);
        if (st_en) ctx->stats.norm_rope_ns += now_ns() - t0;

        if (st_en) t0 = now_ns();
        Q1_Status st = run_compiled_cmd(ctx, &ctx->cmd_lm_head);
        if (st_en) ctx->stats.linear_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "lm_head failed: %s", Q1_StatusString(st));

        ctx->dops->mem_sync(ctx->ws, ctx->off_logits, ctx->stride_v_bf16, Q1_SYNC_FROM_DEVICE);
        const uint16_t* lp = (const uint16_t*)(base + ctx->off_logits);
        for (uint32_t v = 0; v < ctx->cfg.vocab_size; v++)
            out_logits[v] = q1_bf16_to_f32(lp[v]);
    }
    return Q1_OK;
}

static void q1v3_get_config(const Q1_LlmCtx ctx, Q1_LlmConfig* out_cfg) {
    if (ctx && out_cfg)
        *out_cfg = ctx->cfg;
}

static uint32_t q1v3_pos(const Q1_LlmCtx ctx) {
    return ctx ? ctx->pos : 0u;
}

static void q1v3_reset(Q1_LlmCtx ctx) {
    if (ctx)
        ctx->pos = 0u;
}

static Q1_Status q1v3_truncate(Q1_LlmCtx ctx, uint32_t pos) {
    if (!ctx || pos > ctx->pos)
        return set_err(Q1_EINVAL, "invalid truncate position");
    ctx->pos = pos;
    return Q1_OK;
}

static Q1_Status q1v3_forward(Q1_LlmCtx ctx, const int32_t* tokens,
                              uint32_t n_tokens, float* out_logits) {
    g_v3_err[0] = '\0';
    if (!ctx || !tokens || n_tokens == 0)
        return set_err(Q1_EINVAL, "invalid forward arguments");
    if (ctx->pos > ctx->cfg.max_seq_len || n_tokens > ctx->cfg.max_seq_len - ctx->pos)
        return set_err(Q1_EINVAL, "context overflow");

    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= ctx->cfg.vocab_size)
            return set_err(Q1_EINVAL, "token out of range");
    }

    uint64_t call_start = ctx->enable_stats ? now_ns() : 0;
    uint32_t done = 0;
    while (done < n_tokens) {
        uint32_t rem   = n_tokens - done;
        uint32_t batch = rem < ctx->cfg.max_batch_len ? rem : ctx->cfg.max_batch_len;
        int is_last    = (done + batch == n_tokens);
        Q1_Status st = forward_chunk(ctx, tokens + done, batch, ctx->pos + done,
                                     is_last ? out_logits : NULL);
        if (st != Q1_OK)
            return st;
        done += batch;
    }

    ctx->pos += n_tokens;
    if (ctx->enable_stats) {
        uint64_t elapsed = now_ns() - call_start;
        if (n_tokens == 1u) {
            ctx->stats.decode_tokens += 1u;
            ctx->stats.decode_ns     += elapsed;
        } else {
            ctx->stats.prefill_tokens += n_tokens;
            ctx->stats.prefill_ns     += elapsed;
        }
    }
    return Q1_OK;
}

static Q1_Status q1v3_tokenize(const Q1_LlmCtx ctx, const char* text, int parse_special,
                               int32_t* out_ids, uint32_t capacity, uint32_t* out_count) {
    return ctx ? Q1_BpeEncode(ctx->bpe, text, parse_special, out_ids, capacity, out_count) : Q1_EINVAL;
}

static Q1_Status q1v3_token_bytes(const Q1_LlmCtx ctx, int32_t token_id,
                                  const char** out_bytes, size_t* out_len) {
    return ctx ? Q1_BpeDecodeToken(ctx->bpe, token_id, out_bytes, out_len) : Q1_EINVAL;
}

static int q1v3_is_eog(const Q1_LlmCtx ctx, int32_t token_id) {
    return ctx ? Q1_BpeIsEog(ctx->bpe, token_id) : 0;
}

static uint64_t xorshift64(uint64_t* state) {
    uint64_t x = *state ? *state : 0x9e3779b97f4a7c15ull;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

typedef struct {
    float    logit;
    uint32_t id;
} SampleCand;

static int cmp_cand_desc(const void* a, const void* b) {
    const SampleCand* ca = (const SampleCand*)a;
    const SampleCand* cb = (const SampleCand*)b;
    if (ca->logit < cb->logit)
        return 1;
    if (ca->logit > cb->logit)
        return -1;
    return (ca->id > cb->id) - (ca->id < cb->id);
}

static void heap_sift_down(SampleCand* h, uint32_t n, uint32_t idx) {
    for (;;) {
        uint32_t left = idx * 2u + 1u;
        if (left >= n)
            break;
        uint32_t smallest = left;
        uint32_t right = left + 1u;
        if (right < n && h[right].logit < h[left].logit)
            smallest = right;
        if (h[idx].logit <= h[smallest].logit)
            break;
        SampleCand tmp = h[idx];
        h[idx] = h[smallest];
        h[smallest] = tmp;
        idx = smallest;
    }
}

static void apply_repeat_penalty(float* logits, uint32_t vocab_size,
                                 const int32_t* recent, uint32_t recent_len,
                                 float penalty) {
    if (penalty <= 1.0f || !recent || recent_len == 0u)
        return;
    for (uint32_t i = 0; i < recent_len; i++) {
        int32_t tok = recent[i];
        if (tok < 0 || (uint32_t)tok >= vocab_size)
            continue;
        int seen = 0;
        for (uint32_t j = 0; j < i; j++) {
            if (recent[j] == tok) {
                seen = 1;
                break;
            }
        }
        if (seen)
            continue;
        float v = logits[tok];
        logits[tok] = (v > 0.0f) ? (v / penalty) : (v * penalty);
    }
}

static int32_t sample_token(struct q1_llm_ctx* ctx, const float* logits,
                            float temperature, uint32_t top_k, float top_p,
                            uint64_t* rng) {
    uint32_t V = ctx->cfg.vocab_size;
    if (temperature <= 0.0f) {
        uint32_t best = 0;
        for (uint32_t i = 1; i < V; i++) {
            if (logits[i] > logits[best])
                best = i;
        }
        return (int32_t)best;
    }

    uint32_t n_cand = (top_k > 0u && top_k < V) ? top_k : V;
    SampleCand stack_cands[256];
    SampleCand* cands = stack_cands;
    if (n_cand > 256u) {
        cands = malloc((size_t)n_cand * sizeof(SampleCand));
        if (!cands) {
            uint32_t best = 0;
            for (uint32_t i = 1; i < V; i++) {
                if (logits[i] > logits[best])
                    best = i;
            }
            return (int32_t)best;
        }
    }

    if (n_cand < V) {
        for (uint32_t i = 0; i < n_cand; i++) {
            cands[i].logit = logits[i];
            cands[i].id    = i;
        }
        for (uint32_t i = n_cand / 2u; i > 0u; i--)
            heap_sift_down(cands, n_cand, i - 1u);
        for (uint32_t i = n_cand; i < V; i++) {
            if (logits[i] > cands[0].logit) {
                cands[0].logit = logits[i];
                cands[0].id    = i;
                heap_sift_down(cands, n_cand, 0u);
            }
        }
    } else {
        for (uint32_t i = 0; i < V; i++) {
            cands[i].logit = logits[i];
            cands[i].id    = i;
        }
    }
    qsort(cands, n_cand, sizeof(SampleCand), cmp_cand_desc);

    float inv_temp = 1.0f / temperature;
    float max_l = cands[0].logit * inv_temp;
    float* probs = ctx->sample_logits;
    float sum = 0.0f;
    for (uint32_t i = 0; i < n_cand; i++) {
        probs[i] = expf(cands[i].logit * inv_temp - max_l);
        sum += probs[i];
    }

    uint32_t n_keep = n_cand;
    float kept_sum = sum;
    if (top_p > 0.0f && top_p < 1.0f && sum > 0.0f) {
        float cutoff = top_p * sum;
        float acc = 0.0f;
        n_keep = 0u;
        for (uint32_t i = 0; i < n_cand; i++) {
            acc += probs[i];
            n_keep = i + 1u;
            if (acc >= cutoff)
                break;
        }
        kept_sum = acc;
    }

    float r = (float)((xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0));
    float target = r * kept_sum;
    float cdf = 0.0f;
    int32_t picked = (int32_t)cands[n_keep - 1u].id;
    for (uint32_t i = 0; i < n_keep; i++) {
        cdf += probs[i];
        if (cdf >= target) {
            picked = (int32_t)cands[i].id;
            break;
        }
    }

    if (cands != stack_cands)
        free(cands);
    return picked;
}

static Q1_Status q1v3_generate(Q1_LlmCtx ctx, const char* prompt, const Q1_LlmGenParams* params,
                               Q1_LlmTokenCallback on_token, void* user_data,
                               uint32_t* out_generated) {
    g_v3_err[0] = '\0';
    if (out_generated)
        *out_generated = 0u;
    if (!ctx || !prompt)
        return set_err(Q1_EINVAL, "invalid generate arguments");

    Q1_LlmGenParams gp;
    Q1_LlmGenParamsInit(&gp);
    if (params)
        gp = *params;

    if (!ctx->sample_logits) {
        ctx->sample_logits = malloc((size_t)ctx->cfg.vocab_size * sizeof(float));
        if (!ctx->sample_logits)
            return set_err(Q1_ENOMEM, "OOM for sample_logits");
    }

    char* formatted = NULL;
    const char* text = prompt;
    if (gp.use_chat_template) {
        static const char prefix[] = "<|im_start|>user\n";
        static const char suffix[] = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        size_t sz = (sizeof prefix - 1u) + strlen(prompt) + (sizeof suffix - 1u) + 1u;
        formatted = malloc(sz);
        if (!formatted)
            return set_err(Q1_ENOMEM, "OOM for chat prompt");
        snprintf(formatted, sz, "%s%s%s", prefix, prompt, suffix);
        text = formatted;
    }

    uint32_t prompt_len = 0;
    (void)Q1_BpeEncode(ctx->bpe, text, 1, NULL, 0, &prompt_len);
    if (prompt_len == 0 || ctx->pos + prompt_len > ctx->cfg.max_seq_len) {
        free(formatted);
        return set_err(Q1_EINVAL, "invalid prompt length %u", prompt_len);
    }

    int32_t* ids = malloc((size_t)prompt_len * sizeof(int32_t));
    if (!ids) {
        free(formatted);
        return set_err(Q1_ENOMEM, "OOM for prompt token IDs");
    }
    Q1_Status st = Q1_BpeEncode(ctx->bpe, text, 1, ids, prompt_len, &prompt_len);
    free(formatted);
    if (st != Q1_OK) {
        free(ids);
        return set_err(st, "BPE encode failed");
    }

    float* logits = malloc((size_t)ctx->cfg.vocab_size * sizeof(float));
    if (!logits) {
        free(ids);
        return set_err(Q1_ENOMEM, "OOM for logits");
    }

    st = q1v3_forward(ctx, ids, prompt_len, gp.max_new_tokens > 0 ? logits : NULL);
    if (st != Q1_OK) {
        free(ids);
        free(logits);
        return st;
    }

    uint32_t rep_win = (gp.repeat_penalty > 1.0f && gp.repeat_last_n > 0u) ? gp.repeat_last_n : 0u;
    int32_t* recent = NULL;
    uint32_t recent_len = 0u;
    uint32_t recent_pos = 0u;
    if (rep_win > 0u) {
        recent = malloc((size_t)rep_win * sizeof(int32_t));
        if (recent) {
            uint32_t start = prompt_len > rep_win ? (prompt_len - rep_win) : 0u;
            for (uint32_t i = start; i < prompt_len; i++) {
                recent[recent_pos] = ids[i];
                recent_pos = (recent_pos + 1u) % rep_win;
                if (recent_len < rep_win)
                    recent_len++;
            }
        }
    }
    free(ids);

    uint64_t rng = gp.seed;
    uint32_t generated = 0;
    for (uint32_t step = 0; step < gp.max_new_tokens; step++) {
        if (recent)
            apply_repeat_penalty(logits, ctx->cfg.vocab_size, recent, recent_len, gp.repeat_penalty);
        int32_t next = sample_token(ctx, logits, gp.temperature, gp.top_k, gp.top_p, &rng);
        if (Q1_BpeIsEog(ctx->bpe, next))
            break;

        if (recent) {
            recent[recent_pos] = next;
            recent_pos = (recent_pos + 1u) % rep_win;
            if (recent_len < rep_win)
                recent_len++;
        }

        const char* piece = NULL;
        size_t piece_len  = 0;
        st = Q1_BpeDecodeToken(ctx->bpe, next, &piece, &piece_len);
        if (st != Q1_OK) {
            free(recent);
            free(logits);
            return set_err(st, "BPE decode failed");
        }

        generated++;
        if (on_token && on_token(next, piece, piece_len, user_data) != 0)
            break;

        if (step + 1u == gp.max_new_tokens || ctx->pos >= ctx->cfg.max_seq_len)
            break;

        st = q1v3_forward(ctx, &next, 1u, logits);
        if (st != Q1_OK) {
            free(recent);
            free(logits);
            return st;
        }
    }

    free(recent);
    free(logits);
    if (out_generated)
        *out_generated = generated;
    return Q1_OK;
}

static Q1_Status q1v3_get_stats(const Q1_LlmCtx ctx, Q1_LlmStats* out_stats) {
    if (!ctx || !out_stats)
        return Q1_EINVAL;
    *out_stats = ctx->stats;
    if (out_stats->linear_ns > out_stats->perf.hw_submit_ns)
        out_stats->perf.cpu_prep_sync_ns = out_stats->linear_ns - out_stats->perf.hw_submit_ns;
    out_stats->perf.hw_counter_count = 0u;
    if (ctx->dops->perf_read) {
        size_t total = 0u;
        Q1_Status st = ctx->dops->perf_read(ctx->drv,
                                            out_stats->perf.hw_counters,
                                            Q1_MAX_HW_COUNTERS,
                                            &total);
        if (st != Q1_OK)
            return st;
        out_stats->perf.hw_counter_count = (uint32_t)(total < Q1_MAX_HW_COUNTERS ? total : Q1_MAX_HW_COUNTERS);
        const Q1_PerfCounter* cyc = Q1_PerfFindCounter(out_stats->perf.hw_counters,
                                                       out_stats->perf.hw_counter_count,
                                                       "cycles");
        if (cyc)
            out_stats->perf.hw_cycles = cyc->value;
    }
    return Q1_OK;
}

static void q1v3_reset_stats(Q1_LlmCtx ctx) {
    if (!ctx)
        return;
    uint64_t saved_load = ctx->stats.load_ns;
    Q1_Perf saved_perf  = ctx->stats.perf;
    Q1_PerfResetDynamic(&saved_perf);
    memset(&ctx->stats, 0, sizeof ctx->stats);
    ctx->stats.load_ns = saved_load;
    ctx->stats.perf    = saved_perf;
    if (ctx->dops->perf_reset)
        (void)ctx->dops->perf_reset(ctx->drv);
}

static const char* q1v3_last_error(void) {
    return g_v3_err;
}

static const Q1_LlmOps g_qwen3_q1v3_llm_ops = {
    .open        = q1v3_open,
    .close       = q1v3_close,
    .get_config  = q1v3_get_config,
    .pos         = q1v3_pos,
    .reset       = q1v3_reset,
    .truncate    = q1v3_truncate,
    .forward     = q1v3_forward,
    .tokenize    = q1v3_tokenize,
    .token_bytes = q1v3_token_bytes,
    .is_eog      = q1v3_is_eog,
    .generate    = q1v3_generate,
    .get_stats   = q1v3_get_stats,
    .reset_stats = q1v3_reset_stats,
    .last_error  = q1v3_last_error
};

static const Q1_ModelPkg g_qwen3_q1v3_pkg = {
    .abi_version    = Q1_MODEL_ABI_VERSION,
    .task_kind      = Q1_TASK_LLM,
    .pkg_name       = "qwen3_q1v3",
    .model_family   = "qwen3",
    .required_hw_id = Q1_HW_ID_V3,
    .ops            = &g_qwen3_q1v3_llm_ops
};

const Q1_ModelPkg* q1_model_pkg_get(void) {
    return &g_qwen3_q1v3_pkg;
}
