/*
 * q1-v4-linear.c —— Q1-NPU hw/v4 跨模型共用线性层执行器实现。
 */

#define _POSIX_C_SOURCE 200809L

#include "q1-v4-linear.h"
#include "../../util/q1-format.h"
#include "../../util/q1-fp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 常驻 VPU IMEM 入口地址，PC 48..127 留给模型。 */
#define V4_LIN_PC_COPY Q1_V4_PC_COPY
#define V4_LIN_PC_PWL  12u
#define V4_LIN_PC_ADD  18u
#define V4_LIN_PC_MUL  Q1_V4_PC_MUL
#define V4_LIN_PC_Q8   32u

static int default_hw_wgt_allow(uint32_t gguf_type, void* user_data) {
    (void)user_data;
    return gguf_type == Q1_GGUF_TYPE_Q1_0;
}

/* ---------------- 常驻 256 段 PWL 表与核心 VPU 微码 ---------------- */

static float eval_pwl_fn(Q1_V4PwlKind kind, float x) {
    if (kind == Q1_V4_PWL_SILU)
        return x / (1.0f + expf(-x));
    if (kind == Q1_V4_PWL_GELU)
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    return x;
}

static void fill_v4_pwl_table(Q1_V4PwlKind kind, uint8_t* dst) {
    memset(dst, 0, Q1_V4_PWL_ENTRIES * 16u);
    for (uint32_t idx = 0u; idx < Q1_V4_PWL_ENTRIES; idx++) {
        float x0 = ((float)((int)idx - 128)) / 16.0f;
        float x1 = x0 + (1.0f / 16.0f);
        float y0 = eval_pwl_fn(kind, x0);
        float y1 = eval_pwl_fn(kind, x1);
        float slope     = (y1 - y0) * 16.0f;
        float intercept = y0 - slope * x0;
        if (idx == 0u)   { slope = 0.0f; intercept = 0.0f; }
        if (idx == 255u) { slope = 1.0f; intercept = 0.0f; }
        uint16_t s_bf = q1_f32_to_bf16(slope);
        uint16_t b_bf = q1_f32_to_bf16(intercept);
        uint8_t* entry = dst + (size_t)idx * 16u;
        entry[0] = (uint8_t)(s_bf & 0xFFu);
        entry[1] = (uint8_t)(s_bf >> 8);
        entry[2] = (uint8_t)(b_bf & 0xFFu);
        entry[3] = (uint8_t)(b_bf >> 8);
    }
}

Q1_Status q1_v4_linear_ctx_init(Q1_V4LinearCtx* ctx, Q1_Driver drv, const Q1_DrvOps* dops,
                                Q1_V4PwlKind pwl_kind, Q1_V4WgtAllowFn allow_fn, void* allow_ud) {
    if (!ctx || !drv || !dops)
        return Q1_EINVAL;
    memset(ctx, 0, sizeof *ctx);

    Q1_DrvInfo dinfo;
    Q1_Status st = dops->get_info(drv, &dinfo);
    if (st != Q1_OK)
        return st;
    if (dinfo.hw_id != Q1_HW_ID_V4)
        return Q1_ENOTSUP;

    ctx->drv      = drv;
    ctx->dops     = dops;
    ctx->drv_info = dinfo;
    ctx->pwl_kind = pwl_kind;
    ctx->allow_fn = allow_fn ? allow_fn : default_hw_wgt_allow;
    ctx->allow_ud = allow_ud;
    return Q1_OK;
}

void q1_v4_linear_trim_scratch(Q1_V4LinearCtx* ctx) {
    if (!ctx)
        return;
    free(ctx->load_scratch);
    ctx->load_scratch     = NULL;
    ctx->load_scratch_cap = 0u;
}

void q1_v4_linear_ctx_free(Q1_V4LinearCtx* ctx) {
    if (!ctx)
        return;
    if (ctx->dops) {
        if (ctx->pwl_mem)        ctx->dops->mem_free(ctx->pwl_mem);
        if (ctx->eager_insn_mem) ctx->dops->mem_free(ctx->eager_insn_mem);
    }
    q1_v4_linear_trim_scratch(ctx);
    Q1_SoftScratchFree(&ctx->soft_scratch);
    memset(ctx, 0, sizeof *ctx);
}

Q1_Status q1_v4_linear_ensure_hw_ready(Q1_V4LinearCtx* ctx) {
    if (!ctx || !ctx->drv || !ctx->dops)
        return Q1_EINVAL;
    if (ctx->hw_resident_ready)
        return Q1_OK;

    const uint16_t prog_copy[] = {
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_vst(0u, 2u, 0u, 1u),
        q1_v4_uop_loop(0u, V4_LIN_PC_COPY, 0u),
        q1_v4_uop_loop(1u, V4_LIN_PC_COPY, 0u),
        q1_v4_uop_halt()
    };
    /* 两个独立向量交错以隐藏同步 Acc 读延迟。Decode 的 8 列尾块仍走单向量。 */
    const uint16_t prog_copy2[] = {
        q1_v4_uop_vld(0, 0, 0, 1), q1_v4_uop_vld(1, 0, 0, 1),
        q1_v4_uop_vst(0, 2, 0, 1), q1_v4_uop_vst(1, 2, 0, 1),
        q1_v4_uop_loop(0, Q1_V4_PC_COPY2, 0),
        q1_v4_uop_loop(1, Q1_V4_PC_COPY2, 0),
        q1_v4_uop_halt()
    };
    const uint16_t prog_pwl[] = {
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VPWL, 1u, Q1_V4_VSRC_V(0u), 0u, 0u),
        q1_v4_uop_vst(1u, 2u, 0u, 1u),
        q1_v4_uop_loop(0u, V4_LIN_PC_PWL, 0u),
        q1_v4_uop_loop(1u, V4_LIN_PC_PWL, 0u),
        q1_v4_uop_halt()
    };
    const uint16_t prog_add[] = {
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_vld(1u, 1u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VADD, 2u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_V(1u), 0u),
        q1_v4_uop_vst(2u, 2u, 0u, 1u),
        q1_v4_uop_loop(0u, V4_LIN_PC_ADD, 0u),
        q1_v4_uop_loop(1u, V4_LIN_PC_ADD, 0u),
        q1_v4_uop_halt()
    };
    const uint16_t prog_mul[] = {
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_vld(1u, 1u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VMUL, 2u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_V(1u), 0u),
        q1_v4_uop_vst(2u, 2u, 0u, 1u),
        q1_v4_uop_loop(0u, V4_LIN_PC_MUL, 0u),
        q1_v4_uop_loop(1u, V4_LIN_PC_MUL, 0u),
        q1_v4_uop_halt()
    };
    /* 每个外循环 128 个 BF16，先求 absmax，再回扫量化。零输入的 SRECIP 返回 0。
     * VSP 头占 1 字，Act 头独立存放；通过 half_offset 复用同一程序。 */
    const uint16_t prog_q8[] = {
        q1_v4_uop_r(Q1_V4_UOP_SALU, 0, 0, Q1_V4_SSRC_ZERO, Q1_V4_SALU_MOV_B),
        q1_v4_uop_r(Q1_V4_UOP_VADD, 2, Q1_V4_VSRC_S(0), Q1_V4_VSRC_S(0), 0),
        q1_v4_uop_vld(0, 0, 0, 1),
        q1_v4_uop_r(Q1_V4_UOP_VMAX, 2, 0, 2, Q1_V4_VFLG_ABS_A),
        q1_v4_uop_loop(0, V4_LIN_PC_Q8 + 2, 0),
        q1_v4_uop_r(Q1_V4_UOP_VRED_MAX, 0, 2, 0, 0),
        q1_v4_uop_r(Q1_V4_UOP_SALU, 0, 0, Q1_V4_SSRC_IMM0, Q1_V4_SALU_MUL),
        q1_v4_uop_r(Q1_V4_UOP_SRECIP, 1, 0, 0, 0),
        q1_v4_uop_agu_ctrl(0, 0),
        q1_v4_uop_vquant_st(0, 2, 1, 0, 0),
        q1_v4_uop_vld(0, 0, 0, 1),
        q1_v4_uop_r(Q1_V4_UOP_VMUL, 1, 0, Q1_V4_VSRC_S(1), 0),
        q1_v4_uop_vquant_st(1, 2, 0, 1, 1),
        q1_v4_uop_loop(0, V4_LIN_PC_Q8 + 10, 0),
        q1_v4_uop_loop(1, V4_LIN_PC_Q8, 0),
        q1_v4_uop_halt()
    };

    Q1_Status st = Q1_OK;
    if (ctx->pwl_kind != Q1_V4_PWL_NONE) {
        const size_t pwl_bytes = Q1_V4_PWL_ENTRIES * 16u;
        st = ctx->dops->mem_alloc(ctx->drv, pwl_bytes, &ctx->pwl_mem);
        if (st != Q1_OK)
            return st;
        fill_v4_pwl_table(ctx->pwl_kind, (uint8_t*)ctx->dops->mem_ptr(ctx->pwl_mem));
        ctx->dops->mem_sync(ctx->pwl_mem, 0u, pwl_bytes, Q1_SYNC_TO_DEVICE);
    }

    Q1_V4CmdBuf cb;
    q1_v4_cmd_init(&cb);
    if (ctx->pwl_mem) {
        q1_v4_cmd_load_pwl(&cb, 0u, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_VPU), 0u,
                           (uint32_t)ctx->dops->mem_phy_addr(ctx->pwl_mem), Q1_V4_PWL_ENTRIES);
        q1_v4_cmd_vpu_prog(&cb, Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_LOAD), 0u,
                           V4_LIN_PC_COPY, prog_copy, (uint32_t)(sizeof prog_copy / sizeof prog_copy[0]));
    } else {
        q1_v4_cmd_vpu_prog(&cb, 0u, 0u,
                           V4_LIN_PC_COPY, prog_copy, (uint32_t)(sizeof prog_copy / sizeof prog_copy[0]));
    }
    q1_v4_cmd_vpu_prog(&cb, 0u, 0u, Q1_V4_PC_COPY2, prog_copy2, sizeof prog_copy2 / sizeof prog_copy2[0]);
    q1_v4_cmd_vpu_prog(&cb, 0u, 0u, V4_LIN_PC_PWL, prog_pwl, (uint32_t)(sizeof prog_pwl / sizeof prog_pwl[0]));
    q1_v4_cmd_vpu_prog(&cb, 0u, 0u, V4_LIN_PC_ADD, prog_add, (uint32_t)(sizeof prog_add / sizeof prog_add[0]));
    q1_v4_cmd_vpu_prog(&cb, 0u, 0u, V4_LIN_PC_MUL, prog_mul, (uint32_t)(sizeof prog_mul / sizeof prog_mul[0]));
    q1_v4_cmd_vpu_prog(&cb, 0u, 0u, V4_LIN_PC_Q8, prog_q8, sizeof prog_q8 / sizeof prog_q8[0]);
    q1_v4_cmd_finish(&cb);

    st = q1_v4_cmd_status(&cb);
    if (st != Q1_OK) {
        q1_v4_cmd_free(&cb);
        return st;
    }

    size_t cmd_bytes = q1_v4_cmd_bytes(&cb);
    Q1_DrvMem init_mem = NULL;
    st = ctx->dops->mem_alloc(ctx->drv, cmd_bytes, &init_mem);
    if (st != Q1_OK) {
        q1_v4_cmd_free(&cb);
        return st;
    }
    memcpy(ctx->dops->mem_ptr(init_mem), cb.insns, cmd_bytes);
    ctx->dops->mem_sync(init_mem, 0u, cmd_bytes, Q1_SYNC_TO_DEVICE);

    st = ctx->dops->submit(ctx->drv, init_mem, 0u, cb.count, NULL);
    ctx->dops->mem_free(init_mem);
    q1_v4_cmd_free(&cb);
    if (st != Q1_OK)
        return st;

    if (ctx->dops->perf_reset)
        (void)ctx->dops->perf_reset(ctx->drv);
    ctx->hw_resident_ready = 1;
    return Q1_OK;
}

uint32_t q1_v4_linear_max_hw_rows(uint32_t in_k) {
    (void)in_k;
    return 32u;
}

/* ---------------- 二态权重上传 / 回退装载 ---------------- */

void q1_v4_linear_weight_free(Q1_V4LinearCtx* ctx, Q1_V4LinearWeight* w) {
    if (!w)
        return;
    if (w->is_cpu_fallback) {
        Q1_SoftWeightFree(&w->soft_w);
    } else if (ctx && ctx->dops) {
        if (w->data_mem)  ctx->dops->mem_free(w->data_mem);
        if (w->scale_mem) ctx->dops->mem_free(w->scale_mem);
        free(w->nt_data_addrs);
        free(w->nt_scale_addrs);
        free(w->nt_cols);
    }
    memset(w, 0, sizeof *w);
}

static Q1_Status upload_hw_weight(Q1_V4LinearCtx* ctx, uint32_t gguf_type,
                                  const uint8_t* src_raw, uint32_t in_k, uint32_t out_n,
                                  Q1_V4LinearWeight* w) {
    if ((in_k % 128u) != 0u || out_n == 0u)
        return Q1_EINVAL;

    const Q1_V4WgtSpec* spec = q1_v4_wgt_spec_from_gguf(gguf_type);
    if (!spec)
        return Q1_ENOTSUP;
    const Q1_V4ActSpec* act_spec = q1_v4_resolve_act_spec(spec, Q1_ACT_QUANT_AUTO);
    if (!act_spec)
        return Q1_ENOTSUP;

    uint32_t n_padded   = (uint32_t)Q1_ALIGN_UP(out_n, 8u);
    uint32_t max_n_bank = (uint32_t)spec->max_blocks_bank * 4u;
    uint32_t n_tile     = 128u;
    if (n_tile > max_n_bank) n_tile = max_n_bank;
    if (n_tile > n_padded)   n_tile = n_padded;
    n_tile &= ~7u;
    if (n_tile == 0u)
        n_tile = 8u;

    uint32_t n_tiles = (n_padded + n_tile - 1u) / n_tile;

    size_t total_data = 0u, total_scale = 0u;
    size_t* d_offs    = malloc((size_t)n_tiles * sizeof(size_t));
    size_t* s_offs    = malloc((size_t)n_tiles * sizeof(size_t));
    w->nt_data_addrs  = malloc((size_t)n_tiles * sizeof(uint32_t));
    w->nt_scale_addrs = malloc((size_t)n_tiles * sizeof(uint32_t));
    w->nt_cols        = malloc((size_t)n_tiles * sizeof(uint32_t));
    if (!d_offs || !s_offs || !w->nt_data_addrs || !w->nt_scale_addrs || !w->nt_cols) {
        free(d_offs);
        free(s_offs);
        q1_v4_linear_weight_free(ctx, w);
        return Q1_ENOMEM;
    }

    for (uint32_t nt = 0u; nt < n_tiles; nt++) {
        uint32_t n_off = nt * n_tile;
        uint32_t n_len = (n_padded - n_off < n_tile) ? (n_padded - n_off) : n_tile;
        size_t db = 0u, sb = 0u;
        Q1_Status st = q1_v4_wgt_tile_bytes(spec, in_k, n_len, &db, &sb);
        if (st != Q1_OK) {
            free(d_offs);
            free(s_offs);
            q1_v4_linear_weight_free(ctx, w);
            return st;
        }
        w->nt_cols[nt] = n_len;
        d_offs[nt]     = total_data;
        s_offs[nt]     = total_scale;
        total_data    += db;
        total_scale   += sb;
    }

    Q1_Status st = ctx->dops->mem_alloc(ctx->drv, total_data, &w->data_mem);
    if (st == Q1_OK)
        st = ctx->dops->mem_alloc(ctx->drv, total_scale, &w->scale_mem);
    if (st != Q1_OK) {
        free(d_offs);
        free(s_offs);
        q1_v4_linear_weight_free(ctx, w);
        return st;
    }

    uint8_t* data_ptr  = (uint8_t*)ctx->dops->mem_ptr(w->data_mem);
    uint8_t* scale_ptr = (uint8_t*)ctx->dops->mem_ptr(w->scale_mem);
    uint32_t data_phy  = (uint32_t)ctx->dops->mem_phy_addr(w->data_mem);
    uint32_t scale_phy = (uint32_t)ctx->dops->mem_phy_addr(w->scale_mem);

    size_t row_raw_bytes = 0u;
    (void)Q1_FormatRowBytes(gguf_type, in_k, &row_raw_bytes);

    for (uint32_t nt = 0u; nt < n_tiles; nt++) {
        uint32_t n_off = nt * n_tile;
        uint32_t n_len = w->nt_cols[nt];
        w->nt_data_addrs[nt]  = data_phy  + (uint32_t)d_offs[nt];
        w->nt_scale_addrs[nt] = scale_phy + (uint32_t)s_offs[nt];

        if (n_off + n_len <= out_n) {
            st = q1_v4_pack_wgt_tile(spec, src_raw, in_k, out_n, n_off, n_len,
                                     data_ptr + d_offs[nt], scale_ptr + s_offs[nt]);
        } else {
            uint32_t n_valid = out_n - n_off;
            uint8_t* pad_raw = calloc((size_t)n_len, row_raw_bytes);
            if (!pad_raw) {
                st = Q1_ENOMEM;
            } else {
                memcpy(pad_raw, src_raw + (size_t)n_off * row_raw_bytes,
                       (size_t)n_valid * row_raw_bytes);
                st = q1_v4_pack_wgt_tile(spec, pad_raw, in_k, n_len, 0u, n_len,
                                         data_ptr + d_offs[nt], scale_ptr + s_offs[nt]);
                free(pad_raw);
            }
        }
        if (st != Q1_OK) {
            free(d_offs);
            free(s_offs);
            q1_v4_linear_weight_free(ctx, w);
            return st;
        }
    }

    free(d_offs);
    free(s_offs);

    ctx->dops->mem_sync(w->data_mem,  0u, total_data,  Q1_SYNC_TO_DEVICE);
    ctx->dops->mem_sync(w->scale_mem, 0u, total_scale, Q1_SYNC_TO_DEVICE);

    w->is_cpu_fallback = 0;
    w->gguf_type       = gguf_type;
    w->spec            = spec;
    w->act_spec        = act_spec;
    w->n               = out_n;
    w->n_padded        = n_padded;
    w->k               = in_k;
    w->k_blocks        = in_k / 128u;
    w->n_tile          = n_tile;
    w->n_tiles         = n_tiles;
    return Q1_OK;
}

Q1_Status q1_v4_linear_load_raw(Q1_V4LinearCtx* ctx, uint32_t gguf_type,
                                const void* raw_data, size_t raw_bytes,
                                uint32_t in_k, uint32_t out_n, const float* bias,
                                Q1_V4LinearWeight* out_w) {
    if (!ctx || !raw_data || !out_w || in_k == 0u || out_n == 0u)
        return Q1_EINVAL;
    memset(out_w, 0, sizeof *out_w);

    int hw_ok = (bias == NULL) &&
                ((in_k % 128u) == 0u) &&
                ctx->allow_fn(gguf_type, ctx->allow_ud);
    if (hw_ok) {
        Q1_Status st = upload_hw_weight(ctx, gguf_type, (const uint8_t*)raw_data, in_k, out_n, out_w);
        if (st == Q1_OK) {
            ctx->hw_weight_count += 1u;
            return Q1_OK;
        }
        if (st != Q1_ENOTSUP)
            return st;
    }

    Q1_Status st = Q1_SoftWeightInit(&out_w->soft_w, gguf_type, in_k, out_n, raw_data, raw_bytes);
    if (st != Q1_OK)
        return st;
    out_w->is_cpu_fallback = 1;
    out_w->gguf_type       = gguf_type;
    out_w->n               = out_n;
    out_w->k               = in_k;
    out_w->bias            = bias;
    ctx->cpu_weight_count += 1u;
    return Q1_OK;
}

Q1_Status q1_v4_linear_load_gguf(Q1_V4LinearCtx* ctx, const Q1_Gguf* gguf, const char* tensor_name,
                                 uint32_t in_k, uint32_t out_n, const float* bias,
                                 Q1_V4LinearWeight* out_w) {
    if (!ctx || !gguf || !tensor_name || !out_w)
        return Q1_EINVAL;
    const Q1_GgufTensor* t = Q1_GgufFindTensor(gguf, tensor_name);
    if (!t || t->rank != 2u || t->dims[0] != in_k || t->dims[1] != out_n)
        return Q1_EINVAL;
    if (!Q1_FormatFind(t->type))
        return Q1_ENOTSUP;

    if (t->bytes > ctx->load_scratch_cap) {
        void* next = realloc(ctx->load_scratch, t->bytes);
        if (!next)
            return Q1_ENOMEM;
        ctx->load_scratch     = next;
        ctx->load_scratch_cap = t->bytes;
    }
    Q1_Status st = Q1_GgufReadTensor(gguf, t, ctx->load_scratch, ctx->load_scratch_cap);
    if (st != Q1_OK)
        return st;
    return q1_v4_linear_load_raw(ctx, t->type, ctx->load_scratch, t->bytes,
                                 in_k, out_n, bias, out_w);
}

void q1_v4_linear_log_fallback(const Q1_V4LinearCtx* ctx) {
    if (!ctx || ctx->cpu_weight_count == 0u)
        return;
    uint32_t total = ctx->hw_weight_count + ctx->cpu_weight_count;
    fprintf(stderr, "[q1_v4_linear] note: %u/%u linear weights running on CPU fallback\n",
            ctx->cpu_weight_count, total);
}

/* ---------------- 四队列流式 MatMul 指令发射 ---------------- */

void q1_v4_emit_quant_g128(Q1_V4CmdBuf* cb, uint32_t pop, uint32_t push, uint32_t src_bank, uint32_t blocks,
                           uint32_t dst_target, uint32_t act_bank, uint32_t dst_base, uint32_t dst_step) {
    int act = dst_target == Q1_V4_AGU_ACT;
    if (!cb || cb->err != Q1_OK)
        return;
    if (src_bank > 3 || (!act && dst_target > 3) || act_bank > 1 || !blocks || blocks > Q1_V4_VSP_DEPTH / 16 ||
        dst_step > 1023 || dst_base > 1023 || (act && ((dst_base | dst_step) & 7)) ||
        dst_base + (blocks - 1) * dst_step + (act ? 8 : 9) > (act ? Q1_V4_ACT_BLOCKS * 8 : Q1_V4_VSP_DEPTH)) {
        cb->err = Q1_EINVAL;
        return;
    }
    Q1_V4VpuCfg cfg = {.act_bank = act_bank,
                       .inner_step = {1, 0, 1},
                       .outer_stride = {16, 0, dst_step},
                       .half_offset = {0, 0, !act},
                       .imm0 = q1_f32_to_bf16(1.0f / 127.0f)};
    Q1_V4VpuExec ex = {.pc = V4_LIN_PC_Q8, .inner_m1 = 15, .outer_m1 = blocks - 1};
    ex.agu[0].target = src_bank;
    ex.agu[2].target = dst_target;
    ex.agu[2].base = dst_base;
    q1_v4_cmd_vpu_cfg(cb, 0, 0, NULL, &cfg);
    q1_v4_cmd_vpu_exec(cb, pop, push, &ex);
}

Q1_Status q1_v4_linear_emit(const Q1_V4LinearCtx* ctx, const Q1_V4LinearWeight* w,
                            const Q1_V4LinearCall* call, Q1_V4CmdBuf* cb,
                            Q1_V4LinearInput input, Q1_V4LinearOutput output) {
    if (!ctx || !w || w->is_cpu_fallback || !call || !cb || call->rows > 32 ||
        (unsigned)input > Q1_V4_IN_ACT1 || (unsigned)output > Q1_V4_OUT_Q8_DDR)
        return Q1_EINVAL;
    const Q1_V4WgtSpec* ws = w->spec;
    const Q1_V4ActSpec* as = w->act_spec;

    uint32_t rows = call->rows;
    if (rows == 0u || w->k_blocks == 0u || w->n_tiles == 0u)
        return Q1_EINVAL;
    if ((call->post_op == Q1_V4_POST_SILU && ctx->pwl_kind != Q1_V4_PWL_SILU) ||
        (call->post_op == Q1_V4_POST_GELU && ctx->pwl_kind != Q1_V4_PWL_GELU))
        return Q1_EINVAL;

    int      decode   = (rows == 1u);
    uint32_t m_hw     = decode ? 1u : ((rows + 1u) & ~1u);
    int      need_aux = (call->post_op == Q1_V4_POST_ADD || call->post_op == Q1_V4_POST_MUL);
    int      is_pwl   = (call->post_op == Q1_V4_POST_SILU || call->post_op == Q1_V4_POST_GELU);

    if (m_hw > 32u)
        return Q1_EINVAL;

    uint32_t max_k_act = Q1_V4_ACT_BLOCKS / m_hw;
    if (max_k_act == 0u)
        return Q1_EINVAL;
    int act_resident = (m_hw * w->k_blocks <= Q1_V4_ACT_BLOCKS);
    int to_act = output == Q1_V4_OUT_Q8_ACT1;
    int to_ddr = output == Q1_V4_OUT_Q8_DDR;
    if ((input != Q1_V4_IN_DDR && !act_resident) ||
        (to_act && (!act_resident || input == Q1_V4_IN_ACT1 || w->n / 128 > Q1_V4_ACT_BLOCKS / m_hw)) ||
        ((to_act || to_ddr) && (call->post_op != Q1_V4_POST_MUL || w->n_tile != 128 || w->n % 128)))
        return Q1_EINVAL;

    uint32_t total_wgt_steps = 0u;
    for (uint32_t nt = 0u; nt < w->n_tiles; nt++) {
        uint32_t n_len     = w->nt_cols[nt];
        uint32_t max_k_wgt = ws->max_blocks_bank / (n_len / 4u);
        uint32_t max_k     = act_resident ? max_k_wgt : (max_k_wgt < max_k_act ? max_k_wgt : max_k_act);
        if (max_k == 0u)
            return Q1_EINVAL;
        total_wgt_steps += (w->k_blocks + max_k - 1u) / max_k;
    }

    const uint32_t lc = Q1_V4_SEM(Q1_V4_Q_LOAD,  Q1_V4_Q_COMP);
    const uint32_t cl = Q1_V4_SEM(Q1_V4_Q_COMP,  Q1_V4_Q_LOAD);
    const uint32_t lv = Q1_V4_SEM(Q1_V4_Q_LOAD,  Q1_V4_Q_VPU);
    const uint32_t vl = Q1_V4_SEM(Q1_V4_Q_VPU,   Q1_V4_Q_LOAD);
    const uint32_t cv = Q1_V4_SEM(Q1_V4_Q_COMP,  Q1_V4_Q_VPU);
    const uint32_t vc = Q1_V4_SEM(Q1_V4_Q_VPU,   Q1_V4_Q_COMP);
    const uint32_t vs = Q1_V4_SEM(Q1_V4_Q_VPU,   Q1_V4_Q_STORE);
    const uint32_t sv = Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_VPU);
    const uint32_t ls = Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_STORE);
    const uint32_t sl = Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_LOAD);

    if (act_resident && input == Q1_V4_IN_DDR) {
        uint32_t x_stride = (m_hw > 1u) ? call->in_act_stride : 0u;
        q1_v4_cmd_load_act(cb, 0u, 0u, as, 0u, 0u,
                           call->in_act_phy, x_stride, m_hw, w->k_blocks);
    }

    uint32_t wgt_step   = 0u;
    uint32_t prev_cfg_n = 0u;

    for (uint32_t nt = 0u; nt < w->n_tiles; nt++) {
        uint32_t n_off   = nt * w->n_tile;
        uint32_t n_len   = w->nt_cols[nt];
        uint32_t acc_b   = nt & 1u;
        uint32_t aux_b   = 2u + acc_b;
        int      reuse   = (nt >= 2u);
        int      release = (nt + 2u < w->n_tiles);

        uint32_t max_k_wgt = ws->max_blocks_bank / (n_len / 4u);
        uint32_t max_k     = act_resident ? max_k_wgt : (max_k_wgt < max_k_act ? max_k_wgt : max_k_act);
        uint32_t k_passes  = (w->k_blocks + max_k - 1u) / max_k;

        /* 1. K 维流式加载与累加 */
        for (uint32_t pass = 0u; pass < k_passes; pass++) {
            uint32_t kt       = pass * max_k;
            uint32_t k_chunk  = (w->k_blocks - kt < max_k) ? (w->k_blocks - kt) : max_k;
            uint32_t wb       = wgt_step & 1u;
            uint32_t ab       = act_resident ? (input == Q1_V4_IN_ACT1) : wb;
            uint32_t act_base = act_resident ? kt : 0u;
            uint32_t wait_c   = (wgt_step >= 2u) ? lc : 0u;

            if (!act_resident) {
                uint32_t x_addr   = call->in_act_phy + kt * as->block128_bytes;
                uint32_t x_stride = (m_hw > 1u) ? call->in_act_stride : 0u;
                q1_v4_cmd_load_act(cb, wait_c, 0u, as, ab, 0u, x_addr, x_stride, m_hw, k_chunk);
                wait_c = 0u;
            }

            uint32_t data_words = k_chunk * ws->words_per_k128 * n_len;
            uint32_t data_off   = (ws->load_sub_fmt == Q1_V4_WGT_SUB_TQ1_PACKED)
                                ? (kt * ws->words_per_k128 * n_len * 13u)
                                : (kt * ws->words_per_k128 * n_len * 16u);
            uint32_t sc_beats   = k_chunk * ws->scales_per_k128 * (n_len / 8u);
            uint32_t sc_off     = kt * ws->scales_per_k128 * (n_len / 8u) * 16u;

            q1_v4_cmd_load_wgt_data(cb, wait_c, 0u, ws, wb, 0u,
                                    w->nt_data_addrs[nt] + data_off, 0u, 1u, data_words);
            q1_v4_cmd_load_wgt_scale(cb, 0u, lc, wb, 0u,
                                     w->nt_scale_addrs[nt] + sc_off, 0u, 1u, sc_beats);

            uint32_t pop_c  = cl | ((pass == 0u && reuse) ? cv : 0u);
            uint32_t push_c = ((wgt_step + 2u < total_wgt_steps) ? cl : 0u) |
                              ((pass + 1u == k_passes) ? cv : 0u);

            Q1_V4GemmGeom geom;
            memset(&geom, 0, sizeof geom);
            geom.act_bank   = ab;
            geom.wgt_bank   = wb;
            geom.acc_bank   = acc_b;
            geom.decode_1d  = decode ? 1u : 0u;
            geom.accum      = (pass > 0u) ? 1u : 0u;
            geom.m          = m_hw;
            geom.n          = n_len;
            geom.k          = k_chunk;
            geom.k_stride   = 1u;
            geom.row_stride = act_resident ? w->k_blocks : k_chunk;
            geom.act_base   = act_base;
            q1_v4_cmd_gemm(cb, pop_c, push_c, ws, as, &geom);

            wgt_step++;
        }

        /* 2. 可选装载残差/门控辅助矩阵到 VSP Bank 2/3 */
        if (need_aux) {
            uint32_t a_addr   = call->aux_bf16_phy + n_off * 2u;
            uint32_t a_stride = (m_hw > 1u) ? call->aux_bf16_stride : 0u;
            q1_v4_cmd_load_vsp(cb, reuse ? (to_ddr ? ls : lv) : 0u, lv,
                               aux_b, 0u, a_addr, a_stride, m_hw, n_len / 8u);
        }

        /* 3. VPU 读出 Acc -> [后处理/融合] -> VSP Bank 0/1 */
        /* Q8→DDR 复用已消费的 aux Bank，须等 STORE 而非 MUL 退休后才可重载。 */
        uint32_t wait_store = reuse && output == Q1_V4_OUT_BF16 ? vs : 0;
        uint32_t write_done = output == Q1_V4_OUT_BF16 ? vs : 0;
        uint32_t aux_done = need_aux && release && !to_ddr ? vl : 0;
        if (decode) {
            if (prev_cfg_n != n_len) {
                Q1_V4VpuCfg cfg;
                memset(&cfg, 0, sizeof cfg);
                cfg.inner_step[0]   = 1u;
                cfg.inner_step[1]   = 1u;
                cfg.inner_step[2]   = 1u;
                cfg.outer_stride[0] = n_len / 8u;
                cfg.outer_stride[1] = n_len / 8u;
                cfg.outer_stride[2] = n_len / 8u;
                q1_v4_cmd_vpu_cfg(cb, 0u, 0u, NULL, &cfg);
                prev_cfg_n = n_len;
            }
            Q1_V4VpuExec ex;
            memset(&ex, 0, sizeof ex);
            ex.pc            = is_pwl ? V4_LIN_PC_PWL
                             : (call->post_op == Q1_V4_POST_ADD) ? V4_LIN_PC_ADD
                             : (call->post_op == Q1_V4_POST_MUL) ? V4_LIN_PC_MUL
                             : V4_LIN_PC_COPY;
            ex.inner_m1      = (n_len / 8u) - 1u;
            if (ex.pc == V4_LIN_PC_COPY && n_len % 16 == 0) {
                ex.pc = Q1_V4_PC_COPY2;
                ex.inner_m1 = n_len / 16 - 1;
            }
            ex.agu[0].target = Q1_V4_AGU_ACC0 + acc_b;
            ex.agu[1].target = Q1_V4_AGU_VSP0 + aux_b;
            ex.agu[2].target = Q1_V4_AGU_VSP0 + acc_b;

            uint32_t pop_v  = vc | (need_aux ? vl : 0u) | wait_store;
            uint32_t push_v = write_done | (release ? vc : 0u) | aux_done;
            q1_v4_cmd_vpu_exec(cb, pop_v, push_v, &ex);
        } else if (!need_aux) {
            if (prev_cfg_n != n_len) {
                Q1_V4VpuCfg cfg;
                memset(&cfg, 0, sizeof cfg);
                cfg.dual_row        = 1u;
                cfg.inner_step[0]   = 2u;
                cfg.inner_step[2]   = 1u;
                cfg.outer_stride[0] = n_len / 4u;
                cfg.outer_stride[2] = n_len / 4u;
                cfg.row1_stride     = n_len / 8u;
                q1_v4_cmd_vpu_cfg(cb, 0u, 0u, NULL, &cfg);
                prev_cfg_n = n_len;
            }
            Q1_V4VpuExec ex;
            memset(&ex, 0, sizeof ex);
            ex.pc            = is_pwl ? V4_LIN_PC_PWL : Q1_V4_PC_COPY2;
            ex.outer_m1      = (m_hw / 2u) - 1u;
            ex.inner_m1      = n_len / (is_pwl ? 4u : 8u) - 1u;
            ex.agu[0].target = Q1_V4_AGU_ACC0 + acc_b;
            ex.agu[2].target = Q1_V4_AGU_VSP0 + acc_b;

            uint32_t pop_v  = vc | (reuse ? vs : 0u);
            uint32_t push_v = vs | (release ? vc : 0u);
            q1_v4_cmd_vpu_exec(cb, pop_v, push_v, &ex);
        } else {
            /* Prefill 二元融合：Pass1(dual_row=1 Acc->VSP 解交错) + Pass2(dual_row=0 VSP op aux -> VSP) */
            Q1_V4VpuCfg cfg1;
            memset(&cfg1, 0, sizeof cfg1);
            cfg1.dual_row        = 1u;
            cfg1.inner_step[0]   = 2u;
            cfg1.inner_step[2]   = 1u;
            cfg1.outer_stride[0] = n_len / 4u;
            cfg1.outer_stride[2] = n_len / 4u;
            cfg1.row1_stride     = n_len / 8u;
            q1_v4_cmd_vpu_cfg(cb, 0u, 0u, NULL, &cfg1);

            Q1_V4VpuExec ex1;
            memset(&ex1, 0, sizeof ex1);
            ex1.pc            = Q1_V4_PC_COPY2;
            ex1.outer_m1      = (m_hw / 2u) - 1u;
            ex1.inner_m1      = (n_len / 8u) - 1u;
            ex1.agu[0].target = Q1_V4_AGU_ACC0 + acc_b;
            ex1.agu[2].target = Q1_V4_AGU_VSP0 + acc_b;
            q1_v4_cmd_vpu_exec(cb, vc | wait_store, release ? vc : 0u, &ex1);

            Q1_V4VpuCfg cfg2;
            memset(&cfg2, 0, sizeof cfg2);
            cfg2.dual_row        = 0u;
            cfg2.inner_step[0]   = 1u;
            cfg2.inner_step[1]   = 1u;
            cfg2.inner_step[2]   = 1u;
            cfg2.outer_stride[0] = n_len / 8u;
            cfg2.outer_stride[1] = n_len / 8u;
            cfg2.outer_stride[2] = n_len / 8u;
            q1_v4_cmd_vpu_cfg(cb, 0u, 0u, NULL, &cfg2);

            Q1_V4VpuExec ex2;
            memset(&ex2, 0, sizeof ex2);
            ex2.pc            = (call->post_op == Q1_V4_POST_ADD) ? V4_LIN_PC_ADD : V4_LIN_PC_MUL;
            ex2.outer_m1      = m_hw - 1u;
            ex2.inner_m1      = (n_len / 8u) - 1u;
            ex2.agu[0].target = Q1_V4_AGU_VSP0 + acc_b;
            ex2.agu[1].target = Q1_V4_AGU_VSP0 + aux_b;
            ex2.agu[2].target = Q1_V4_AGU_VSP0 + acc_b;
            q1_v4_cmd_vpu_exec(cb, vl, write_done | aux_done, &ex2);

            prev_cfg_n = 0u;
        }

        /* 4. Store 仅写回有效 rows 行 */
        if (to_act || to_ddr) {
            q1_v4_emit_quant_g128(cb, 0, to_ddr ? vs : 0, acc_b, m_hw,
                                   to_act ? Q1_V4_AGU_ACT : aux_b, 1,
                                   to_act ? nt * 8 : 0, to_act ? w->n / 16 : 9);
            if (to_ddr)
                q1_v4_cmd_store(cb, sv, release ? sl : 0, aux_b, 0,
                                call->out_bf16_phy + nt * 144, call->out_bf16_stride, rows, 144);
            prev_cfg_n = 0;
            continue;
        }
        uint32_t y_addr   = call->out_bf16_phy + n_off * 2u;
        uint32_t y_stride = (rows > 1u) ? call->out_bf16_stride : 0u;
        q1_v4_cmd_store(cb, sv, release ? sv : 0u, acc_b, 0u,
                        y_addr, y_stride, rows, n_len * 2u);
    }

    return q1_v4_cmd_status(cb);
}

/* ---------------- 预编译 Plan 与统一执行 ---------------- */

Q1_Status q1_v4_linear_compile(Q1_V4LinearCtx* ctx, const Q1_V4LinearWeight* w,
                               const Q1_V4LinearCall* call, Q1_V4LinearPlan* out_plan) {
    if (!ctx || !w || !call || !out_plan)
        return Q1_EINVAL;
    memset(out_plan, 0, sizeof *out_plan);
    if (w->is_cpu_fallback)
        return Q1_OK;

    Q1_V4CmdBuf cb;
    q1_v4_cmd_init(&cb);
    Q1_Status st = q1_v4_linear_emit(ctx, w, call, &cb, Q1_V4_IN_DDR, Q1_V4_OUT_BF16);
    q1_v4_cmd_finish(&cb);
    if (st == Q1_OK)
        st = q1_v4_linear_plan_from_cmd(ctx, &cb, 1, (uint64_t)call->rows * w->n * w->k, out_plan);
    q1_v4_cmd_free(&cb);
    return st;
}

Q1_Status q1_v4_linear_plan_from_cmd(Q1_V4LinearCtx* ctx, const Q1_V4CmdBuf* cb, uint32_t ops, uint64_t macs,
                                     Q1_V4LinearPlan* plan) {
    if (!ctx || !cb || !plan)
        return Q1_EINVAL;
    if (cb->err != Q1_OK)
        return cb->err;
    size_t bytes = q1_v4_cmd_bytes(cb);
    Q1_DrvMem mem;
    Q1_Status st = ctx->dops->mem_alloc(ctx->drv, bytes, &mem);
    if (st != Q1_OK)
        return st;
    memcpy(ctx->dops->mem_ptr(mem), cb->insns, bytes);
    st = ctx->dops->mem_sync(mem, 0, bytes, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK) {
        ctx->dops->mem_free(mem);
        return st;
    }
    *plan =
        (Q1_V4LinearPlan){.valid = 1, .insn_mem = mem, .insn_count = cb->count, .op_count = ops, .logical_macs = macs};
    return Q1_OK;
}

void q1_v4_linear_plan_free(Q1_V4LinearCtx* ctx, Q1_V4LinearPlan* plan) {
    if (!plan)
        return;
    if (ctx && ctx->dops && plan->insn_mem)
        ctx->dops->mem_free(plan->insn_mem);
    memset(plan, 0, sizeof *plan);
}

static Q1_Status run_hw_eager_slice(Q1_V4LinearCtx* ctx, const Q1_V4LinearWeight* w,
                                    const Q1_V4LinearCall* call,
                                    int count_op, Q1_Perf* perf) {
    Q1_V4CmdBuf cb;
    q1_v4_cmd_init(&cb);
    Q1_Status st = q1_v4_linear_emit(ctx, w, call, &cb, Q1_V4_IN_DDR, Q1_V4_OUT_BF16);
    q1_v4_cmd_finish(&cb);
    if (st == Q1_OK)
        st = q1_v4_linear_submit_cmd(ctx, &cb, count_op, (uint64_t)call->rows * w->n * w->k, perf);
    q1_v4_cmd_free(&cb);
    return st;
}

Q1_Status q1_v4_linear_reserve_cmd(Q1_V4LinearCtx* ctx, size_t bytes) {
    if (!ctx || !ctx->dops || !bytes)
        return Q1_EINVAL;
    if (bytes <= ctx->eager_insn_cap)
        return Q1_OK;
    if (bytes > UINT32_MAX - 4095u)
        return Q1_ENOMEM;
    size_t alloc_sz = Q1_ALIGN_UP(bytes, 4096u);
    Q1_DrvMem mem;
    Q1_Status st = ctx->dops->mem_alloc(ctx->drv, alloc_sz, &mem);
    if (st != Q1_OK)
        return st;
    if (ctx->eager_insn_mem)
        ctx->dops->mem_free(ctx->eager_insn_mem);
    ctx->eager_insn_mem = mem;
    ctx->eager_insn_cap = alloc_sz;
    return Q1_OK;
}

Q1_Status q1_v4_linear_submit_cmd(Q1_V4LinearCtx* ctx, const Q1_V4CmdBuf* cb, uint32_t ops, uint64_t macs,
                                  Q1_Perf* perf) {
    if (!ctx || !cb)
        return Q1_EINVAL;
    if (cb->err != Q1_OK)
        return cb->err;
    size_t bytes = q1_v4_cmd_bytes(cb);
    Q1_Status st = q1_v4_linear_reserve_cmd(ctx, bytes);
    if (st != Q1_OK)
        return st;
    memcpy(ctx->dops->mem_ptr(ctx->eager_insn_mem), cb->insns, bytes);
    st = ctx->dops->mem_sync(ctx->eager_insn_mem, 0u, bytes, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK)
        return st;

    st = ctx->dops->submit(ctx->drv, ctx->eager_insn_mem, 0u, cb->count, NULL);
    if (st != Q1_OK)
        return st;

    if (perf) {
        perf->submit_calls += 1u;
        perf->hw_insns += cb->count;
        perf->matmul_ops += ops;
        perf->logical_macs += macs;
    }
    return Q1_OK;
}

static Q1_Status run_cpu_fallback(Q1_V4LinearCtx* ctx, const Q1_V4LinearWeight* w,
                                  const Q1_V4LinearCall* call, Q1_Perf* perf) {
    Q1_SoftPostOp post;
    memset(&post, 0, sizeof post);
    post.bias       = w->bias;
    post.act_quant  = Q1_ACT_QUANT_AUTO;
    post.quant_mode = Q1_SOFT_QMODE_V4_BF16;

    if (call->post_op == Q1_V4_POST_SILU) {
        post.act = Q1_SOFT_ACT_SILU;
    } else if (call->post_op == Q1_V4_POST_GELU) {
        post.act = Q1_SOFT_ACT_GELU;
    } else if (call->post_op == Q1_V4_POST_ADD) {
        post.fuse       = Q1_SOFT_FUSE_ADD;
        post.aux        = call->aux_cpu;
        post.aux_stride = call->aux_cpu_stride;
    } else if (call->post_op == Q1_V4_POST_MUL) {
        post.fuse       = Q1_SOFT_FUSE_MUL;
        post.aux        = call->aux_cpu;
        post.aux_stride = call->aux_cpu_stride;
    }

    Q1_Status st = Q1_SoftLinear(&ctx->soft_scratch, &w->soft_w,
                                 call->in_cpu, call->in_dt, call->in_cpu_stride,
                                 call->out_cpu, call->out_dt, call->out_cpu_stride,
                                 call->rows, &post, NULL);
    if (st != Q1_OK)
        return st;

    if (perf) {
        perf->matmul_ops   += 1u;
        perf->logical_macs += (uint64_t)call->rows * w->n * w->k;
    }
    return Q1_OK;
}

Q1_Status q1_v4_linear_run(Q1_V4LinearCtx* ctx, const Q1_V4LinearWeight* w,
                           const Q1_V4LinearPlan* plan, const Q1_V4LinearCall* call,
                           Q1_Perf* perf) {
    if (!ctx || !w || !call || call->rows == 0u)
        return Q1_EINVAL;

    if (w->is_cpu_fallback)
        return run_cpu_fallback(ctx, w, call, perf);

    if (!ctx->hw_resident_ready) {
        Q1_Status st = q1_v4_linear_ensure_hw_ready(ctx);
        if (st != Q1_OK)
            return st;
    }

    if (plan && plan->valid) {
        Q1_Status st = ctx->dops->submit(ctx->drv, plan->insn_mem, 0u, plan->insn_count, NULL);
        if (st != Q1_OK)
            return st;
        if (perf) {
            perf->submit_calls += 1u;
            perf->hw_insns     += plan->insn_count;
            perf->matmul_ops   += plan->op_count;
            perf->logical_macs += plan->logical_macs;
        }
        return Q1_OK;
    }

    uint32_t m_max = q1_v4_linear_max_hw_rows(w->k);
    if (call->rows <= m_max)
        return run_hw_eager_slice(ctx, w, call, 1, perf);

    /* 大 batch（如 MAE / DiT）：自动按片上 M 上限切分并连续发射 */
    uint32_t done = 0u;
    while (done < call->rows) {
        uint32_t rem = call->rows - done;
        uint32_t cur = rem < m_max ? rem : m_max;
        Q1_V4LinearCall sub = *call;
        sub.rows          = cur;
        sub.in_act_phy   += done * call->in_act_stride;
        sub.out_bf16_phy += done * call->out_bf16_stride;
        if (call->post_op == Q1_V4_POST_ADD || call->post_op == Q1_V4_POST_MUL)
            sub.aux_bf16_phy += done * call->aux_bf16_stride;
        Q1_Status st = run_hw_eager_slice(ctx, w, &sub, done == 0u, perf);
        if (st != Q1_OK)
            return st;
        done += cur;
    }
    return Q1_OK;
}
