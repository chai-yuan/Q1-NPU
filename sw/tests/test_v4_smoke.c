/*
 * test_v4_smoke.c —— Q1-NPU hw/v4 早期软件端到端功能冒烟测试（直接基于 Q1_Driver + q1-isa-v4.h）。
 *
 * 覆盖范围：
 *   1. 设备探测 (Q1_HW_ID_V4)、16B 对齐信息与 13 项硬件性能计数器；
 *   2. LOAD(VSP) -> STORE 2D stride 与非 16B 行尾 WSTRB 掩码保护；
 *   3. Prefill 2D GEMM + VPU(dual_row=1) 写回：覆盖全部 5 种权重格式
 *      (W_Q1 G128/Act G128 & G64, W_TQ1 G128/INT8, W_W2 G64, W_4B G32 Q4_0 & MXFP4,
 *       W_I8 W8 FP16 & A8/KV8 BF16) 以及跨指令 accum=0 -> accum=1；
 *   4. Decode 1D GEMM (M=1) + VPU(dual_row=0) 读回；
 *   5. VPU 微核：VPWL (SiLU)、RMSNorm (VRED_SUM + SRSQRT)、
 *      Softmax (VRED_MAX + VEXP2_PREP + VLDEXP + SRECIP)、以及片上 VQUANT_ST -> Act (G64) 接下游 GEMM；
 *   6. VPU 查表、向量算术、操作数标志、Q8 单双行拼包与 scale 头精确检查；
 *   7. 异常检测 (REG_ERR_CODE 0x1C) 与 DRAIN 自动恢复后继续正常提交。
 */

#include "v4_test.h"

#include <inttypes.h>
#include <math.h>

#define CHECK_CLOSE(got, exp, tol, tag)                                               \
    do {                                                                              \
        float _g = (got), _e = (exp), _t = (tol);                                     \
        if (isnan(_g) || fabsf(_g - _e) > _t) {                                       \
            fprintf(stderr, "FAIL [%s:%d] %s: got=%g expected=%g (tol=%g)\n",         \
                    __FILE__, __LINE__, (tag), (double)_g, (double)_e, (double)_t);   \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

/* ---------------- 测试 1：LOAD(VSP) -> STORE 2D stride 与尾字节 WSTRB ---------------- */

static void test_vsp_load_store_loopback(Q1_Driver drv, Q1_DrvMem cmd_mem) {
    const uint32_t rows = 4u;
    const uint32_t stride = 48u;     /* 16B 对齐（3 拍） */
    const uint32_t valid_bytes = 22u;/* 非 16B 整数倍，验证行尾 WSTRB=0 */
    const uint32_t load_beats = 2u;  /* ceil(22/16) = 2 拍 = 32 B */
    const size_t buf_bytes = (size_t)rows * stride;

    Q1_DrvMem src_mem = NULL, dst_mem = NULL;
    CHECK(Q1_DrvMemAlloc(drv, buf_bytes, &src_mem) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, buf_bytes, &dst_mem) == Q1_OK);

    uint8_t* src = (uint8_t*)Q1_DrvMemPtr(src_mem);
    uint8_t* dst = (uint8_t*)Q1_DrvMemPtr(dst_mem);
    for (uint32_t r = 0u; r < rows; r++) {
        for (uint32_t b = 0u; b < stride; b++)
            src[r * stride + b] = (uint8_t)((r * 37u + b * 7u + 13u) & 0xFFu);
    }
    memset(dst, 0xA5, buf_bytes);
    CHECK(Q1_DrvMemSync(src_mem, 0u, buf_bytes, Q1_SYNC_TO_DEVICE) == Q1_OK);
    CHECK(Q1_DrvMemSync(dst_mem, 0u, buf_bytes, Q1_SYNC_TO_DEVICE) == Q1_OK);

    CmdStream cs;
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_load(
        0u, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_STORE),
        Q1_V4_LD_VSP, 0u, 0u, 0u,
        (uint32_t)Q1_DrvMemPhyAddr(src_mem), stride, rows, load_beats));
    cs_push(&cs, q1_v4_insn_store(
        Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_LOAD), 0u,
        0u, 0u,
        (uint32_t)Q1_DrvMemPhyAddr(dst_mem), stride, rows, valid_bytes));
    cs_push(&cs, q1_v4_insn_finish());

    uint64_t cycles = 0u;
    CHECK(cs_submit(drv, cmd_mem, &cs, &cycles) == Q1_OK);
    CHECK(cycles > 0u);
    CHECK(Q1_DrvMemSync(dst_mem, 0u, buf_bytes, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    for (uint32_t r = 0u; r < rows; r++) {
        for (uint32_t b = 0u; b < valid_bytes; b++)
            CHECK(dst[r * stride + b] == src[r * stride + b]);
        for (uint32_t b = valid_bytes; b < stride; b++)
            CHECK(dst[r * stride + b] == 0xA5u);
    }

    Q1_DrvMemFree(dst_mem);
    Q1_DrvMemFree(src_mem);
    printf("PASS [1] VSP LOAD -> STORE 2D stride & tail WSTRB (%" PRIu64 " cycles)\n", cycles);
}

/* ---------------- 测试 2：Prefill 2D GEMM（5 种权重格式，完整分组矩阵见 perf） ---------------- */

typedef struct {
    const char* name;
    uint32_t    w_fmt;
    uint32_t    w_grp;
    uint32_t    scale_bf16;
    uint32_t    act_fmt;
    uint32_t    m;
    uint32_t    n;
    uint32_t    k_blocks;
    int         use_codebook;
    int8_t      cb_vals[16];
    uint32_t    cb_count;
    uint32_t    cb_passes;
    int32_t     cb_exp_bias;
    int         split_accum_k; /* K=2 时拆为两次 OP_GEMM 测 accum=0 -> accum=1 */
    int         tq1_packed;    /* W_TQ1 使用 LD_WGT fmt=2 (13B/K64) 紧凑加载 */
} GemmTestCase;

static float decode_w_scale(uint16_t raw, uint32_t scale_bf16) {
    return scale_bf16 ? q1_bf16_to_f32(raw) : q1_fp16_to_f32(raw);
}

static uint16_t encode_w_scale(float v, uint32_t scale_bf16) {
    return scale_bf16 ? q1_f32_to_bf16(v) : q1_f32_to_fp16(v);
}

static void run_prefill_gemm_case(Q1_Driver drv, Q1_DrvMem cmd_mem, const GemmTestCase* tc) {
    const uint32_t M = tc->m;
    const uint32_t N = tc->n;
    const uint32_t K = tc->k_blocks;
    CHECK((M % 2u) == 0u && (N % 8u) == 0u && K >= 1u);

    const uint32_t nc        = N / 4u;
    const uint32_t w128      = fmt_words128(tc->w_fmt);
    const uint32_t s128      = grp_scales128(tc->w_grp);
    const uint32_t w_beats   = K * w128 * nc * 4u;
    const uint32_t w_load_beats = tc->tq1_packed ? q1_v4_tq1_packed_beats(w_beats) : w_beats;
    const uint32_t ws_beats  = K * s128 * (nc / 2u); /* N 为 8 的倍数 => 每组 nc/2 个 16B 拍 */
    const size_t act_blk_sz  = (tc->act_fmt == Q1_V4_ACT_FMT_INT8) ? 128u : 144u;
    const size_t act_bytes   = (size_t)M * K * act_blk_sz;
    const size_t wdata_bytes = (size_t)w_load_beats * 16u;
    const size_t wsc_bytes   = (size_t)ws_beats * 16u;
    const size_t out_stride  = (size_t)N * 2u; /* N 为 8 的倍数 => 16B 对齐 */
    const size_t out_bytes   = (size_t)M * out_stride;

    Q1_DrvMem act_mem = NULL, wdata_mem = NULL, wsc_mem = NULL, out_mem = NULL;
    CHECK(Q1_DrvMemAlloc(drv, act_bytes,   &act_mem)   == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, wdata_bytes, &wdata_mem) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, wsc_bytes,   &wsc_mem)   == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, out_bytes,   &out_mem)   == Q1_OK);

    uint8_t* act_buf   = (uint8_t*)Q1_DrvMemPtr(act_mem);
    uint8_t* wdata_buf = (uint8_t*)Q1_DrvMemPtr(wdata_mem);
    uint8_t* wsc_buf   = (uint8_t*)Q1_DrvMemPtr(wsc_mem);
    uint8_t* out_buf   = (uint8_t*)Q1_DrvMemPtr(out_mem);
    memset(wdata_buf, 0, wdata_bytes);
    memset(wsc_buf,   0, wsc_bytes);
    memset(out_buf,   0, out_bytes);

    /* 保存解量化后的 float A[M][K*128] 与 W[N][K*128] 计算精确参考值 */
    const uint32_t K_dim = K * 128u;
    float* ref_a = calloc((size_t)M * K_dim, sizeof(float));
    float* ref_w = calloc((size_t)N * K_dim, sizeof(float));
    CHECK(ref_a != NULL && ref_w != NULL);

    /* 生成确定性 Act */
    for (uint32_t m = 0u; m < M; m++) {
        for (uint32_t kb = 0u; kb < K; kb++) {
            int8_t qs[128];
            for (uint32_t i = 0u; i < 128u; i++) {
                int v = (int)(((m * 11u + kb * 19u + i * 5u) % 15u)) - 7; /* [-7, +7] */
                qs[i] = (int8_t)v;
            }
            float s0_f = 0.25f * (float)(1u + ((m + kb) % 3u));
            float s1_f = 0.50f * (float)(1u + ((m + kb + 1u) % 3u));
            uint16_t s0_b = q1_f32_to_bf16(s0_f);
            uint16_t s1_b = q1_f32_to_bf16(s1_f);
            put_act_block(act_buf, tc->act_fmt, K, m, kb, s0_b, s1_b, qs);

            float eff_s0 = (tc->act_fmt == Q1_V4_ACT_FMT_INT8) ? 1.0f : q1_bf16_to_f32(s0_b);
            float eff_s1 = (tc->act_fmt == Q1_V4_ACT_FMT_Q8_G64) ? q1_bf16_to_f32(s1_b) : eff_s0;
            for (uint32_t i = 0u; i < 128u; i++)
                ref_a[(size_t)m * K_dim + kb * 128u + i] =
                    (float)qs[i] * ((i < 64u) ? eff_s0 : eff_s1);
        }
    }

    /* 生成确定性 Weight Data + Weight Scale */
    const uint32_t grp_len = 128u / s128;
    for (uint32_t kb = 0u; kb < K; kb++) {
        for (uint32_t n = 0u; n < N; n++) {
            float ws_vals[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t g = 0u; g < s128; g++) {
                float sv = s128 == 4u ? g32_scale(n, kb, g)
                                      : 0.125f * (float)(1u + ((n + kb * 3u + g * 2u) % 4u));
                if (tc->w_fmt == Q1_V4_W_I8)
                    sv *= 0.125f;
                uint16_t s_raw = encode_w_scale(sv, tc->scale_bf16);
                put_wgt_scale(wsc_buf, N, kb * s128 + g, n, s_raw);
                ws_vals[g] = decode_w_scale(s_raw, tc->scale_bf16);
            }

            uint8_t col_bytes[128];
            uint8_t tq1_trits[128];
            memset(col_bytes, 0, sizeof col_bytes);
            memset(tq1_trits, 0, sizeof tq1_trits);
            for (uint32_t i = 0u; i < 128u; i++) {
                uint32_t g = i / grp_len;
                float w_val = 0.0f;
                uint32_t seed = (n * 17u + kb * 29u + i * 13u + 3u);

                if (tc->w_fmt == Q1_V4_W_Q1) {
                    uint32_t bit = seed & 1u;
                    if (bit)
                        col_bytes[i >> 3] |= (uint8_t)(1u << (i & 7u));
                    w_val = bit ? 1.0f : -1.0f;
                } else if (tc->w_fmt == Q1_V4_W_TQ1) {
                    uint32_t t = seed % 3u; /* 0->0, 1->+1(01), 2->-1(10) */
                    col_bytes[i >> 2] |= (uint8_t)(t << ((i & 3u) * 2u));
                    tq1_trits[i] = (uint8_t)t;
                    w_val = (t == 1u) ? 1.0f : (t == 2u) ? -1.0f : 0.0f;
                } else if (tc->w_fmt == Q1_V4_W_W2) {
                    uint32_t idx = seed & 3u;
                    col_bytes[i >> 2] |= (uint8_t)(idx << ((i & 3u) * 2u));
                    w_val = ldexpf((float)tc->cb_vals[idx], tc->cb_exp_bias);
                } else if (tc->w_fmt == Q1_V4_W_4B) {
                    uint32_t idx = (seed + i / 32u) & 0xFu; /* 区分四个 K32 码字 */
                    col_bytes[i >> 1] |= (uint8_t)(idx << ((i & 1u) * 4u));
                    w_val = ldexpf((float)tc->cb_vals[idx], tc->cb_exp_bias);
                } else if (tc->w_fmt == Q1_V4_W_I8) {
                    /* 刻意覆盖极端边界 -128 与 +127 */
                    int8_t iv;
                    if (i == 0u)      iv = -128;
                    else if (i == 1u) iv = 127;
                    else              iv = (int8_t)((int)(seed % 255u) - 127);
                    col_bytes[i] = (uint8_t)iv;
                    w_val = (float)iv;
                }
                ref_w[(size_t)n * K_dim + kb * 128u + i] = w_val * ws_vals[g];
            }

            if (tc->tq1_packed) {
                for (uint32_t w = 0u; w < 2u; w++) {
                    uint8_t word13[13];
                    q1_v4_pack_tq1_k64(tq1_trits + w * 64u, word13);
                    put_wgt_tq1_packed_word(wdata_buf, N, kb * 2u + w, n, word13);
                }
            } else {
                for (uint32_t w = 0u; w < w128; w++)
                    put_wgt_data_word(wdata_buf, N, kb * w128 + w, n, col_bytes + w * 16u);
            }
        }
    }

    CHECK(Q1_DrvMemSync(act_mem,   0u, act_bytes,   Q1_SYNC_TO_DEVICE) == Q1_OK);
    CHECK(Q1_DrvMemSync(wdata_mem, 0u, wdata_bytes, Q1_SYNC_TO_DEVICE) == Q1_OK);
    CHECK(Q1_DrvMemSync(wsc_mem,   0u, wsc_bytes,   Q1_SYNC_TO_DEVICE) == Q1_OK);
    CHECK(Q1_DrvMemSync(out_mem,   0u, out_bytes,   Q1_SYNC_TO_DEVICE) == Q1_OK);

    /* 构建指令流：LOAD(Act, WgtData, WgtScale) -> [SET_CODEBOOK] -> GEMM -> VPU(Acc->VSP) -> STORE */
    CmdStream cs;
    cs_init(&cs);

    cs_push(&cs, q1_v4_insn_load(
        0u, 0u, Q1_V4_LD_ACT, 0u, tc->act_fmt, 0u,
        (uint32_t)Q1_DrvMemPhyAddr(act_mem), 0u, M, K));
    cs_push(&cs, q1_v4_insn_load(
        0u, 0u, Q1_V4_LD_WGT, 0u,
        tc->tq1_packed ? Q1_V4_WGT_SUB_TQ1_PACKED : Q1_V4_WGT_SUB_DATA, 0u,
        (uint32_t)Q1_DrvMemPhyAddr(wdata_mem), 0u, 1u, w_beats));
    cs_push(&cs, q1_v4_insn_load(
        0u, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_COMP),
        Q1_V4_LD_WGT, 0u, Q1_V4_WGT_SUB_SCALE, 0u,
        (uint32_t)Q1_DrvMemPhyAddr(wsc_mem), 0u, 1u, ws_beats));

    uint32_t comp_pop = Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_LOAD);
    if (tc->use_codebook) {
        cs_push(&cs, q1_v4_codebook_radix3_from_ints(
            0u, 0u, tc->cb_vals, tc->cb_count, tc->cb_passes, tc->cb_exp_bias));
    }

    Q1_V4GemmParams gp;
    memset(&gp, 0, sizeof gp);
    gp.act_bank       = 0u;
    gp.wgt_bank       = 0u;
    gp.acc_bank       = 0u;
    gp.fmt            = tc->w_fmt;
    gp.act_g64        = (tc->act_fmt == Q1_V4_ACT_FMT_Q8_G64) ? 1u : 0u;
    gp.decode_1d      = 0u;
    gp.accum          = 0u;
    gp.scale_bf16     = tc->scale_bf16;
    gp.acc_base       = 0u;
    gp.w_grp          = tc->w_grp;
    gp.m              = M;
    gp.n              = N;
    gp.k              = K;
    gp.k_stride       = 1u;
    gp.row_stride     = K;
    gp.act_base       = 0u;
    gp.wgt_base       = 0u;
    gp.wgt_scale_base = 0u;

    if (tc->split_accum_k && K == 2u) {
        gp.k = 1u;
        gp.accum = 0u;
        cs_push(&cs, q1_v4_insn_gemm(comp_pop, 0u, &gp));
        gp.accum          = 1u;
        gp.act_base       = 1u;
        gp.wgt_base       = w128 * nc;
        gp.wgt_scale_base = s128 * nc;
        cs_push(&cs, q1_v4_insn_gemm(0u, Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_VPU), &gp));
    } else {
        cs_push(&cs, q1_v4_insn_gemm(comp_pop, Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_VPU), &gp));
    }

    /* VPU 双行读 Acc -> 写 VSP0 (行主序 BF16) */
    const uint16_t vpu_prog[] = {
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_vst(0u, 2u, 0u, 1u),
        q1_v4_uop_loop(0u, 0u, 0u),
        q1_v4_uop_loop(1u, 0u, 0u),
        q1_v4_uop_halt()
    };
    cs_push_vpu_prog(&cs, 0u, 0u, 0u, vpu_prog, 5u);

    Q1_V4VpuCfg vcfg;
    memset(&vcfg, 0, sizeof vcfg);
    vcfg.dual_row        = 1u;
    vcfg.outer_stride[0] = nc;
    vcfg.outer_stride[2] = 2u * (N / 8u);
    vcfg.inner_step[0]   = 2u;
    vcfg.inner_step[2]   = 1u;
    vcfg.row1_stride     = N / 8u;
    cs_push(&cs, q1_v4_insn_vpu_cfg(0u, 0u, &vcfg));

    Q1_V4VpuExec vexec;
    memset(&vexec, 0, sizeof vexec);
    vexec.pc            = 0u;
    vexec.outer_m1      = (M / 2u) - 1u;
    vexec.inner_m1      = nc - 1u;
    vexec.agu[0].target = Q1_V4_AGU_ACC0;
    vexec.agu[0].base   = 0u;
    vexec.agu[2].target = Q1_V4_AGU_VSP0;
    vexec.agu[2].base   = 0u;
    cs_push(&cs, q1_v4_insn_vpu_exec(
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_COMP),
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_STORE), &vexec));

    cs_push(&cs, q1_v4_insn_store(
        Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_VPU), 0u,
        0u, 0u, (uint32_t)Q1_DrvMemPhyAddr(out_mem), (uint32_t)out_stride, M, (uint32_t)out_stride));
    cs_push(&cs, q1_v4_insn_finish());

    uint64_t cycles = 0u;
    Q1_Status st = cs_submit(drv, cmd_mem, &cs, &cycles);
    if (st != Q1_OK) {
        fprintf(stderr, "GEMM case '%s' failed: status=%d hw_err=0x%x\n",
                tc->name, (int)st, Q1_DrvLastError(drv));
        exit(1);
    }
    CHECK(Q1_DrvMemSync(out_mem, 0u, out_bytes, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    for (uint32_t m = 0u; m < M; m++) {
        const uint16_t* yrow = (const uint16_t*)(out_buf + m * out_stride);
        for (uint32_t n = 0u; n < N; n++) {
            float ref = 0.0f;
            for (uint32_t i = 0u; i < K_dim; i++)
                ref += ref_a[(size_t)m * K_dim + i] * ref_w[(size_t)n * K_dim + i];
            float got = q1_bf16_to_f32(yrow[n]);
            /* BF16 输出约 1% 相对精度（7-bit 尾数 RTZ）+ uFP24 累加误差 */
            float tol = fabsf(ref) * 0.02f + 0.05f;
            CHECK_CLOSE(got, ref, tol, tc->name);
        }
    }

    free(ref_w);
    free(ref_a);
    Q1_DrvMemFree(out_mem);
    Q1_DrvMemFree(wsc_mem);
    Q1_DrvMemFree(wdata_mem);
    Q1_DrvMemFree(act_mem);
    printf("PASS [2] GEMM %-34s (M=%u N=%u K=%u, %" PRIu64 " cycles)\n",
           tc->name, M, N, K * 128u, cycles);
}

static void test_all_gemm_formats(Q1_Driver drv, Q1_DrvMem cmd_mem) {
    /* 2a: W_Q1 G128 + Q8_G128, M=6 跨 4 行尾掩码, K=256 */
    GemmTestCase tc_q1 = {
        .name = "W_Q1 G128 x Q8_G128 (M=6, K=256)",
        .w_fmt = Q1_V4_W_Q1, .w_grp = Q1_V4_WG_128, .scale_bf16 = 0u,
        .act_fmt = Q1_V4_ACT_FMT_Q8_G128, .m = 6u, .n = 8u, .k_blocks = 2u
    };
    run_prefill_gemm_case(drv, cmd_mem, &tc_q1);

    /* 2b: W_Q1 G128 + Q8_G64 (act_g64=1 两片兼容通路) */
    GemmTestCase tc_q1_ag64 = {
        .name = "W_Q1 G128 x Q8_G64",
        .w_fmt = Q1_V4_W_Q1, .w_grp = Q1_V4_WG_128, .scale_bf16 = 0u,
        .act_fmt = Q1_V4_ACT_FMT_Q8_G64, .m = 4u, .n = 8u, .k_blocks = 1u
    };
    run_prefill_gemm_case(drv, cmd_mem, &tc_q1_ag64);

    /* 2c: W_TQ1 G128 + bare INT8 (fmt=0 兼容通路) */
    GemmTestCase tc_tq1 = {
        .name = "W_TQ1 G128 x bare INT8 (fmt=0)",
        .w_fmt = Q1_V4_W_TQ1, .w_grp = Q1_V4_WG_128, .scale_bf16 = 0u,
        .act_fmt = Q1_V4_ACT_FMT_INT8, .m = 4u, .n = 8u, .k_blocks = 1u
    };
    run_prefill_gemm_case(drv, cmd_mem, &tc_tq1);

    /* 2c2: W_TQ1 G128 + Q8_G128 (fmt=2 紧凑 13B/K64 流式解包 + 双列写, N=16 K=256) */
    GemmTestCase tc_tq1_packed = {
        .name = "W_TQ1 G128 packed x Q8_G128 (fmt=2)",
        .w_fmt = Q1_V4_W_TQ1, .w_grp = Q1_V4_WG_128, .scale_bf16 = 0u,
        .act_fmt = Q1_V4_ACT_FMT_Q8_G128, .m = 4u, .n = 16u, .k_blocks = 2u,
        .tq1_packed = 1
    };
    run_prefill_gemm_case(drv, cmd_mem, &tc_tq1_packed);

    /* 2d: W_W2 G64 + Q8_G64, 对称码本 {-3, -1, +1, +3} */
    GemmTestCase tc_w2 = {
        .name = "W_W2 G64 x Q8_G64 {-3,-1,+1,+3}",
        .w_fmt = Q1_V4_W_W2, .w_grp = Q1_V4_WG_64, .scale_bf16 = 0u,
        .act_fmt = Q1_V4_ACT_FMT_Q8_G64, .m = 4u, .n = 8u, .k_blocks = 1u,
        .use_codebook = 1, .cb_vals = { -3, -1, 1, 3 }, .cb_count = 4u,
        .cb_passes = 2u, .cb_exp_bias = 0
    };
    run_prefill_gemm_case(drv, cmd_mem, &tc_w2);

    /* 2e: W_4B G32 (GGUF Q4_0: idx - 8 in [-8, +7], 半路掩码无损 G32) */
    GemmTestCase tc_q4 = {
        .name = "W_4B G32 Q4_0 x Q8_G64",
        .w_fmt = Q1_V4_W_4B, .w_grp = Q1_V4_WG_32, .scale_bf16 = 0u,
        .act_fmt = Q1_V4_ACT_FMT_Q8_G64, .m = 4u, .n = 8u, .k_blocks = 1u,
        .use_codebook = 1,
        .cb_vals = { -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7 },
        .cb_count = 16u, .cb_passes = 3u, .cb_exp_bias = 0
    };
    run_prefill_gemm_case(drv, cmd_mem, &tc_q4);

    /* 2f: W_4B G32 (OCP MXFP4 E2M1 + BF16/E8M0 scale, exp_bias=-1) */
    GemmTestCase tc_mxfp4 = {
        .name = "W_4B G32 MXFP4 (BF16 scale)",
        .w_fmt = Q1_V4_W_4B, .w_grp = Q1_V4_WG_32, .scale_bf16 = 1u,
        .act_fmt = Q1_V4_ACT_FMT_Q8_G64, .m = 4u, .n = 8u, .k_blocks = 1u,
        .use_codebook = 1,
        /* 2 * {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6} */
        .cb_vals = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 },
        .cb_count = 16u, .cb_passes = 3u, .cb_exp_bias = -1
    };
    run_prefill_gemm_case(drv, cmd_mem, &tc_mxfp4);

    /* 2g: W_I8 (W8: FP16 scale, G128, 含 -128/+127 边界) */
    GemmTestCase tc_w8 = {
        .name = "W_I8 (W8) G128 FP16 scale",
        .w_fmt = Q1_V4_W_W8, .w_grp = Q1_V4_WG_128, .scale_bf16 = 0u,
        .act_fmt = Q1_V4_ACT_FMT_Q8_G128, .m = 4u, .n = 8u, .k_blocks = 1u
    };
    run_prefill_gemm_case(drv, cmd_mem, &tc_w8);

    /* 2h: W_I8 (A8/KV8: BF16 scale, G64) */
    GemmTestCase tc_a8 = {
        .name = "W_I8 (A8/KV8) G64 BF16 scale",
        .w_fmt = Q1_V4_W_A8, .w_grp = Q1_V4_WG_64, .scale_bf16 = 1u,
        .act_fmt = Q1_V4_ACT_FMT_Q8_G64, .m = 4u, .n = 8u, .k_blocks = 1u
    };
    run_prefill_gemm_case(drv, cmd_mem, &tc_a8);

    /* 2i: 跨指令 accum=0 -> accum=1 */
    GemmTestCase tc_accum = {
        .name = "W_Q1 G128 split accum=0->1",
        .w_fmt = Q1_V4_W_Q1, .w_grp = Q1_V4_WG_128, .scale_bf16 = 0u,
        .act_fmt = Q1_V4_ACT_FMT_Q8_G128, .m = 4u, .n = 8u, .k_blocks = 2u,
        .split_accum_k = 1
    };
    run_prefill_gemm_case(drv, cmd_mem, &tc_accum);
}

/* ---------------- 测试 3：Decode 1D GEMM (M=1) + VPU 单行读回 ---------------- */

static void test_decode_1d_gemm(Q1_Driver drv, Q1_DrvMem cmd_mem) {
    const uint32_t N = 16u;
    const uint32_t nc = N / 4u; /* 4 quads -> 占据 Acc word 0 的全部 4 个宏 */
    const uint32_t w_beats = nc * 4u;
    const uint32_t ws_beats = nc / 2u;

    Q1_DrvMem act_mem = NULL, wdata_mem = NULL, wsc_mem = NULL, out_mem = NULL;
    CHECK(Q1_DrvMemAlloc(drv, 144u,         &act_mem)   == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, w_beats * 16u, &wdata_mem) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, ws_beats * 16u, &wsc_mem)  == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, N * 2u,       &out_mem)   == Q1_OK);

    int8_t qs[128];
    for (uint32_t i = 0u; i < 128u; i++)
        qs[i] = (int8_t)((int)(i % 9u) - 4);
    uint16_t a_sc = q1_f32_to_bf16(0.5f);
    put_act_block((uint8_t*)Q1_DrvMemPtr(act_mem), Q1_V4_ACT_FMT_Q8_G128, 1u, 0u, 0u, a_sc, 0u, qs);

    float ref_out[16];
    uint8_t* wdata_buf = (uint8_t*)Q1_DrvMemPtr(wdata_mem);
    uint8_t* wsc_buf   = (uint8_t*)Q1_DrvMemPtr(wsc_mem);
    memset(wdata_buf, 0, w_beats * 16u);
    memset(wsc_buf,   0, ws_beats * 16u);

    for (uint32_t n = 0u; n < N; n++) {
        uint8_t word[16];
        memset(word, 0, sizeof word);
        uint16_t ws_raw = q1_f32_to_fp16(0.25f * (float)(1u + (n % 3u)));
        put_wgt_scale(wsc_buf, N, 0u, n, ws_raw);
        float ws_f = q1_fp16_to_f32(ws_raw);
        int32_t dot = 0;
        for (uint32_t i = 0u; i < 128u; i++) {
            uint32_t bit = ((n * 7u + i * 3u) & 1u);
            if (bit)
                word[i >> 3] |= (uint8_t)(1u << (i & 7u));
            dot += bit ? qs[i] : -qs[i];
        }
        put_wgt_data_word(wdata_buf, N, 0u, n, word);
        ref_out[n] = (float)dot * ws_f * q1_bf16_to_f32(a_sc);
    }

    CHECK(Q1_DrvMemSync(act_mem,   0u, 144u,          Q1_SYNC_TO_DEVICE) == Q1_OK);
    CHECK(Q1_DrvMemSync(wdata_mem, 0u, w_beats * 16u, Q1_SYNC_TO_DEVICE) == Q1_OK);
    CHECK(Q1_DrvMemSync(wsc_mem,   0u, ws_beats * 16u, Q1_SYNC_TO_DEVICE) == Q1_OK);

    CmdStream cs;
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_load(0u, 0u, Q1_V4_LD_ACT, 0u, Q1_V4_ACT_FMT_Q8_G128, 0u,
                                 (uint32_t)Q1_DrvMemPhyAddr(act_mem), 0u, 1u, 1u));
    cs_push(&cs, q1_v4_insn_load(0u, 0u, Q1_V4_LD_WGT, 0u, Q1_V4_WGT_SUB_DATA, 0u,
                                 (uint32_t)Q1_DrvMemPhyAddr(wdata_mem), 0u, 1u, w_beats));
    cs_push(&cs, q1_v4_insn_load(0u, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_COMP),
                                 Q1_V4_LD_WGT, 0u, Q1_V4_WGT_SUB_SCALE, 0u,
                                 (uint32_t)Q1_DrvMemPhyAddr(wsc_mem), 0u, 1u, ws_beats));

    Q1_V4GemmParams gp;
    memset(&gp, 0, sizeof gp);
    gp.fmt = Q1_V4_W_Q1; gp.w_grp = Q1_V4_WG_128;
    gp.decode_1d = 1u; gp.m = 1u; gp.n = N; gp.k = 1u;
    gp.k_stride = 1u; gp.row_stride = 1u;
    cs_push(&cs, q1_v4_insn_gemm(
        Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_LOAD),
        Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_VPU), &gp));

    /* Decode 1D 下 dual_row=0：每拍读一个宏对 (8 元素) -> 直接 VST 到 VSP0 */
    const uint16_t prog[] = {
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_vst(0u, 2u, 0u, 1u),
        q1_v4_uop_loop(0u, 0u, 0u),
        q1_v4_uop_halt()
    };
    cs_push_vpu_prog(&cs, 0u, 0u, 0u, prog, 4u);

    Q1_V4VpuCfg vcfg;
    memset(&vcfg, 0, sizeof vcfg);
    vcfg.dual_row      = 0u;
    vcfg.inner_step[0] = 1u;
    vcfg.inner_step[2] = 1u;
    cs_push(&cs, q1_v4_insn_vpu_cfg(0u, 0u, &vcfg));

    Q1_V4VpuExec vexec;
    memset(&vexec, 0, sizeof vexec);
    vexec.inner_m1      = (N / 8u) - 1u;
    vexec.agu[0].target = Q1_V4_AGU_ACC0;
    vexec.agu[2].target = Q1_V4_AGU_VSP0;
    cs_push(&cs, q1_v4_insn_vpu_exec(
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_COMP),
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_STORE), &vexec));

    cs_push(&cs, q1_v4_insn_store(
        Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_VPU), 0u,
        0u, 0u, (uint32_t)Q1_DrvMemPhyAddr(out_mem), 0u, 1u, N * 2u));
    cs_push(&cs, q1_v4_insn_finish());

    uint64_t cycles = 0u;
    CHECK(cs_submit(drv, cmd_mem, &cs, &cycles) == Q1_OK);
    CHECK(Q1_DrvMemSync(out_mem, 0u, N * 2u, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    const uint16_t* out = (const uint16_t*)Q1_DrvMemPtr(out_mem);
    for (uint32_t n = 0u; n < N; n++) {
        float got = q1_bf16_to_f32(out[n]);
        CHECK_CLOSE(got, ref_out[n], fabsf(ref_out[n]) * 0.02f + 0.05f, "Decode 1D");
    }

    Q1_DrvMemFree(out_mem);
    Q1_DrvMemFree(wsc_mem);
    Q1_DrvMemFree(wdata_mem);
    Q1_DrvMemFree(act_mem);
    printf("PASS [3] Decode 1D GEMM (M=1, N=%u, %" PRIu64 " cycles)\n", N, cycles);
}

/* ---------------- 测试 4a：VPU VPWL (SiLU) ---------------- */

static void test_vpu_pwl(Q1_Driver drv, Q1_DrvMem cmd_mem, int check_index) {
    /* 令 slope=0、intercept=idx，直接读出 floor 与两端 clamp 的结果。 */
    static const float probes[] = {
        -16, -8, -7.9375f, -1.03125f, -1, -0.09375f, -0.0625f, -0.03125f,
        0, 0.03125f, 0.0625f, 1.03125f, 7.875f, 7.9375f, 8, 16
    };
    const uint32_t N = 16u;
    Q1_DrvMem pwl_mem = NULL, in_mem = NULL, out_mem = NULL;
    CHECK(Q1_DrvMemAlloc(drv, Q1_V4_PWL_ENTRIES * 16u, &pwl_mem) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, N * 2u, &in_mem) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, N * 2u, &out_mem) == Q1_OK);

    /* 256 段 SiLU PWL：idx = clamp(floor(16*x) + 128, 0, 255)，表项低 32b={intercept, slope} */
    uint8_t* pwl_buf = (uint8_t*)Q1_DrvMemPtr(pwl_mem);
    memset(pwl_buf, 0, Q1_V4_PWL_ENTRIES * 16u);
    for (uint32_t idx = 0u; idx < 256u; idx++) {
        float x0 = ((float)((int)idx - 128)) / 16.0f;
        float x1 = x0 + (1.0f / 16.0f);
        float y0 = x0 / (1.0f + expf(-x0));
        float y1 = x1 / (1.0f + expf(-x1));
        float slope = (y1 - y0) * 16.0f;
        float intercept = y0 - slope * x0;
        if (idx == 0u)   { slope = 0.0f; intercept = 0.0f; }
        if (idx == 255u) { slope = 1.0f; intercept = 0.0f; }
        if (check_index) { slope = 0.0f; intercept = (float)idx; }
        uint16_t s_bf = q1_f32_to_bf16(slope);
        uint16_t b_bf = q1_f32_to_bf16(intercept);
        uint8_t* entry = pwl_buf + idx * 16u;
        entry[0] = (uint8_t)(s_bf & 0xFFu);
        entry[1] = (uint8_t)(s_bf >> 8);
        entry[2] = (uint8_t)(b_bf & 0xFFu);
        entry[3] = (uint8_t)(b_bf >> 8);
    }

    uint16_t* in_bf = (uint16_t*)Q1_DrvMemPtr(in_mem);
    for (uint32_t i = 0u; i < N; i++) {
        float x = check_index ? probes[i] : -5.0f + (float)i * 0.7f;
        in_bf[i] = q1_f32_to_bf16(x);
    }
    CHECK(Q1_DrvMemSync(pwl_mem, 0u, Q1_V4_PWL_ENTRIES * 16u, Q1_SYNC_TO_DEVICE) == Q1_OK);
    CHECK(Q1_DrvMemSync(in_mem,  0u, N * 2u,                  Q1_SYNC_TO_DEVICE) == Q1_OK);

    CmdStream cs;
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_load(0u, 0u, Q1_V4_LD_PWL, 0u, 0u, 0u,
                                 (uint32_t)Q1_DrvMemPhyAddr(pwl_mem), 0u, 1u, Q1_V4_PWL_ENTRIES));
    cs_push(&cs, q1_v4_insn_load(0u, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_VPU),
                                 Q1_V4_LD_VSP, 0u, 0u, 0u,
                                 (uint32_t)Q1_DrvMemPhyAddr(in_mem), 0u, 1u, N / 8u));

    const uint16_t prog[] = {
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VPWL, 1u, Q1_V4_VSRC_V(0u), 0u, 0u),
        q1_v4_uop_vst(1u, 2u, 0u, 1u),
        q1_v4_uop_loop(0u, 0u, 0u),
        q1_v4_uop_halt()
    };
    cs_push_vpu_prog(&cs, 0u, 0u, 0u, prog, 5u);

    Q1_V4VpuCfg vcfg;
    memset(&vcfg, 0, sizeof vcfg);
    vcfg.inner_step[0] = 1u;
    vcfg.inner_step[2] = 1u;
    cs_push(&cs, q1_v4_insn_vpu_cfg(0u, 0u, &vcfg));

    Q1_V4VpuExec vexec;
    memset(&vexec, 0, sizeof vexec);
    vexec.inner_m1      = (N / 8u) - 1u;
    vexec.agu[0].target = Q1_V4_AGU_VSP0;
    vexec.agu[2].target = Q1_V4_AGU_VSP1;
    cs_push(&cs, q1_v4_insn_vpu_exec(
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_LOAD),
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_STORE), &vexec));

    cs_push(&cs, q1_v4_insn_store(
        Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_VPU), 0u,
        1u, 0u, (uint32_t)Q1_DrvMemPhyAddr(out_mem), 0u, 1u, N * 2u));
    cs_push(&cs, q1_v4_insn_finish());

    uint64_t cycles = 0u;
    CHECK(cs_submit(drv, cmd_mem, &cs, &cycles) == Q1_OK);
    CHECK(Q1_DrvMemSync(out_mem, 0u, N * 2u, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    const uint16_t* out_bf = (const uint16_t*)Q1_DrvMemPtr(out_mem);
    for (uint32_t i = 0u; i < N; i++) {
        float x = q1_bf16_to_f32(in_bf[i]);
        float got = q1_bf16_to_f32(out_bf[i]);
        if (check_index) {
            float idx = fminf(255, fmaxf(0, floorf(16 * x) + 128));
            CHECK_CLOSE(got, idx, 0, "VPWL index");
        } else {
            float ref = x / (1.0f + expf(-x));
            CHECK_CLOSE(got, ref, fabsf(ref) * 0.03f + 0.03f, "VPU VPWL SiLU");
        }
    }

    Q1_DrvMemFree(out_mem);
    Q1_DrvMemFree(in_mem);
    Q1_DrvMemFree(pwl_mem);
    printf("PASS [4a] VPU VPWL %s (N=%u, %" PRIu64 " cycles)\n",
           check_index ? "index" : "SiLU", N, cycles);
}

/* ---------------- 测试 4b：VPU RMSNorm (VRED_SUM + SRSQRT + AGU_CTRL) ---------------- */

static void test_vpu_rmsnorm(Q1_Driver drv, Q1_DrvMem cmd_mem) {
    const uint32_t N = 16u;
    const float eps = 1e-4f;
    Q1_DrvMem in_mem = NULL, out_mem = NULL;
    CHECK(Q1_DrvMemAlloc(drv, N * 2u, &in_mem) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, N * 2u, &out_mem) == Q1_OK);

    uint16_t* in_bf = (uint16_t*)Q1_DrvMemPtr(in_mem);
    float sum_sq = 0.0f;
    for (uint32_t i = 0u; i < N; i++) {
        float x = -3.0f + 0.4f * (float)i;
        in_bf[i] = q1_f32_to_bf16(x);
        float xb = q1_bf16_to_f32(in_bf[i]);
        sum_sq += xb * xb;
    }
    float inv_rms_ref = 1.0f / sqrtf(sum_sq / (float)N + eps);
    CHECK(Q1_DrvMemSync(in_mem, 0u, N * 2u, Q1_SYNC_TO_DEVICE) == Q1_OK);

    /*
     * RMSNorm 微码（1 行 16 元素 = 2 拍）：
     *   0: SALU s0 = 0
     *   1: VADD v2 = s0 + s0       (v2 = 0 向量累加器)
     *   2: VLD  v0, AGU0, inc=1
     *   3: VFMA v2 = v0 * v0 + v2
     *   4: LOOP inner -> 2
     *   5: VRED_SUM s0 = sum(v2)
     *   6: SALU s0 = s0 * imm0     (imm0 = 1/N)
     *   7: SALU s0 = s0 + imm1     (imm1 = eps)
     *   8: SRSQRT s0 = 1/sqrt(s0)
     *   9: AGU_CTRL agu0 rewind
     *  10: VLD  v0, AGU0, inc=1
     *  11: VMUL v1 = v0 * s0
     *  12: VST  v1, AGU2, inc=1
     *  13: LOOP inner -> 10
     *  14: HALT
     */
    const uint16_t prog[] = {
        q1_v4_uop_r(Q1_V4_UOP_SALU,     0u, Q1_V4_SSRC_ZERO, Q1_V4_SSRC_ZERO, Q1_V4_SALU_MOV_B),
        q1_v4_uop_r(Q1_V4_UOP_VADD,     2u, Q1_V4_VSRC_S(0u), Q1_V4_VSRC_S(0u), 0u),
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VFMA,     2u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_V(0u), 0u),
        q1_v4_uop_loop(0u, 2u, 0u),
        q1_v4_uop_r(Q1_V4_UOP_VRED_SUM, 0u, Q1_V4_VSRC_V(2u), 0u, 0u),
        q1_v4_uop_r(Q1_V4_UOP_SALU,     0u, Q1_V4_SSRC_S(0u), Q1_V4_SSRC_IMM0, Q1_V4_SALU_MUL),
        q1_v4_uop_r(Q1_V4_UOP_SALU,     0u, Q1_V4_SSRC_S(0u), Q1_V4_SSRC_IMM1, Q1_V4_SALU_ADD),
        q1_v4_uop_r(Q1_V4_UOP_SRSQRT,   0u, Q1_V4_SSRC_S(0u), 0u, 0u),
        q1_v4_uop_agu_ctrl(0u, 0u),
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VMUL,     1u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_S(0u), 0u),
        q1_v4_uop_vst(1u, 2u, 0u, 1u),
        q1_v4_uop_loop(0u, 10u, 0u),
        q1_v4_uop_halt()
    };

    CmdStream cs;
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_load(0u, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_VPU),
                                 Q1_V4_LD_VSP, 0u, 0u, 0u,
                                 (uint32_t)Q1_DrvMemPhyAddr(in_mem), 0u, 1u, N / 8u));
    cs_push_vpu_prog(&cs, 0u, 0u, 0u, prog, (uint32_t)(sizeof(prog) / sizeof(prog[0])));

    Q1_V4VpuCfg vcfg;
    memset(&vcfg, 0, sizeof vcfg);
    vcfg.inner_step[0] = 1u;
    vcfg.inner_step[2] = 1u;
    vcfg.imm0          = q1_f32_to_bf16(1.0f / (float)N);
    vcfg.imm1          = q1_f32_to_bf16(eps);
    cs_push(&cs, q1_v4_insn_vpu_cfg(0u, 0u, &vcfg));

    Q1_V4VpuExec vexec;
    memset(&vexec, 0, sizeof vexec);
    vexec.inner_m1      = (N / 8u) - 1u;
    vexec.agu[0].target = Q1_V4_AGU_VSP0;
    vexec.agu[2].target = Q1_V4_AGU_VSP1;
    cs_push(&cs, q1_v4_insn_vpu_exec(
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_LOAD),
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_STORE), &vexec));
    cs_push(&cs, q1_v4_insn_store(
        Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_VPU), 0u,
        1u, 0u, (uint32_t)Q1_DrvMemPhyAddr(out_mem), 0u, 1u, N * 2u));
    cs_push(&cs, q1_v4_insn_finish());

    uint64_t cycles = 0u;
    CHECK(cs_submit(drv, cmd_mem, &cs, &cycles) == Q1_OK);
    CHECK(Q1_DrvMemSync(out_mem, 0u, N * 2u, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    const uint16_t* out_bf = (const uint16_t*)Q1_DrvMemPtr(out_mem);
    for (uint32_t i = 0u; i < N; i++) {
        float ref = q1_bf16_to_f32(in_bf[i]) * inv_rms_ref;
        float got = q1_bf16_to_f32(out_bf[i]);
        CHECK_CLOSE(got, ref, 0.03f, "VPU RMSNorm");
    }

    Q1_DrvMemFree(out_mem);
    Q1_DrvMemFree(in_mem);
    printf("PASS [4b] VPU RMSNorm (N=%u, %" PRIu64 " cycles)\n", N, cycles);
}

/* ---------------- 测试 4c：VPU Softmax (VRED_MAX + VEXP2_PREP + VLDEXP + SRECIP) ---------------- */

static void test_vpu_softmax(Q1_Driver drv, Q1_DrvMem cmd_mem) {
    const uint32_t N = 16u;
    const uint32_t out_bytes = 16u + N * 2u; /* 首字单独保存归约结果 */
    Q1_DrvMem in_mem = NULL, out_mem = NULL;
    CHECK(Q1_DrvMemAlloc(drv, N * 2u, &in_mem) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, out_bytes, &out_mem) == Q1_OK);

    uint16_t* in_bf = (uint16_t*)Q1_DrvMemPtr(in_mem);
    float xs[16], ref[16];
    float max_x = -1e30f;
    for (uint32_t i = 0u; i < N; i++) {
        float x = -2.0f + 0.35f * (float)((i * 5u) % N); /* 最大值在首拍 lane 3 */
        in_bf[i] = q1_f32_to_bf16(x);
        xs[i] = q1_bf16_to_f32(in_bf[i]);
        if (xs[i] > max_x) max_x = xs[i];
    }
    float sum_exp = 0.0f;
    for (uint32_t i = 0u; i < N; i++) {
        ref[i] = expf(xs[i] - max_x);
        sum_exp += ref[i];
    }
    for (uint32_t i = 0u; i < N; i++)
        ref[i] /= sum_exp;
    CHECK(Q1_DrvMemSync(in_mem, 0u, N * 2u, Q1_SYNC_TO_DEVICE) == Q1_OK);

    /* 2^f ≈ 1 + f*(ln2 + (1-ln2)*f)。Softmax 对平移不敏感，单独导出 max。 */
    const uint16_t prog[] = {
        /* 0..3: 常量准备 */
        q1_v4_uop_r(Q1_V4_UOP_SALU,     1u, Q1_V4_SSRC_IMM0, Q1_V4_SSRC_IMM0, Q1_V4_SALU_MOV_B), /* s1 = log2(e) */
        q1_v4_uop_r(Q1_V4_UOP_SALU,     2u, Q1_V4_SSRC_IMM1, Q1_V4_SSRC_IMM1, Q1_V4_SALU_MOV_B), /* s2 = ln2 */
        q1_v4_uop_r(Q1_V4_UOP_SALU,     3u, Q1_V4_SSRC_ONE,  Q1_V4_SSRC_ONE,  Q1_V4_SALU_MOV_B), /* s3 = 1.0 */
        q1_v4_uop_r(Q1_V4_UOP_VSUB,     3u, Q1_V4_VSRC_S(3u), Q1_V4_VSRC_S(2u), 0u),             /* v3 = 1 - ln2 = 0.3069 */
        /* 4..7: 求行最大值 (N=16 -> 2 拍) */
        q1_v4_uop_vld(2u, 0u, 0u, 1u),
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VMAX,     2u, Q1_V4_VSRC_V(2u), Q1_V4_VSRC_V(0u), 0u),
        q1_v4_uop_r(Q1_V4_UOP_VRED_MAX, 0u, Q1_V4_VSRC_V(2u), 0u, 0u),                           /* s0 = max_x */
        q1_v4_uop_r(Q1_V4_UOP_VMUL, 1u, Q1_V4_VSRC_S(0u), Q1_V4_VSRC_S(3u), 0u),
        q1_v4_uop_vst(1u, 2u, 0u, 1u),
        q1_v4_uop_agu_ctrl(0u, 0u),                                                              /* rewind AGU0 */
        /* 11: 清零 v2 用作 sum_exp 累加器 */
        q1_v4_uop_r(Q1_V4_UOP_VSUB,     2u, Q1_V4_VSRC_S(3u), Q1_V4_VSRC_S(3u), 0u),             /* v2 = 0 */
        /* 12..23: exp 阶段，写暂存到 AGU1 (VSP2) */
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VSUB,     0u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_S(0u), 0u),             /* x - max */
        q1_v4_uop_r(Q1_V4_UOP_VMUL,     0u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_S(1u), 0u),             /* t */
        q1_v4_uop_r(Q1_V4_UOP_VEXP2_PREP, 0u, Q1_V4_VSRC_V(0u), 0u, 0u),                         /* f = frac(t) */
        q1_v4_uop_r(Q1_V4_UOP_VMUL,     1u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_V(3u), 0u),             /* 0.3069 * f */
        q1_v4_uop_r(Q1_V4_UOP_VADD,     1u, Q1_V4_VSRC_V(1u), Q1_V4_VSRC_S(2u), 0u),             /* 0.3069*f + ln2 */
        q1_v4_uop_r(Q1_V4_UOP_VMUL,     1u, Q1_V4_VSRC_V(1u), Q1_V4_VSRC_V(0u), 0u),             /* f*(0.3069*f + ln2) */
        q1_v4_uop_r(Q1_V4_UOP_VADD,     1u, Q1_V4_VSRC_V(1u), Q1_V4_VSRC_S(3u), 0u),             /* 2^f */
        q1_v4_uop_r(Q1_V4_UOP_VLDEXP,   1u, Q1_V4_VSRC_V(1u), 0u, 0u),                           /* exp(x-max) */
        q1_v4_uop_r(Q1_V4_UOP_VADD,     2u, Q1_V4_VSRC_V(2u), Q1_V4_VSRC_V(1u), 0u),             /* sum += exp */
        q1_v4_uop_vst(1u, 1u, 0u, 1u),                                                           /* 存到 AGU1 (VSP2) */
        q1_v4_uop_loop(0u, 12u, 0u),
        /* 24..31: 归约求倒数并归一化写到 AGU2 (VSP1) */
        q1_v4_uop_r(Q1_V4_UOP_VRED_SUM, 0u, Q1_V4_VSRC_V(2u), 0u, 0u),                           /* s0 = sum_exp */
        q1_v4_uop_r(Q1_V4_UOP_SRECIP,   0u, Q1_V4_SSRC_S(0u), 0u, 0u),                           /* s0 = 1/sum_exp */
        q1_v4_uop_agu_ctrl(1u, 0u),                                                              /* rewind AGU1 */
        q1_v4_uop_vld(0u, 1u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VMUL,     1u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_S(0u), 0u),
        q1_v4_uop_vst(1u, 2u, 0u, 1u),
        q1_v4_uop_loop(0u, 27u, 0u),
        q1_v4_uop_halt()
    };

    CmdStream cs;
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_load(0u, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_VPU),
                                 Q1_V4_LD_VSP, 0u, 0u, 0u,
                                 (uint32_t)Q1_DrvMemPhyAddr(in_mem), 0u, 1u, N / 8u));
    cs_push_vpu_prog(&cs, 0u, 0u, 0u, prog, (uint32_t)(sizeof(prog) / sizeof(prog[0])));

    Q1_V4VpuCfg vcfg;
    memset(&vcfg, 0, sizeof vcfg);
    vcfg.inner_step[0] = 1u;
    vcfg.inner_step[1] = 1u;
    vcfg.inner_step[2] = 1u;
    vcfg.imm0          = q1_f32_to_bf16(1.44269504f);
    vcfg.imm1          = q1_f32_to_bf16(0.69314718f);
    cs_push(&cs, q1_v4_insn_vpu_cfg(0u, 0u, &vcfg));

    Q1_V4VpuExec vexec;
    memset(&vexec, 0, sizeof vexec);
    vexec.inner_m1      = (N / 8u) - 1u;
    vexec.agu[0].target = Q1_V4_AGU_VSP0;
    vexec.agu[1].target = Q1_V4_AGU_VSP2;
    vexec.agu[2].target = Q1_V4_AGU_VSP1;
    cs_push(&cs, q1_v4_insn_vpu_exec(
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_LOAD),
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_STORE), &vexec));
    cs_push(&cs, q1_v4_insn_store(
        Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_VPU), 0u,
        1u, 0u, (uint32_t)Q1_DrvMemPhyAddr(out_mem), 0u, 1u, out_bytes));
    cs_push(&cs, q1_v4_insn_finish());

    uint64_t cycles = 0u;
    CHECK(cs_submit(drv, cmd_mem, &cs, &cycles) == Q1_OK);
    CHECK(Q1_DrvMemSync(out_mem, 0u, out_bytes, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    const uint16_t* out_bf = (const uint16_t*)Q1_DrvMemPtr(out_mem);
    for (uint32_t i = 0; i < 8; i++)
        CHECK_CLOSE(q1_bf16_to_f32(out_bf[i]), max_x, 0, "Softmax VRED_MAX");
    out_bf += 8;
    float sum_got = 0.0f;
    for (uint32_t i = 0u; i < N; i++) {
        float got = q1_bf16_to_f32(out_bf[i]);
        sum_got += got;
        CHECK_CLOSE(got, ref[i], 0.015f, "VPU Softmax");
    }
    CHECK_CLOSE(sum_got, 1.0f, 0.03f, "VPU Softmax sum");

    Q1_DrvMemFree(out_mem);
    Q1_DrvMemFree(in_mem);
    printf("PASS [4c] VPU Softmax (N=%u, sum=%.4f, %" PRIu64 " cycles)\n", N, (double)sum_got, cycles);
}

/* ---------------- 测试 4d：VPU 片上量化 VQUANT_ST (G64) -> Act -> 下游 GEMM ---------------- */

static void test_vpu_quant_to_act_gemm(Q1_Driver drv, Q1_DrvMem cmd_mem) {
    /*
     * 1 行 K=128 的 BF16 激活装入 VSP0，前半 [0..63] 幅值约 2.0，后半 [64..127] 幅值约 16.0：
     * - VPU 用 cfg.g64=1 分别对两半计算 max_abs -> scale = max/127 -> inv_scale = 127/max
     * - VQUANT_ST (is_scale=1, reg=0) 一次性将 {s1, s0} 写入 Act Bank 0 scale_addr=0
     * - VQUANT_ST (is_scale=0) 将两半各 8 拍 (共 16 拍=8 个 16B 字) 写入 Act Bank 0 data_addr=0..7
     * - 随即用 Decode 1D GEMM (W_Q1 G128, act_g64=1) 消耗 Act Bank 0，再由 VPU 读出验证！
     */
    const uint32_t K = 128u;
    const uint32_t N = 8u;
    const uint32_t nc = N / 4u;

    Q1_DrvMem in_mem = NULL, wdata_mem = NULL, wsc_mem = NULL, out_mem = NULL;
    CHECK(Q1_DrvMemAlloc(drv, K * 2u,        &in_mem)    == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, nc * 4u * 16u, &wdata_mem) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, (nc / 2u) * 16u, &wsc_mem) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, N * 2u,        &out_mem)   == Q1_OK);

    uint16_t* in_bf = (uint16_t*)Q1_DrvMemPtr(in_mem);
    float ref_x[128];
    for (uint32_t i = 0u; i < 128u; i++) {
        float amp = (i < 64u) ? 2.0f : 16.0f;
        float v = amp * (((i % 5u) < 3u) ? 1.0f : -0.5f);
        in_bf[i] = q1_f32_to_bf16(v);
        ref_x[i] = q1_bf16_to_f32(in_bf[i]);
    }

    uint8_t* wdata_buf = (uint8_t*)Q1_DrvMemPtr(wdata_mem);
    uint8_t* wsc_buf   = (uint8_t*)Q1_DrvMemPtr(wsc_mem);
    memset(wdata_buf, 0, nc * 4u * 16u);
    memset(wsc_buf,   0, (nc / 2u) * 16u);
    float ref_y[8];
    for (uint32_t n = 0u; n < N; n++) {
        uint8_t word[16];
        memset(word, 0, sizeof word);
        uint16_t ws_raw = q1_f32_to_fp16(0.125f * (float)(1u + (n % 3u)));
        put_wgt_scale(wsc_buf, N, 0u, n, ws_raw);
        float ws_f = q1_fp16_to_f32(ws_raw);
        float acc = 0.0f;
        for (uint32_t i = 0u; i < 128u; i++) {
            uint32_t bit = ((n + i * 3u) & 1u);
            if (bit) word[i >> 3] |= (uint8_t)(1u << (i & 7u));
            acc += (bit ? 1.0f : -1.0f) * ref_x[i];
        }
        put_wgt_data_word(wdata_buf, N, 0u, n, word);
        ref_y[n] = acc * ws_f;
    }

    CHECK(Q1_DrvMemSync(in_mem,    0u, K * 2u,           Q1_SYNC_TO_DEVICE) == Q1_OK);
    CHECK(Q1_DrvMemSync(wdata_mem, 0u, nc * 4u * 16u,    Q1_SYNC_TO_DEVICE) == Q1_OK);
    CHECK(Q1_DrvMemSync(wsc_mem,   0u, (nc / 2u) * 16u,  Q1_SYNC_TO_DEVICE) == Q1_OK);

    /*
     * VPU G64 量化入 Act 微码（imm0 = 1/127, imm1 = 127.0，inner_m1 = 7 对应 8 拍 = 64 元素）：
     *   0: SALU s2 = 0
     *   1: VADD v2 = s2 + s2                 (v2 = 0，用作 |x| 最大值累加器)
     *   2: VLD  v0, AGU0, inc=1              (扫描前 64 元素，words 0..7)
     *   3: VMAX v2 = max(|v0|, v2)           (flags = ABS_A)
     *   4: LOOP inner -> 2
     *   5: VRED_MAX s0 = max(v2)             (s0 = max0)
     *   6: SALU s0 = s0 * imm0               (s0 = scale0 = max0 / 127)
     *   7: SRECIP s2 = 1 / s0                (s2 = inv_scale0)
     *   8: VADD v2 = s3 + s3                 (先用 SALU 清零 s3 再清零 v2)
     */
    const uint16_t qprog[] = {
        /* 0..7: 前半 G64 求 scale0 -> s0, inv_scale0 -> s2 */
        q1_v4_uop_r(Q1_V4_UOP_SALU,     2u, Q1_V4_SSRC_ZERO, Q1_V4_SSRC_ZERO, Q1_V4_SALU_MOV_B),
        q1_v4_uop_r(Q1_V4_UOP_VADD,     2u, Q1_V4_VSRC_S(2u), Q1_V4_VSRC_S(2u), 0u),
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VMAX,     2u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_V(2u), Q1_V4_VFLG_ABS_A),
        q1_v4_uop_loop(0u, 2u, 0u),
        q1_v4_uop_r(Q1_V4_UOP_VRED_MAX, 0u, Q1_V4_VSRC_V(2u), 0u, 0u),
        q1_v4_uop_r(Q1_V4_UOP_SALU,     0u, Q1_V4_SSRC_S(0u), Q1_V4_SSRC_IMM0, Q1_V4_SALU_MUL),
        q1_v4_uop_r(Q1_V4_UOP_SRECIP,   2u, Q1_V4_SSRC_S(0u), 0u, 0u),
        /* 8..15: 后半 G64 求 scale1 -> s1, inv_scale1 -> s3 (AGU0 已指向 word 8) */
        q1_v4_uop_r(Q1_V4_UOP_SALU,     3u, Q1_V4_SSRC_ZERO, Q1_V4_SSRC_ZERO, Q1_V4_SALU_MOV_B),
        q1_v4_uop_r(Q1_V4_UOP_VADD,     2u, Q1_V4_VSRC_S(3u), Q1_V4_VSRC_S(3u), 0u),
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VMAX,     2u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_V(2u), Q1_V4_VFLG_ABS_A),
        q1_v4_uop_loop(0u, 10u, 0u),
        q1_v4_uop_r(Q1_V4_UOP_VRED_MAX, 1u, Q1_V4_VSRC_V(2u), 0u, 0u),
        q1_v4_uop_r(Q1_V4_UOP_SALU,     1u, Q1_V4_SSRC_S(1u), Q1_V4_SSRC_IMM0, Q1_V4_SALU_MUL),
        q1_v4_uop_r(Q1_V4_UOP_SRECIP,   3u, Q1_V4_SSRC_S(1u), 0u, 0u),
        /* 16..17: 回绕 AGU0，将 {s1, s0} 写入 Act Scale (reg=0, is_scale=1, inc=0) */
        q1_v4_uop_agu_ctrl(0u, 0u),
        q1_v4_uop_vquant_st(0u, 2u, 1u, 0u, 0u),
        /* 18..21: 前半 64 元素量化写入 Act data_addr 0..3 */
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VMUL,     1u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_S(2u), 0u),
        q1_v4_uop_vquant_st(1u, 2u, 0u, 0u, 1u),
        q1_v4_uop_loop(0u, 18u, 0u),
        /* 22..25: 后半 64 元素量化写入 Act data_addr 4..7 */
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_r(Q1_V4_UOP_VMUL,     1u, Q1_V4_VSRC_V(0u), Q1_V4_VSRC_S(3u), 0u),
        q1_v4_uop_vquant_st(1u, 2u, 0u, 0u, 1u),
        q1_v4_uop_loop(0u, 22u, 0u),
        q1_v4_uop_halt()
    };

    /* 读回 Decode Acc -> VSP1 的小程序放在 pc=32 */
    const uint16_t rprog[] = {
        q1_v4_uop_vld(0u, 0u, 0u, 1u),
        q1_v4_uop_vst(0u, 2u, 0u, 1u),
        q1_v4_uop_halt()
    };

    CmdStream cs;
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_load(0u, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_VPU),
                                 Q1_V4_LD_VSP, 0u, 0u, 0u,
                                 (uint32_t)Q1_DrvMemPhyAddr(in_mem), 0u, 1u, K / 8u));
    cs_push(&cs, q1_v4_insn_load(0u, 0u, Q1_V4_LD_WGT, 0u, Q1_V4_WGT_SUB_DATA, 0u,
                                 (uint32_t)Q1_DrvMemPhyAddr(wdata_mem), 0u, 1u, nc * 4u));
    cs_push(&cs, q1_v4_insn_load(0u, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_COMP),
                                 Q1_V4_LD_WGT, 0u, Q1_V4_WGT_SUB_SCALE, 0u,
                                 (uint32_t)Q1_DrvMemPhyAddr(wsc_mem), 0u, 1u, nc / 2u));

    /* VPU 1: 量化入 Act Bank 0，完成后 push 给 COMP */
    cs_push_vpu_prog(&cs, 0u, 0u, 0u, qprog, (uint32_t)(sizeof(qprog) / sizeof(qprog[0])));
    cs_push_vpu_prog(&cs, 0u, 0u, 32u, rprog, 3u);

    Q1_V4VpuCfg vcfg;
    memset(&vcfg, 0, sizeof vcfg);
    vcfg.g64           = 1u;
    vcfg.act_bank      = 0u;
    vcfg.inner_step[0] = 1u;
    vcfg.inner_step[2] = 1u;
    vcfg.imm0          = q1_f32_to_bf16(1.0f / 127.0f);
    cs_push(&cs, q1_v4_insn_vpu_cfg(0u, 0u, &vcfg));

    Q1_V4VpuExec vexec1;
    memset(&vexec1, 0, sizeof vexec1);
    vexec1.pc            = 0u;
    vexec1.inner_m1      = 7u; /* 8 拍 = 64 元素 */
    vexec1.agu[0].target = Q1_V4_AGU_VSP0;
    vexec1.agu[2].target = Q1_V4_AGU_ACT;
    cs_push(&cs, q1_v4_insn_vpu_exec(
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_LOAD),
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_COMP), &vexec1));

    /* COMP: 等 LOAD(Wgt) 与 VPU(Act) 均就绪后执行 GEMM，完成后 push 给 VPU */
    Q1_V4GemmParams gp;
    memset(&gp, 0, sizeof gp);
    gp.fmt = Q1_V4_W_Q1; gp.w_grp = Q1_V4_WG_128;
    gp.act_g64 = 1u; gp.decode_1d = 1u;
    gp.m = 1u; gp.n = N; gp.k = 1u;
    gp.k_stride = 1u; gp.row_stride = 1u;
    cs_push(&cs, q1_v4_insn_gemm(
        Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_LOAD) | Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_VPU),
        Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_VPU), &gp));

    /* VPU 2: 读 Acc -> 写 VSP1 -> STORE */
    Q1_V4VpuExec vexec2;
    memset(&vexec2, 0, sizeof vexec2);
    vexec2.pc            = 32u;
    vexec2.agu[0].target = Q1_V4_AGU_ACC0;
    vexec2.agu[2].target = Q1_V4_AGU_VSP1;
    cs_push(&cs, q1_v4_insn_vpu_exec(
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_COMP),
        Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_STORE), &vexec2));

    cs_push(&cs, q1_v4_insn_store(
        Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_VPU), 0u,
        1u, 0u, (uint32_t)Q1_DrvMemPhyAddr(out_mem), 0u, 1u, N * 2u));
    cs_push(&cs, q1_v4_insn_finish());

    uint64_t cycles = 0u;
    Q1_Status st = cs_submit(drv, cmd_mem, &cs, &cycles);
    if (st != Q1_OK) {
        fprintf(stderr, "VPU->Act->GEMM failed: status=%d hw_err=0x%x\n",
                (int)st, Q1_DrvLastError(drv));
        exit(1);
    }
    CHECK(Q1_DrvMemSync(out_mem, 0u, N * 2u, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    const uint16_t* out_bf = (const uint16_t*)Q1_DrvMemPtr(out_mem);
    for (uint32_t n = 0u; n < N; n++) {
        float got = q1_bf16_to_f32(out_bf[n]);
        CHECK_CLOSE(got, ref_y[n], fabsf(ref_y[n]) * 0.03f + 0.1f, "VPU->Act(G64)->GEMM");
    }

    Q1_DrvMemFree(out_mem);
    Q1_DrvMemFree(wsc_mem);
    Q1_DrvMemFree(wdata_mem);
    Q1_DrvMemFree(in_mem);
    printf("PASS [4d] VPU VQUANT_ST (G64) -> Act -> GEMM loopback (%" PRIu64 " cycles)\n", cycles);
}

/* 直接比较 VSP 字节，避免下游点积、归一化和浮点容差掩盖单条微指令的错误。 */
static void check_vpu_words(Q1_Driver drv, Q1_DrvMem cmd_mem, const char* name,
                            const uint16_t* input, uint32_t in_words,
                            const Q1_V4VpuCfg* cfg, const uint16_t* prog, uint32_t len,
                            const void* expected, uint32_t out_words) {
    Q1_DrvMem src, dst;
    uint32_t bytes = out_words * 16u;
    CHECK(Q1_DrvMemAlloc(drv, in_words * 16u, &src) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, bytes, &dst) == Q1_OK);
    memcpy(Q1_DrvMemPtr(src), input, in_words * 16u);
    memset(Q1_DrvMemPtr(dst), 0xa5, bytes);
    CHECK(Q1_DrvMemSync(src, 0, in_words * 16u, Q1_SYNC_TO_DEVICE) == Q1_OK);
    CHECK(Q1_DrvMemSync(dst, 0, bytes, Q1_SYNC_TO_DEVICE) == Q1_OK);

    CmdStream cs;
    cs_init(&cs);
    const uint32_t lv = Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_VPU);
    const uint32_t vs = Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_STORE);
    cs_push(&cs, q1_v4_insn_load(0, 0, Q1_V4_LD_VSP, 0, 0, 0,
                                 Q1_DrvMemPhyAddr(src), 0, 1, in_words));
    /* 也预填片上目的区，防止漏写沿用上一次 EXEC 的结果。 */
    cs_push(&cs, q1_v4_insn_load(0, lv, Q1_V4_LD_VSP, 3, 0, 0,
                                 Q1_DrvMemPhyAddr(dst), 0, 1, out_words));
    cs_push_vpu_prog(&cs, 0, 0, 0, prog, len);
    cs_push(&cs, q1_v4_insn_vpu_cfg(0, 0, cfg));
    Q1_V4VpuExec ex = { .agu = { [0] = { .target = Q1_V4_AGU_VSP0 },
                                  [2] = { .target = Q1_V4_AGU_VSP3 } } };
    cs_push(&cs, q1_v4_insn_vpu_exec(Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_LOAD), vs, &ex));
    cs_push(&cs, q1_v4_insn_store(Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_VPU), 0, 3, 0,
                                  Q1_DrvMemPhyAddr(dst), 0, 1, bytes));
    cs_push(&cs, q1_v4_insn_finish());
    CHECK(cs_submit(drv, cmd_mem, &cs, NULL) == Q1_OK);
    CHECK(Q1_DrvMemSync(dst, 0, bytes, Q1_SYNC_FROM_DEVICE) == Q1_OK);
    const uint8_t* got = Q1_DrvMemPtr(dst);
    const uint8_t* ref = expected;
    for (uint32_t i = 0; i < bytes; i++) {
        if (got[i] != ref[i]) {
            fprintf(stderr, "FAIL %s word %u byte %u: got=0x%02x expected=0x%02x\n",
                    name, i / 16, i % 16, got[i], ref[i]);
            exit(1);
        }
    }
    Q1_DrvMemFree(dst);
    Q1_DrvMemFree(src);
    printf("PASS %s\n", name);
}

static void test_vpu_vector_ops(Q1_Driver drv, Q1_DrvMem cmd_mem) {
    const float x[] = { -8, 3, -2, 1, 5, -4, 2, -1 };
    const float y[] = { 2, -5, -3, 6, 1, 7, -1, -6 };
    uint16_t input[16], ref[6][8];
    for (unsigned i = 0; i < 8; i++) {
        input[i] = q1_f32_to_bf16(x[i]);
        input[i + 8] = q1_f32_to_bf16(y[i]);
        ref[0][i] = q1_f32_to_bf16(fminf(x[i], y[i]));
        ref[1][i] = q1_f32_to_bf16(fabsf(x[i]));
        ref[2][i] = q1_f32_to_bf16(fmaxf(0, x[i]));
        ref[3][i] = q1_f32_to_bf16(fmaxf(fabsf(x[i]), y[i]));
        ref[4][i] = q1_f32_to_bf16(-x[i] + y[i]);
        ref[5][i] = q1_f32_to_bf16(fabsf(x[i]) + y[i]);
    }
    const uint16_t prog[] = {
        q1_v4_uop_vld(0, 0, 0, 1), q1_v4_uop_vld(1, 0, 0, 1),
        q1_v4_uop_r(Q1_V4_UOP_VMIN, 2, 0, 1, 0), q1_v4_uop_vst(2, 2, 0, 1),
        q1_v4_uop_r(Q1_V4_UOP_VABS, 2, 0, 0, 0), q1_v4_uop_vst(2, 2, 0, 1),
        q1_v4_uop_r(Q1_V4_UOP_VRELU, 2, 0, 0, 0), q1_v4_uop_vst(2, 2, 0, 1),
        q1_v4_uop_r(Q1_V4_UOP_VMAX, 2, 0, 1, Q1_V4_VFLG_ABS_A), q1_v4_uop_vst(2, 2, 0, 1),
        q1_v4_uop_r(Q1_V4_UOP_VADD, 2, 0, 1, Q1_V4_VFLG_NEG_A), q1_v4_uop_vst(2, 2, 0, 1),
        q1_v4_uop_r(Q1_V4_UOP_VADD, 2, 0, 1, Q1_V4_VFLG_ABS_A | Q1_V4_VFLG_NEG_A),
        q1_v4_uop_vst(2, 2, 0, 1), q1_v4_uop_halt()
    };
    Q1_V4VpuCfg cfg = { .inner_step = { 1, 0, 1 } };
    check_vpu_words(drv, cmd_mem, "[4e] VMIN/VABS/VRELU and ABS_A/NEG_A", input, 2,
                    &cfg, prog, sizeof prog / sizeof *prog, ref, 6);
}

/* 穿插不同延迟的写回，程序本身不插 NOP。用精确可表示的数逐字节检查。 */
static void test_vpu_pipeline(Q1_Driver drv, Q1_DrvMem cmd_mem) {
    uint16_t input[3][8], ref[6][8];
    for (int i = 0; i < 8; i++) {
        float x = (float)(i + 1);
        input[0][i] = q1_f32_to_bf16(x);
        input[1][i] = q1_f32_to_bf16(-x);
        input[2][i] = q1_f32_to_bf16(64 + x);
        ref[0][i] = q1_f32_to_bf16(x + x);
        ref[1][i] = q1_f32_to_bf16(x * x);
        ref[2][i] = input[1][i];
        ref[3][i] = q1_f32_to_bf16(64 + x - x * x);
        ref[4][i] = q1_f32_to_bf16(ldexpf(x, i + 1));
        ref[5][i] = q1_f32_to_bf16(ldexpf(x, -i - 1));
    }
    const uint16_t prog[] = {
        q1_v4_uop_vld(0, 0, 0, 1),
        q1_v4_uop_r(Q1_V4_UOP_VADD, 1, 0, 0, 0),
        q1_v4_uop_r(Q1_V4_UOP_VMUL, 2, 0, 0, 0),
        q1_v4_uop_vld(3, 0, 0, 1), /* 目的不同，但返回拍与前两条 ALU 冲突 */
        q1_v4_uop_vst(1, 2, 0, 1),
        q1_v4_uop_vst(2, 2, 0, 1),
        q1_v4_uop_vst(3, 2, 0, 1),
        q1_v4_uop_r(Q1_V4_UOP_VMUL, 1, 0, 3, 0),
        q1_v4_uop_vld(1, 0, 0, 1), /* 同目的 WAW，VFMA 还要读到刚加载的 v1 */
        q1_v4_uop_r(Q1_V4_UOP_VFMA, 1, 0, 3, 0),
        q1_v4_uop_vst(1, 2, 0, 1),
        /* 连续两组 PREP/LD，第二组不得覆盖尚在流水中的第一组指数。 */
        q1_v4_uop_r(Q1_V4_UOP_VEXP2_PREP, 1, 0, 0, 0),
        q1_v4_uop_r(Q1_V4_UOP_VLDEXP, 2, 0, 0, 0),
        q1_v4_uop_r(Q1_V4_UOP_VEXP2_PREP, 3, 3, 0, 0),
        q1_v4_uop_r(Q1_V4_UOP_VLDEXP, 0, 0, 0, 0),
        q1_v4_uop_vst(2, 2, 0, 1),
        q1_v4_uop_vst(0, 2, 0, 1),
        q1_v4_uop_halt()
    };
    Q1_V4VpuCfg cfg = { .inner_step = { 1, 0, 1 } };
    check_vpu_words(drv, cmd_mem, "[4g] VPU writeback conflicts, VFMA and exponent pairs",
                    input[0], 3, &cfg, prog, sizeof prog / sizeof *prog, ref, 6);
}

static void test_vpu_quant_bytes(Q1_Driver drv, Q1_DrvMem cmd_mem, uint32_t dual) {
    /* 单行 G128 两次拼包，双行 G64 四次拼包。每行一个头字、两个数据字。 */
    const float x[] = {
        -128, -127.5f, -127, -126.5f, -2.5f, -1.5f, -0.5f, -0.25f,
        0, 0.25f, 0.5f, 1.5f, 2.5f, 126.5f, 127.5f, 128
    };
    uint16_t input[64];
    uint8_t ref[2][48] = { 0 };
    const float scales[2][2] = { { 0.25f, 0.5f }, { 1, 2 } };
    for (uint32_t r = 0; r <= dual; r++) {
        for (uint32_t g = 0; g <= dual; g++) {
            uint16_t bits = q1_f32_to_bf16(scales[r][g]);
            ref[r][2*g] = (uint8_t)bits;
            ref[r][2*g+1] = (uint8_t)(bits >> 8);
        }
        for (uint32_t i = 0; i < 32; i++) {
            float v = i < 16 ? x[(i + 5*r) % 16] : (float)(i + r * 32);
            input[dual ? (i / 4) * 8 + r * 4 + i % 4 : i] = q1_f32_to_bf16(v);
            ref[r][16+i] = (uint8_t)(int)fmaxf(-127, fminf(127, roundf(v)));
        }
    }
    Q1_V4VpuCfg cfg = {
        .dual_row = dual, .g64 = dual, .inner_step = { 1, 0, 1 },
        .row1_stride = 3, .half_offset = { 0, 0, 3 },
        .imm0 = q1_f32_to_bf16(scales[0][0]), .imm1 = q1_f32_to_bf16(scales[0][1])
    };
    uint16_t prog[24];
    uint32_t len = 0;
    prog[len++] = q1_v4_uop_r(Q1_V4_UOP_SALU, 0, Q1_V4_SSRC_ZERO, Q1_V4_SSRC_IMM0, Q1_V4_SALU_MOV_B);
    if (dual) {
        prog[len++] = q1_v4_uop_r(Q1_V4_UOP_SALU, 1, Q1_V4_SSRC_ZERO, Q1_V4_SSRC_IMM1, Q1_V4_SALU_MOV_B);
        prog[len++] = q1_v4_uop_r(Q1_V4_UOP_SALU, 2, Q1_V4_SSRC_ZERO, Q1_V4_SSRC_ONE, Q1_V4_SALU_MOV_B);
        prog[len++] = q1_v4_uop_r(Q1_V4_UOP_SALU, 3, Q1_V4_SSRC_ONE, Q1_V4_SSRC_ONE, Q1_V4_SALU_ADD);
        prog[len++] = q1_v4_uop_vquant_st(2, 2, 1, 1, 0);
    }
    prog[len++] = q1_v4_uop_vquant_st(0, 2, 1, 0, 1);
    uint32_t words = dual ? 8 : 4;
    for (uint32_t i = 0; i < words; i++) {
        prog[len++] = q1_v4_uop_vld(0, 0, 0, 1);
        prog[len++] = q1_v4_uop_vquant_st(0, 2, 0, 0, 1);
    }
    prog[len++] = q1_v4_uop_halt();
    check_vpu_words(drv, cmd_mem, dual ? "[4f] dual Q8 G64" : "[4f] single Q8 G128",
                    input, words, &cfg, prog, len, ref, dual ? 6 : 3);
}

/* ---------------- 测试 5：错误码 (0x1C) 与 DRAIN 自动恢复 ---------------- */

static void expect_fault(Q1_Driver drv, Q1_DrvMem cmd_mem, CmdStream* cs,
                         const char* name, uint32_t expected) {
    Q1_Status st = cs_submit(drv, cmd_mem, cs, NULL);
    uint32_t err = Q1_DrvLastError(drv);
    if (st != Q1_EIO || err != expected) {
        fprintf(stderr, "FAIL %s: status=%d hw_err=0x%x expected=0x%x\n",
                name, (int)st, err, expected);
        exit(1);
    }
    /* 在同一连接上立即重提，检查引擎可退休且旧错误已清除。 */
    cs_init(cs);
    for (uint32_t q = 0; q < 4; q++)
        cs_push(cs, q1_v4_insn_sync(q, 0, 0));
    cs_push(cs, q1_v4_insn_finish());
    CHECK(cs_submit(drv, cmd_mem, cs, NULL) == Q1_OK);
    CHECK(Q1_DrvLastError(drv) == 0);
    printf("PASS [5] %s (hw_err=0x%x) + recovery\n", name, err);
}

static void read_load_progress(Q1_Driver drv, uint64_t* active, uint64_t* waiting) {
    Q1_PerfCounter counters[16];
    size_t count;
    CHECK(Q1_DrvPerfRead(drv, counters, 16, &count) == Q1_OK && count == 13);
    const Q1_PerfCounter* a = Q1_PerfFindCounter(counters, count, "load_active");
    const Q1_PerfCounter* w = Q1_PerfFindCounter(counters, count, "load_wait_dma");
    CHECK(a && w);
    *active = a->value;
    *waiting = w->value;
}

static void test_error_and_recovery(Q1_Driver drv, Q1_DrvMem cmd_mem) {
    CmdStream cs;
    const uint32_t addr = (uint32_t)Q1_DrvMemPhyAddr(cmd_mem);
    const uint16_t halt[] = { q1_v4_uop_halt(), q1_v4_uop_halt() };
    const struct {
        const char* name;
        Q1_V4Insn insn;
        uint32_t error;
    } cases[] = {
        { "early FINISH", q1_v4_insn_finish(), Q1_V4_ERR_DECODE },
        { "unknown opcode", q1_v4_insn_header(0, 0, 0), Q1_V4_ERR_DECODE },
        { "unaligned LOAD", q1_v4_insn_load(0, 0, Q1_V4_LD_VSP, 0, 0, 0, addr+1, 0, 1, 1),
          Q1_V4_ERR_LOAD_FAULT },
        { "Wgt Scale overflow", q1_v4_insn_load(0, 0, Q1_V4_LD_WGT, 0, Q1_V4_WGT_SUB_SCALE,
                                                63, addr, 0, 1, 2), Q1_V4_ERR_LOAD_FAULT },
        { "Wgt TQ1 overflow", q1_v4_insn_load(0, 0, Q1_V4_LD_WGT, 0, Q1_V4_WGT_SUB_TQ1_PACKED,
                                              511, addr, 0, 1, 2), Q1_V4_ERR_LOAD_FAULT },
        { "Wgt reserved fmt", q1_v4_insn_load(0, 0, Q1_V4_LD_WGT, 0, 3u,
                                              0, addr, 0, 1, 1), Q1_V4_ERR_LOAD_FAULT },
        { "STORE past VSP", q1_v4_insn_store(0, 0, 0, Q1_V4_VSP_DEPTH-1, addr, 0, 1, 17),
          Q1_V4_ERR_STORE_FAULT },
        { "empty STORE", q1_v4_insn_store(0, 0, 0, 0, addr, 0, 1, 0), Q1_V4_ERR_STORE_FAULT },
        { "PROG past IMEM", q1_v4_insn_vpu_prog(0, 0, 127, 2, halt), Q1_V4_ERR_VPU_FAULT },
        { "conflicting codebook", q1_v4_insn_set_codebook(0, 0, 1, 0, 0, 0x10001, 0, 0),
          Q1_V4_ERR_COMP_FAULT }
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        cs_init(&cs);
        cs_push(&cs, cases[i].insn);
        cs_push(&cs, q1_v4_insn_finish());
        expect_fault(drv, cmd_mem, &cs, cases[i].name, cases[i].error);
    }

    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_sync(Q1_V4_Q_LOAD, 0, 0));
    expect_fault(drv, cmd_mem, &cs, "missing FINISH", Q1_V4_ERR_DECODE);
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_header(Q1_V4_OP_FINISH, 0, 1));
    expect_fault(drv, cmd_mem, &cs, "masked FINISH", Q1_V4_ERR_DECODE);

    const struct { const char* name; uint32_t fmt, group; } invalid[] = {
        { "Q1 G64", Q1_V4_W_Q1, Q1_V4_WG_64 }, { "Q1 G32", Q1_V4_W_Q1, Q1_V4_WG_32 },
        { "TQ1 G64", Q1_V4_W_TQ1, Q1_V4_WG_64 }, { "TQ1 G32", Q1_V4_W_TQ1, Q1_V4_WG_32 },
        { "W2 G32", Q1_V4_W_W2, Q1_V4_WG_32 }, { "I8 G32", Q1_V4_W_I8, Q1_V4_WG_32 },
        { "reserved format", 5, Q1_V4_WG_128 }, { "reserved group", Q1_V4_W_4B, 3 }
    };
    for (size_t i = 0; i < sizeof invalid / sizeof *invalid; i++) {
        Q1_V4GemmParams bad = { .fmt = invalid[i].fmt, .w_grp = invalid[i].group,
                                .m = 4, .n = 8, .k = 1, .k_stride = 1, .row_stride = 1 };
        cs_init(&cs);
        /* 先装合法码本，避免因缺少码本而误判分组检查通过。 */
        if (bad.fmt == Q1_V4_W_W2 || bad.fmt == Q1_V4_W_4B)
            cs_push(&cs, q1_v4_insn_set_codebook(0, 0, 1, 0, 0, 1, 0, 0));
        cs_push(&cs, q1_v4_insn_gemm(0, 0, &bad));
        cs_push(&cs, q1_v4_insn_finish());
        expect_fault(drv, cmd_mem, &cs, invalid[i].name, Q1_V4_ERR_COMP_FAULT);
    }

    for (int partial = 0; partial <= 1; partial++) {
        const uint16_t prog[] = {
            q1_v4_uop_r(Q1_V4_UOP_SALU, 0, Q1_V4_SSRC_ZERO, Q1_V4_SSRC_ONE, Q1_V4_SALU_MOV_B),
            q1_v4_uop_r(Q1_V4_UOP_VADD, 0, Q1_V4_VSRC_S(0), Q1_V4_VSRC_S(0), 0),
            partial ? q1_v4_uop_vquant_st(0, 2, 0, 0, 0)
                    : q1_v4_uop_r(Q1_V4_UOP_VEXP2_PREP, 1, 0, 0, 0),
            q1_v4_uop_halt()
        };
        Q1_V4VpuCfg cfg = { 0 };
        Q1_V4VpuExec ex = { 0 };
        cs_init(&cs);
        cs_push_vpu_prog(&cs, 0, 0, 0, prog, sizeof prog / sizeof *prog);
        cs_push(&cs, q1_v4_insn_vpu_cfg(0, 0, &cfg));
        cs_push(&cs, q1_v4_insn_vpu_exec(0, 0, &ex));
        cs_push(&cs, q1_v4_insn_finish());
        expect_fault(drv, cmd_mem, &cs, partial ? "HALT with half Q8" : "HALT with pending exponent",
                     Q1_V4_ERR_VPU_FAULT);
    }

    cs_init(&cs);
    for (unsigned i = 0; i < 256; i++)
        cs_push(&cs, q1_v4_insn_sync(Q1_V4_Q_LOAD, 0, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_COMP)));
    cs_push(&cs, q1_v4_insn_finish());
    expect_fault(drv, cmd_mem, &cs, "semaphore overflow", Q1_V4_ERR_SEM_OVERFLOW);

    /* 发起长 LOAD 后在独立队列触发故障，排空后复用相同的 VSP Bank 做数据回环。 */
    uint64_t active, waiting, active_after, waiting_after;
    read_load_progress(drv, &active, &waiting);
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_load(0, 0, Q1_V4_LD_VSP, 0, 0, 0, addr, 0, 1, 256));
    for (unsigned i = 0; i < 8; i++)
        cs_push(&cs, q1_v4_insn_sync(Q1_V4_Q_VPU, 0, 0));
    cs_push(&cs, q1_v4_insn_vpu_prog(0, 0, 127, 2, halt));
    cs_push(&cs, q1_v4_insn_finish());
    expect_fault(drv, cmd_mem, &cs, "VPU fault during LOAD", Q1_V4_ERR_VPU_FAULT);
    read_load_progress(drv, &active_after, &waiting_after);
    /* 高延迟 DDR 下可能仍在等待首拍。恢复用的 SYNC 不产生数据拍。 */
    CHECK(active_after > active || waiting_after > waiting);
    CHECK(active_after - active < 256);
    test_vsp_load_store_loopback(drv, cmd_mem);
}

/* ---------------- 主入口：校验 DrvInfo + 全部测试 + 13 项 Perf 计数器 ---------------- */

int main(void) {
    Q1_Driver drv = NULL;
    CHECK(Q1_DrvOpen(0u, &drv) == Q1_OK);

    Q1_DrvInfo info;
    CHECK(Q1_DrvGetInfo(drv, &info) == Q1_OK);
    CHECK(info.hw_id      == Q1_HW_ID_V4);
    CHECK(info.insn_bytes == 16u);
    CHECK(info.dma_align  == 16u);
    printf("Detected Q1-NPU v4 (hw_id=0x%08x, insn=%uB, align=%uB, tile=%ux%ux%u)\n",
           info.hw_id, info.insn_bytes, info.dma_align,
           info.tile_m, info.tile_n, info.tile_k);

    CHECK(Q1_DrvPerfReset(drv) == Q1_OK);

    Q1_DrvMem cmd_mem = NULL;
    CHECK(Q1_DrvMemAlloc(drv, MAX_STREAM_INSNS * sizeof(Q1_V4Insn), &cmd_mem) == Q1_OK);

    test_vsp_load_store_loopback(drv, cmd_mem);
    test_all_gemm_formats(drv, cmd_mem);
    test_decode_1d_gemm(drv, cmd_mem);
    test_vpu_pwl(drv, cmd_mem, 1);
    test_vpu_pwl(drv, cmd_mem, 0);
    test_vpu_rmsnorm(drv, cmd_mem);
    test_vpu_softmax(drv, cmd_mem);
    test_vpu_quant_to_act_gemm(drv, cmd_mem);
    test_vpu_vector_ops(drv, cmd_mem);
    test_vpu_quant_bytes(drv, cmd_mem, 0);
    test_vpu_quant_bytes(drv, cmd_mem, 1);
    test_vpu_pipeline(drv, cmd_mem);
    test_error_and_recovery(drv, cmd_mem);

    Q1_PerfCounter counters[16];
    size_t count = 0u;
    CHECK(Q1_DrvPerfRead(drv, counters, 16u, &count) == Q1_OK);
    CHECK(count == 13u);
    const Q1_PerfCounter* c_cyc   = Q1_PerfFindCounter(counters, count, "cycles");
    const Q1_PerfCounter* c_ret   = Q1_PerfFindCounter(counters, count, "insn_retired");
    const Q1_PerfCounter* c_load  = Q1_PerfFindCounter(counters, count, "load_active");
    const Q1_PerfCounter* c_comp  = Q1_PerfFindCounter(counters, count, "comp_active");
    const Q1_PerfCounter* c_vpu   = Q1_PerfFindCounter(counters, count, "vpu_active");
    const Q1_PerfCounter* c_store = Q1_PerfFindCounter(counters, count, "store_active");
    CHECK(c_cyc   && c_cyc->value   > 0u);
    CHECK(c_ret   && c_ret->value   > 0u);
    CHECK(c_load  && c_load->value  > 0u);
    CHECK(c_comp  && c_comp->value  > 0u);
    CHECK(c_vpu   && c_vpu->value   > 0u);
    CHECK(c_store && c_store->value > 0u);

    printf("v4 HW Perf Counters (%zu):", count);
    for (size_t i = 0u; i < count; i++)
        printf(" %s=%" PRIu64, counters[i].name, counters[i].value);
    printf("\n");

    CHECK(Q1_DrvPerfReset(drv) == Q1_OK);
    CHECK(Q1_DrvPerfRead(drv, counters, 16u, &count) == Q1_OK);
    for (size_t i = 0u; i < count; i++)
        CHECK(counters[i].value == 0u);

    Q1_DrvMemFree(cmd_mem);
    CHECK(Q1_DrvClose(drv) == Q1_OK);
    printf("ALL PASS: Q1-NPU v4 smoke test suite succeeded!\n");
    return 0;
}
