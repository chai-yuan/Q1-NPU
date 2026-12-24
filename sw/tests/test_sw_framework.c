/*
 * test_sw_framework.c —— Q1-NPU 软件栈框架单元测试（纯软件，零硬件/仿真依赖）。
 *
 * 覆盖范围：
 * 1. driver/：Q1_DrvGetOps() 虚表完整性检查；
 * 2. util/q1-fp：FP16 / BF16 精确位转换；
 * 3. util/q1-quant：格式 Trait 表查询、字节数校验、行反量化、
 *    Q1_0 (LUT4 / LUT8) 与浮点权重混合精度线性层 + 后处理精度验证；
 * 4. util/q1-gguf：合成 GGUF v3 读写闭环（含元数据 + 混合格式张量）；
 * 5. model/：动态加载全部推理包 .so，校验 ABI 版本、任务类型与 required_hw_id 契约。
 */

#define _POSIX_C_SOURCE 200809L

#include "../driver/q1-driver.h"
#include "../isa/v4/q1-v4-cmd.h"
#include "../isa/v4/q1-v4-fmt.h"
#include "../model/img2img.h"
#include "../model/llm.h"
#include "../util/q1-format.h"
#include "../util/q1-fp.h"
#include "../util/q1-gguf.h"
#include "../util/q1-imgio.h"
#include "../util/q1-soft-linear.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

/* ---------------- 1. 驱动虚表完整性 ---------------- */

static void test_driver_ops(void) {
    const Q1_DrvOps* ops = Q1_DrvGetOps();
    CHECK(ops != NULL);
    CHECK(ops->get_info != NULL);
    CHECK(ops->mem_alloc != NULL);
    CHECK(ops->mem_free != NULL);
    CHECK(ops->mem_ptr != NULL);
    CHECK(ops->mem_phy_addr != NULL);
    CHECK(ops->mem_size != NULL);
    CHECK(ops->mem_sync != NULL);
    CHECK(ops->submit != NULL);
    CHECK(ops->perf_read != NULL);
    CHECK(ops->perf_reset != NULL);
    CHECK(ops->submit_ns != NULL);
    CHECK(ops->submit_ns(NULL) == 0u);
    CHECK(ops->last_error != NULL);
    CHECK(ops->last_error(NULL) == 0u);
    printf("[PASS] driver ops table\n");
}

/* ---------------- 2. FP16 / BF16 转换 ---------------- */

static void test_fp_conv(void) {
    const float vals[] = { 0.0f, -0.0f, 1.0f, -2.5f, 0.125f, 42.25f, -128.0f };
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
        float f = vals[i];
        float fh = q1_fp16_to_f32(q1_f32_to_fp16(f));
        float fb = q1_bf16_to_f32(q1_f32_to_bf16(f));
        CHECK(fabsf(fh - f) <= 1e-3f);
        CHECK(fabsf(fb - f) <= 0.5f);
    }
    printf("[PASS] util/q1-fp conversions\n");
}

/* ---------------- 3. util/q1-quant Trait 表与纯软线性层 ---------------- */

static void fill_q1_0_matrix(uint8_t* dst, uint32_t N, uint32_t K, uint32_t seed) {
    uint32_t groups = K / 128u;
    uint32_t s = seed;
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t g = 0; g < groups; g++) {
            uint8_t* blk = dst + ((size_t)n * groups + g) * 18u;
            s = s * 1664525u + 1013904223u;
            float scale = 0.05f + 0.01f * (float)((s >> 16) & 0x1Fu);
            uint16_t hs = q1_f32_to_fp16(scale);
            blk[0] = (uint8_t)(hs & 0xFFu);
            blk[1] = (uint8_t)(hs >> 8);
            for (uint32_t b = 0; b < 16u; b++) {
                s = s * 1664525u + 1013904223u;
                blk[2u + b] = (uint8_t)(s >> 24);
            }
        }
    }
}

static void ref_q1_0_linear(const uint8_t* raw_q1, uint32_t M, uint32_t N, uint32_t K,
                            const float* x, const float* bias, Q1_SoftAct act,
                            Q1_SoftFuse fuse, const float* aux, float* y) {
    uint32_t groups = K / 128u;
    float* w_row = malloc((size_t)K * sizeof(float));
    int8_t* x_q = malloc((size_t)K * sizeof(int8_t));
    float* x_s = malloc((size_t)groups * sizeof(float));
    CHECK(w_row && x_q && x_s);

    for (uint32_t m = 0; m < M; m++) {
        const float* xm = x + (size_t)m * K;
        for (uint32_t g = 0; g < groups; g++) {
            float absmax = 0.0f;
            for (uint32_t i = 0; i < 128u; i++) {
                float a = fabsf(xm[g * 128u + i]);
                if (a > absmax) absmax = a;
            }
            if (!(absmax > 0.0f)) {
                memset(x_q + g * 128u, 0, 128u);
                x_s[g] = 0.0f;
            } else {
                x_s[g] = absmax / 127.0f;
                float inv = 127.0f / absmax;
                for (uint32_t i = 0; i < 128u; i++) {
                    int32_t qi = (int32_t)(xm[g * 128u + i] * inv);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    x_q[g * 128u + i] = (int8_t)qi;
                }
            }
        }

        for (uint32_t n = 0; n < N; n++) {
            const uint8_t* wn = raw_q1 + (size_t)n * groups * 18u;
            float acc = 0.0f;
            for (uint32_t g = 0; g < groups; g++) {
                const uint8_t* blk = wn + (size_t)g * 18u;
                uint16_t hs = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                float ws = q1_fp16_to_f32(hs);
                int32_t dot = 0;
                for (uint32_t i = 0; i < 128u; i++) {
                    int sgn = ((blk[2u + (i >> 3)] >> (i & 7u)) & 1u) ? 1 : -1;
                    dot += sgn * (int32_t)x_q[g * 128u + i];
                }
                acc += ((float)dot * ws) * x_s[g];
            }
            if (bias) acc += bias[n];
            if (act == Q1_SOFT_ACT_SILU)
                acc = acc / (1.0f + expf(-acc));
            else if (act == Q1_SOFT_ACT_GELU)
                acc = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865475244f));
            else if (act == Q1_SOFT_ACT_RELU)
                acc = acc > 0.0f ? acc : 0.0f;
            if (fuse == Q1_SOFT_FUSE_ADD && aux)
                acc += aux[(size_t)m * N + n];
            else if (fuse == Q1_SOFT_FUSE_MUL && aux)
                acc *= aux[(size_t)m * N + n];
            y[(size_t)m * N + n] = acc;
        }
    }
    free(w_row);
    free(x_q);
    free(x_s);
}

static void test_format_and_soft_linear(void) {
    /* Trait 查询与字节数计算 */
    const Q1_FormatInfo* qi = Q1_FormatFind(Q1_GGUF_TYPE_Q1_0);
    CHECK(qi != NULL && qi->group_size == 128u && qi->block_bytes == 18u && qi->is_quant == 1);
    CHECK(Q1_FormatFind(Q1_GGUF_TYPE_F32) != NULL);
    CHECK(Q1_FormatFind(Q1_GGUF_TYPE_F16) != NULL);
    CHECK(Q1_FormatFind(Q1_GGUF_TYPE_BF16) != NULL);
    CHECK(Q1_FormatFind(Q1_GGUF_TYPE_Q4_0) != NULL && Q1_FormatFind(Q1_GGUF_TYPE_Q4_0)->block_bytes == 18u);
    CHECK(Q1_FormatFind(Q1_GGUF_TYPE_Q8_0) != NULL && Q1_FormatFind(Q1_GGUF_TYPE_Q8_0)->block_bytes == 34u);
    CHECK(Q1_FormatFind(Q1_GGUF_TYPE_MXFP4) != NULL && Q1_FormatFind(Q1_GGUF_TYPE_MXFP4)->block_bytes == 17u);
    CHECK(Q1_FormatFind(Q1_GGUF_TYPE_TQ1_0) != NULL && Q1_FormatFind(Q1_GGUF_TYPE_TQ1_0)->block_bytes == 54u);
    CHECK(Q1_FormatFind(Q1_GGUF_TYPE_PTQ1_0) != NULL && Q1_FormatFind(Q1_GGUF_TYPE_PTQ1_0)->block_bytes == 28u);
    CHECK(Q1_FormatFind(9999u) == NULL);

    size_t row_bytes = 0u;
    CHECK(Q1_FormatRowBytes(Q1_GGUF_TYPE_Q1_0, 256u, &row_bytes) == Q1_OK && row_bytes == 36u);
    CHECK(Q1_FormatRowBytes(Q1_GGUF_TYPE_Q1_0, 100u, &row_bytes) == Q1_EINVAL);
    CHECK(Q1_FormatRowBytes(Q1_GGUF_TYPE_Q4_0, 128u, &row_bytes) == Q1_OK && row_bytes == 72u);
    CHECK(Q1_FormatRowBytes(Q1_GGUF_TYPE_PTQ1_0, 128u, &row_bytes) == Q1_OK && row_bytes == 28u);
    CHECK(Q1_FormatRowBytes(9999u, 128u, &row_bytes) == Q1_ENOTSUP);

    /* Q1_0 行反量化检验 */
    uint8_t q1_blk[18];
    uint16_t hs = q1_f32_to_fp16(0.5f);
    q1_blk[0] = (uint8_t)(hs & 0xFFu);
    q1_blk[1] = (uint8_t)(hs >> 8);
    for (uint32_t b = 0; b < 16u; b++) q1_blk[2u + b] = 0xAAu; /* 奇数位 +1, 偶数位 -1 */
    float deq[128];
    CHECK(Q1_FormatDequantRow(Q1_GGUF_TYPE_Q1_0, q1_blk, deq, 128u) == Q1_OK);
    for (uint32_t i = 0; i < 128u; i++)
        CHECK(fabsf(deq[i] - ((i & 1u) ? 0.5f : -0.5f)) < 1e-6f);

    /* Q4_0 行反量化检验（拆半字节 lo=0..15, hi=16..31） */
    uint8_t q4_blk[18];
    q4_blk[0] = (uint8_t)(hs & 0xFFu);
    q4_blk[1] = (uint8_t)(hs >> 8);
    for (uint32_t j = 0; j < 16u; j++)
        q4_blk[2u + j] = (uint8_t)((((j + 8u) & 0xFu)) | ((((15u - j)) & 0xFu) << 4));
    float deq32[32];
    CHECK(Q1_FormatDequantRow(Q1_GGUF_TYPE_Q4_0, q4_blk, deq32, 32u) == Q1_OK);
    for (uint32_t j = 0; j < 16u; j++) {
        float exp_lo = (float)((int)((j + 8u) & 0xFu) - 8) * 0.5f;
        float exp_hi = (float)((int)((15u - j) & 0xFu) - 8) * 0.5f;
        CHECK(fabsf(deq32[j] - exp_lo) < 1e-6f);
        CHECK(fabsf(deq32[j + 16u] - exp_hi) < 1e-6f);
    }

    /* PTQ1_0 / TQ1_0 暂未开放反量化（等待真实模型文件验证），应 Fail-Fast 返回 Q1_ENOTSUP */
    uint8_t dummy_ptq[28] = {0};
    CHECK(Q1_FormatDequantRow(Q1_GGUF_TYPE_PTQ1_0, dummy_ptq, deq, 128u) == Q1_ENOTSUP);

    /* 分别覆盖 N=16 (LUT4 路径) 与 N=40 (LUT8 路径) + bias + SiLU + ADD + V3_RTZ 精确对拍 */
    const uint32_t test_ns[] = { 16u, 40u };
    Q1_SoftScratch scratch;
    memset(&scratch, 0, sizeof scratch);

    for (size_t ti = 0; ti < 2u; ti++) {
        uint32_t M = 3u, N = test_ns[ti], K = 256u;
        size_t w_bytes = (size_t)N * (K / 128u) * 18u;
        uint8_t* raw_w = malloc(w_bytes);
        float* x       = malloc((size_t)M * K * sizeof(float));
        float* bias    = malloc((size_t)N * sizeof(float));
        float* aux     = malloc((size_t)M * N * sizeof(float));
        float* y_got   = malloc((size_t)M * N * sizeof(float));
        float* y_ref   = malloc((size_t)M * N * sizeof(float));
        CHECK(raw_w && x && bias && aux && y_got && y_ref);

        fill_q1_0_matrix(raw_w, N, K, 1234u + (uint32_t)ti);
        for (uint32_t i = 0; i < M * K; i++) x[i] = sinf((float)i * 0.13f);
        for (uint32_t i = 0; i < N; i++)     bias[i] = 0.02f * (float)i - 0.3f;
        for (uint32_t i = 0; i < M * N; i++) aux[i] = cosf((float)i * 0.07f);

        Q1_SoftWeight w;
        CHECK(Q1_SoftWeightInit(&w, Q1_GGUF_TYPE_Q1_0, K, N, raw_w, w_bytes) == Q1_OK);

        Q1_SoftPostOp post = {
            .bias = bias, .act = Q1_SOFT_ACT_SILU, .fuse = Q1_SOFT_FUSE_ADD,
            .aux = aux, .aux_stride = (size_t)N * sizeof(float),
            .act_quant = Q1_ACT_QUANT_Q8_G128, .quant_mode = Q1_SOFT_QMODE_V3_RTZ
        };
        Q1_Perf perf;
        memset(&perf, 0, sizeof perf);
        CHECK(Q1_SoftLinear(&scratch, &w, x, Q1_DTYPE_F32, (size_t)K * sizeof(float),
                            y_got, Q1_DTYPE_F32, (size_t)N * sizeof(float),
                            M, &post, &perf) == Q1_OK);
        CHECK(perf.matmul_ops == 1u);
        CHECK(perf.logical_macs == (uint64_t)M * N * K);

        ref_q1_0_linear(raw_w, M, N, K, x, bias, Q1_SOFT_ACT_SILU, Q1_SOFT_FUSE_ADD, aux, y_ref);
        for (uint32_t i = 0; i < M * N; i++)
            CHECK(fabsf(y_got[i] - y_ref[i]) < 1e-4f);

        /* 验证解耦激活模式：Q1_0 权重搭配 Q8_G64 与 NONE (纯浮点参考) 均可正常执行 */
        Q1_SoftPostOp post_g64 = { .act_quant = Q1_ACT_QUANT_Q8_G64 };
        Q1_SoftPostOp post_fp  = { .act_quant = Q1_ACT_QUANT_NONE };
        CHECK(Q1_SoftLinear(&scratch, &w, x, Q1_DTYPE_F32, 0u, y_got, Q1_DTYPE_F32, 0u, M, &post_g64, NULL) == Q1_OK);
        CHECK(Q1_SoftLinear(&scratch, &w, x, Q1_DTYPE_F32, 0u, y_got, Q1_DTYPE_F32, 0u, M, &post_fp,  NULL) == Q1_OK);

        Q1_SoftWeightFree(&w);
        free(raw_w); free(x); free(bias); free(aux); free(y_got); free(y_ref);
    }

    /* 混合精度验证：BF16 权重通过同一套 Q1_SoftWeight / Q1_SoftLinear 执行 */
    {
        uint32_t M = 2u, N = 5u, K = 8u;
        uint16_t w_bf16[40];
        float x[16], y_got[10];
        for (uint32_t i = 0; i < 40u; i++) w_bf16[i] = q1_f32_to_bf16((float)((int)i - 20) * 0.25f);
        for (uint32_t i = 0; i < 16u; i++) x[i] = (float)((int)i - 8) * 0.5f;

        Q1_SoftWeight w;
        CHECK(Q1_SoftWeightInit(&w, Q1_GGUF_TYPE_BF16, K, N, w_bf16, sizeof w_bf16) == Q1_OK);
        CHECK(Q1_SoftLinear(&scratch, &w, x, Q1_DTYPE_F32, (size_t)K * sizeof(float),
                            y_got, Q1_DTYPE_F32, (size_t)N * sizeof(float),
                            M, NULL, NULL) == Q1_OK);
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t n = 0; n < N; n++) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < K; k++)
                    ref += x[m * K + k] * q1_bf16_to_f32(w_bf16[n * K + k]);
                CHECK(fabsf(y_got[m * N + n] - ref) < 1e-5f);
            }
        }
        Q1_SoftWeightFree(&w);
    }

    Q1_SoftScratchFree(&scratch);
    printf("[PASS] util/q1-format & util/q1-soft-linear\n");
}

static void test_v4_fmt_and_cmd(void) {
    const Q1_V4WgtSpec* wq1  = q1_v4_wgt_spec_from_gguf(Q1_GGUF_TYPE_Q1_0);
    const Q1_V4WgtSpec* wq4  = q1_v4_wgt_spec_from_gguf(Q1_GGUF_TYPE_Q4_0);
    const Q1_V4WgtSpec* wmx  = q1_v4_wgt_spec_from_gguf(Q1_GGUF_TYPE_MXFP4);
    const Q1_V4WgtSpec* wkv8 = q1_v4_wgt_spec_kv8(Q1_V4_WG_64);
    CHECK(wq1 && wq1->hw_fmt == Q1_V4_W_Q1 && wq1->max_blocks_bank == 128u);
    CHECK(wq4 && wq4->hw_fmt == Q1_V4_W_4B && wq4->hw_grp == Q1_V4_WG_32 && wq4->codebook == Q1_V4_CB_INT4_Q4);
    CHECK(wmx && wmx->hw_fmt == Q1_V4_W_4B && wmx->scale_bf16 == 1u && wmx->codebook == Q1_V4_CB_MXFP4);
    CHECK(wkv8 && wkv8->hw_fmt == Q1_V4_W_I8 && wkv8->scale_bf16 == 1u);
    CHECK(q1_v4_wgt_spec_from_gguf(Q1_GGUF_TYPE_Q8_0) == NULL); /* G32 W_I8 不可无损映射 */
    CHECK(q1_v4_wgt_spec_kv8(Q1_V4_WG_32) == NULL);

    const Q1_V4ActSpec* a128 = q1_v4_resolve_act_spec(wq1, Q1_ACT_QUANT_AUTO);
    const Q1_V4ActSpec* a64  = q1_v4_resolve_act_spec(wq4, Q1_ACT_QUANT_AUTO);
    const Q1_V4ActSpec* ai8  = q1_v4_act_spec(Q1_ACT_QUANT_I8);
    CHECK(a128 && a128->hw_load_fmt == Q1_V4_ACT_FMT_Q8_G128 && a128->hw_act_g64 == 0u);
    CHECK(a64  && a64->hw_load_fmt == Q1_V4_ACT_FMT_Q8_G64   && a64->hw_act_g64 == 1u);
    CHECK(ai8  && q1_v4_act_row_bytes(ai8, 256u) == 256u && q1_v4_act_row_bytes(a128, 256u) == 288u);

    /* Q1_0 打包与激活打包校验 */
    uint8_t raw_q1[8 * 18];
    fill_q1_0_matrix(raw_q1, 8u, 128u, 99u);
    size_t d_bytes = 0u, s_bytes = 0u;
    CHECK(q1_v4_wgt_tile_bytes(wq1, 128u, 8u, &d_bytes, &s_bytes) == Q1_OK);
    CHECK(d_bytes == 8u * 16u && s_bytes == 16u);
    uint8_t dst_d[8 * 16], dst_s[16];
    CHECK(q1_v4_pack_wgt_tile(wq1, raw_q1, 128u, 8u, 0u, 8u, dst_d, dst_s) == Q1_OK);
    for (uint32_t col = 0u; col < 8u; col++) {
        CHECK(memcmp(dst_d + col * 16u, raw_q1 + col * 18u + 2u, 16u) == 0);
        CHECK(memcmp(dst_s + col * 2u,  raw_q1 + col * 18u,      2u)  == 0);
    }

    float act_f32[128];
    for (uint32_t i = 0; i < 128u; i++) act_f32[i] = (float)((int)i - 64) * 0.05f;
    uint8_t act_q8[144];
    CHECK(q1_v4_pack_act_rows(a64, act_f32, Q1_DTYPE_F32, 0u, act_q8, 0u, 1u, 128u) == Q1_OK);
    CHECK(q1_v4_act_block_valid((const int8_t*)(act_q8 + 16u)));

    /* Q1_V4CmdBuf 自动码本切换、队列计数与粘滞错误检查 */
    Q1_V4CmdBuf cb;
    q1_v4_cmd_init(&cb);
    Q1_V4GemmGeom g = {
        .m = 1u, .n = 8u, .k = 1u, .k_stride = 1u, .row_stride = 1u, .decode_1d = 1u
    };
    q1_v4_cmd_load_act(&cb, 0u, 0u, a128, 0u, 0u, 0x1000u, 0u, 1u, 1u);
    q1_v4_cmd_gemm(&cb, 0u, 0u, wq1, a128, &g); /* Q1_0 不发码本：comp=1 */
    q1_v4_cmd_gemm(&cb, 0u, 0u, wq4, a64,  &g); /* Q4_0 自动插 1 条 SET_CODEBOOK + GEMM：comp=3 */
    q1_v4_cmd_gemm(&cb, 0u, 0u, wq4, a64,  &g); /* 同码本不再重复发：comp=4 */
    q1_v4_cmd_gemm(&cb, 0u, 0u, wmx, a64,  &g); /* 切到 MXFP4 再插 1 条 SET_CODEBOOK + GEMM：comp=6 */
    q1_v4_cmd_finish(&cb);
    CHECK(q1_v4_cmd_status(&cb) == Q1_OK);
    CHECK(cb.q_counts[Q1_V4_Q_LOAD] == 1u);
    CHECK(cb.q_counts[Q1_V4_Q_COMP] == 6u);
    CHECK(cb.q_counts[Q1_V4_Q_STORE] == 1u);
    CHECK((cb.insns[2].lo & 0xFu) == Q1_V4_OP_SET_CODEBOOK);
    CHECK((cb.insns[3].lo & 0xFu) == Q1_V4_OP_GEMM);
    CHECK((cb.insns[5].lo & 0xFu) == Q1_V4_OP_SET_CODEBOOK);

    /* 未对齐 DMA 地址触发粘滞错误 */
    q1_v4_cmd_reset(&cb);
    q1_v4_cmd_load_act(&cb, 0u, 0u, a128, 0u, 0u, 0x1008u, 0u, 1u, 1u);
    CHECK(q1_v4_cmd_status(&cb) == Q1_EINVAL);
    q1_v4_cmd_free(&cb);

    printf("[PASS] isa/v4/q1-v4-fmt & q1-v4-cmd\n");
}

/* ---------------- 4. util/q1-gguf 合成文件闭环 ---------------- */

static void wr_u32(FILE* f, uint32_t v) { CHECK(fwrite(&v, 4, 1, f) == 1); }
static void wr_u64(FILE* f, uint64_t v) { CHECK(fwrite(&v, 8, 1, f) == 1); }
static void wr_str(FILE* f, const char* s) {
    uint64_t len = (uint64_t)strlen(s);
    wr_u64(f, len);
    CHECK(fwrite(s, 1, (size_t)len, f) == (size_t)len);
}

static void test_gguf_roundtrip(void) {
    const char* path = "/tmp/q1_sw_framework_test.gguf";
    FILE* f = fopen(path, "wb");
    CHECK(f != NULL);

    /* GGUF v3 header: magic, version=3, n_tensors=2, n_kv=2 */
    CHECK(fwrite("GGUF", 1, 4, f) == 4);
    wr_u32(f, 3u);
    wr_u64(f, 2u);
    wr_u64(f, 2u);

    /* KV 0: general.architecture = "qwen3" (type 8 = STRING) */
    wr_str(f, "general.architecture");
    wr_u32(f, 8u);
    wr_str(f, "qwen3");

    /* KV 1: test.magic = 42 (type 4 = U32) */
    wr_str(f, "test.magic");
    wr_u32(f, 4u);
    wr_u32(f, 42u);

    /* Tensor 0: norm.weight F32 [4], offset 0 (16 bytes) */
    wr_str(f, "norm.weight");
    wr_u32(f, 1u);
    wr_u64(f, 4u);
    wr_u32(f, Q1_GGUF_TYPE_F32);
    wr_u64(f, 0u);

    /* Tensor 1: proj.weight Q1_0 [128, 2], offset 32 (36 bytes) */
    wr_str(f, "proj.weight");
    wr_u32(f, 2u);
    wr_u64(f, 128u);
    wr_u64(f, 2u);
    wr_u32(f, Q1_GGUF_TYPE_Q1_0);
    wr_u64(f, 32u);

    /* Pad header to 32-byte alignment */
    long cur = ftell(f);
    CHECK(cur > 0);
    size_t pad = (32u - ((size_t)cur & 31u)) & 31u;
    for (size_t i = 0; i < pad; i++) fputc(0, f);

    /* Payload: norm.weight (16B) + 16B pad + proj.weight (36B) */
    const float norm_vals[4] = { 1.0f, 2.0f, -3.5f, 4.25f };
    CHECK(fwrite(norm_vals, sizeof(float), 4, f) == 4);
    uint8_t zeros[16] = {0};
    CHECK(fwrite(zeros, 1, 16, f) == 16);

    uint8_t proj_raw[36];
    fill_q1_0_matrix(proj_raw, 2u, 128u, 77u);
    CHECK(fwrite(proj_raw, 1, sizeof proj_raw, f) == sizeof proj_raw);
    fclose(f);

    Q1_Gguf* g = NULL;
    CHECK(Q1_GgufOpen(path, &g) == Q1_OK);

    const char* arch = NULL;
    uint32_t magic = 0u;
    CHECK(Q1_GgufGetStr(g, "general.architecture", &arch) == Q1_OK && strcmp(arch, "qwen3") == 0);
    CHECK(Q1_GgufGetU32(g, "test.magic", &magic) == Q1_OK && magic == 42u);

    float* got_norm = NULL;
    CHECK(Q1_GgufReadF32Tensor(g, &got_norm, 4u, "norm.weight") == Q1_OK);
    for (int i = 0; i < 4; i++)
        CHECK(got_norm[i] == norm_vals[i]);
    free(got_norm);

    const Q1_GgufTensor* tp = Q1_GgufFindTensor(g, "proj.weight");
    CHECK(tp != NULL && tp->type == Q1_GGUF_TYPE_Q1_0 && tp->bytes == 36u);
    uint8_t got_proj[36];
    CHECK(Q1_GgufReadTensor(g, tp, got_proj, sizeof got_proj) == Q1_OK);
    CHECK(memcmp(got_proj, proj_raw, sizeof proj_raw) == 0);

    Q1_GgufClose(g);
    unlink(path);
    printf("[PASS] util/q1-gguf synthetic roundtrip\n");
}

/* ---------------- 5. 模型推理包 .so ABI 契约校验 ---------------- */

static void check_pkg_so(const char* path,
                         const char* expect_name,
                         const char* expect_family,
                         Q1_TaskKind expect_task,
                         uint32_t expect_hw_id) {
    void* dl = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        fprintf(stderr, "dlopen('%s') failed: %s\n", path, dlerror());
        exit(1);
    }
    void* sym = dlsym(dl, Q1_MODEL_PKG_SYMBOL);
    CHECK(sym != NULL);

    Q1_ModelPkgGetFn fn = NULL;
    memcpy(&fn, &sym, sizeof fn);
    const Q1_ModelPkg* pkg = fn();
    CHECK(pkg != NULL);
    CHECK(pkg->abi_version == Q1_MODEL_ABI_VERSION);
    CHECK(pkg->task_kind == expect_task);
    CHECK(pkg->pkg_name && strcmp(pkg->pkg_name, expect_name) == 0);
    CHECK(pkg->model_family && strcmp(pkg->model_family, expect_family) == 0);
    CHECK(pkg->required_hw_id == expect_hw_id);
    CHECK(pkg->ops != NULL);

    if (expect_task == Q1_TASK_LLM) {
        const Q1_LlmOps* ops = (const Q1_LlmOps*)pkg->ops;
        CHECK(ops->open && ops->close && ops->forward && ops->generate &&
              ops->get_config && ops->get_stats && ops->last_error);
    } else if (expect_task == Q1_TASK_IMG2IMG) {
        const Q1_Img2ImgOps* ops = (const Q1_Img2ImgOps*)pkg->ops;
        CHECK(ops->open && ops->close && ops->run && ops->forward_f32 &&
              ops->get_config && ops->get_stats && ops->last_error);
    }

    dlclose(dl);
}

static void test_model_packages(void) {
    check_pkg_so("build/models/q1_qwen3_soft.so", "qwen3_soft", "qwen3", Q1_TASK_LLM, Q1_HW_ID_SOFT);
    check_pkg_so("build/models/q1_qwen3_q1v3.so", "qwen3_q1v3", "qwen3", Q1_TASK_LLM, Q1_HW_ID_V3);
    check_pkg_so("build/models/q1_qwen3_q1v4.so", "qwen3_q1v4", "qwen3", Q1_TASK_LLM, Q1_HW_ID_V4);
    check_pkg_so("build/models/q1_mae_soft.so",   "mae_soft",   "mae",   Q1_TASK_IMG2IMG, Q1_HW_ID_SOFT);
    printf("[PASS] model plugin .so ABI & platform contracts\n");
}

/* ---------------- 6. q1_qwen3_q1v4 极致 100% CPU 回退对拍 ---------------- */

struct mock_v4_mem {
    void*  ptr;
    size_t size;
};

static Q1_Status mock_v4_get_info(Q1_Driver drv, Q1_DrvInfo* out) {
    (void)drv;
    memset(out, 0, sizeof *out);
    out->hw_id      = Q1_HW_ID_V4;
    out->insn_bytes = 16u;
    out->dma_align  = 16u;
    out->addr_bits  = 32u;
    out->tile_m     = 32u;
    out->tile_n     = 128u;
    out->tile_k     = 128u;
    return Q1_OK;
}

static Q1_Status mock_v4_mem_alloc(Q1_Driver drv, size_t bytes, Q1_DrvMem* out_mem) {
    (void)drv;
    struct mock_v4_mem* m = calloc(1, sizeof *m);
    if (!m) return Q1_ENOMEM;
    m->ptr = calloc(1, bytes ? bytes : 16u);
    if (!m->ptr) { free(m); return Q1_ENOMEM; }
    m->size = bytes;
    *out_mem = (Q1_DrvMem)m;
    return Q1_OK;
}

static void mock_v4_mem_free(Q1_DrvMem mem) {
    struct mock_v4_mem* m = (struct mock_v4_mem*)mem;
    if (!m) return;
    free(m->ptr);
    free(m);
}

static void* mock_v4_mem_ptr(Q1_DrvMem mem) {
    return ((struct mock_v4_mem*)mem)->ptr;
}

static q1_phy_addr_t mock_v4_mem_phy(Q1_DrvMem mem) {
    (void)mem;
    return 0x1000u;
}

static size_t mock_v4_mem_size(Q1_DrvMem mem) {
    return ((struct mock_v4_mem*)mem)->size;
}

static Q1_Status mock_v4_mem_sync(Q1_DrvMem mem, size_t off, size_t bytes, Q1_SyncDir dir) {
    (void)mem; (void)off; (void)bytes; (void)dir;
    return Q1_OK;
}

static Q1_Status mock_v4_submit_forbidden(Q1_Driver drv, Q1_DrvMem mem, size_t off,
                                          uint32_t insns, uint64_t* out_cyc) {
    (void)drv; (void)mem; (void)off; (void)insns; (void)out_cyc;
    return Q1_EIO; /* 100% 极致回退场景下严禁触发任何硬件提交 */
}

static Q1_Status mock_v4_perf_read(Q1_Driver drv, Q1_PerfCounter* out, size_t cap, size_t* cnt) {
    (void)drv; (void)out; (void)cap;
    if (cnt) *cnt = 0u;
    return Q1_OK;
}

static Q1_Status mock_v4_perf_reset(Q1_Driver drv) {
    (void)drv;
    return Q1_OK;
}
static uint64_t mock_v4_submit_ns(Q1_Driver drv) {
    (void)drv;
    return 0u;
}

static uint32_t mock_v4_last_error(Q1_Driver drv) {
    (void)drv;
    return 0u;
}

static void wr_f32(FILE* f, float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof u);
    wr_u32(f, u);
}

static void write_kv_str(FILE* f, const char* k, const char* v) {
    wr_str(f, k);
    wr_u32(f, 8u);
    wr_str(f, v);
}

static void write_kv_u32(FILE* f, const char* k, uint32_t v) {
    wr_str(f, k);
    wr_u32(f, 4u);
    wr_u32(f, v);
}

static void write_kv_f32(FILE* f, const char* k, float v) {
    wr_str(f, k);
    wr_u32(f, 6u);
    wr_f32(f, v);
}

typedef struct {
    const char* name;
    uint32_t    rank;
    uint64_t    d0;
    uint64_t    d1;
    uint32_t    type;
    size_t      bytes;
    uint64_t    offset;
    uint8_t*    data;
} SynthTensor;

static void write_tiny_qwen3_q4_0_gguf(const char* path) {
    const uint32_t C = 128u, FF = 128u, H = 2u, HK = 1u, HD = 64u, KV = 64u, V = 256u;
    SynthTensor ts[13];
    memset(ts, 0, sizeof ts);

    const struct {
        const char* name;
        uint32_t rank;
        uint64_t d0, d1;
        uint32_t type;
        uint32_t seed;
    } specs[13] = {
        { "token_embd.weight",         2u, C,  V,  Q1_GGUF_TYPE_Q4_0, 11u },
        { "output_norm.weight",        1u, C,  0u, Q1_GGUF_TYPE_F32,  12u },
        { "blk.0.attn_norm.weight",    1u, C,  0u, Q1_GGUF_TYPE_F32,  13u },
        { "blk.0.ffn_norm.weight",     1u, C,  0u, Q1_GGUF_TYPE_F32,  14u },
        { "blk.0.attn_q_norm.weight",  1u, HD, 0u, Q1_GGUF_TYPE_F32,  15u },
        { "blk.0.attn_k_norm.weight",  1u, HD, 0u, Q1_GGUF_TYPE_F32,  16u },
        { "blk.0.attn_q.weight",       2u, C,  C,  Q1_GGUF_TYPE_Q4_0, 17u },
        { "blk.0.attn_k.weight",       2u, C,  KV, Q1_GGUF_TYPE_Q4_0, 18u },
        { "blk.0.attn_v.weight",       2u, C,  KV, Q1_GGUF_TYPE_Q4_0, 19u },
        { "blk.0.attn_output.weight",  2u, C,  C,  Q1_GGUF_TYPE_Q4_0, 20u },
        { "blk.0.ffn_gate.weight",     2u, C,  FF, Q1_GGUF_TYPE_Q4_0, 21u },
        { "blk.0.ffn_up.weight",       2u, C,  FF, Q1_GGUF_TYPE_Q4_0, 22u },
        { "blk.0.ffn_down.weight",     2u, FF, C,  Q1_GGUF_TYPE_Q4_0, 23u }
    };

    uint64_t off = 0u;
    for (int i = 0; i < 13; i++) {
        ts[i].name = specs[i].name;
        ts[i].rank = specs[i].rank;
        ts[i].d0   = specs[i].d0;
        ts[i].d1   = specs[i].d1;
        ts[i].type = specs[i].type;
        uint64_t dims[2] = { specs[i].d0, specs[i].d1 };
        CHECK(Q1_FormatTensorBytes(specs[i].type, dims, specs[i].rank, &ts[i].bytes) == Q1_OK);
        ts[i].offset = off;
        off += Q1_ALIGN_UP(ts[i].bytes, 32u);
        ts[i].data = calloc(1, ts[i].bytes);
        CHECK(ts[i].data != NULL);
        if (specs[i].type == Q1_GGUF_TYPE_F32) {
            float* fp = (float*)ts[i].data;
            for (uint64_t j = 0; j < specs[i].d0; j++)
                fp[j] = 0.8f + 0.01f * (float)(j % 17u);
        } else {
            uint32_t s = specs[i].seed * 2654435761u;
            uint32_t blocks = (uint32_t)(ts[i].bytes / 18u);
            for (uint32_t b = 0; b < blocks; b++) {
                uint8_t* bp = ts[i].data + (size_t)b * 18u;
                s = s * 1664525u + 1013904223u;
                uint16_t d = q1_f32_to_fp16(0.02f + 0.005f * (float)(s & 7u));
                bp[0] = (uint8_t)(d & 0xFFu);
                bp[1] = (uint8_t)(d >> 8);
                for (uint32_t j = 0; j < 16u; j++) {
                    s = s * 1664525u + 1013904223u;
                    bp[2u + j] = (uint8_t)(s >> 24);
                }
            }
        }
    }

    FILE* f = fopen(path, "wb");
    CHECK(f != NULL);
    CHECK(fwrite("GGUF", 1, 4, f) == 4);
    wr_u32(f, 3u);
    wr_u64(f, 13u); /* tensors */
    wr_u64(f, 12u); /* kv */

    write_kv_str(f, "general.architecture", "qwen3");
    write_kv_u32(f, "qwen3.block_count", 1u);
    write_kv_u32(f, "qwen3.embedding_length", C);
    write_kv_u32(f, "qwen3.feed_forward_length", FF);
    write_kv_u32(f, "qwen3.attention.head_count", H);
    write_kv_u32(f, "qwen3.attention.head_count_kv", HK);
    write_kv_u32(f, "qwen3.attention.key_length", HD);
    write_kv_u32(f, "qwen3.attention.value_length", HD);
    write_kv_u32(f, "qwen3.context_length", 64u);
    write_kv_f32(f, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    write_kv_f32(f, "qwen3.rope.freq_base", 10000.0f);

    /* tokenizer.ggml.tokens: 完整 256 字节 GPT-2 Byte-Level BPE 词表 */
    wr_str(f, "tokenizer.ggml.tokens");
    wr_u32(f, 9u); /* ARRAY */
    wr_u32(f, 8u); /* elem type STRING */
    wr_u64(f, V);
    {
        int used[256] = {0};
        uint32_t byte_to_cp[256];
        for (int b = 33; b <= 126; b++)  { byte_to_cp[b] = (uint32_t)b; used[b] = 1; }
        for (int b = 161; b <= 172; b++) { byte_to_cp[b] = (uint32_t)b; used[b] = 1; }
        for (int b = 174; b <= 255; b++) { byte_to_cp[b] = (uint32_t)b; used[b] = 1; }
        uint32_t extra = 0u;
        for (int b = 0; b < 256; b++) {
            if (!used[b])
                byte_to_cp[b] = 256u + extra++;
            uint32_t cp = byte_to_cp[b];
            char utf8[5];
            size_t len = 0u;
            if (cp < 0x80u) {
                utf8[0] = (char)cp;
                len = 1u;
            } else {
                utf8[0] = (char)(0xC0u | (cp >> 6));
                utf8[1] = (char)(0x80u | (cp & 0x3Fu));
                len = 2u;
            }
            wr_u64(f, len);
            CHECK(fwrite(utf8, 1, len, f) == len);
        }
    }

    for (int i = 0; i < 13; i++) {
        wr_str(f, ts[i].name);
        wr_u32(f, ts[i].rank);
        wr_u64(f, ts[i].d0);
        if (ts[i].rank == 2u)
            wr_u64(f, ts[i].d1);
        wr_u32(f, ts[i].type);
        wr_u64(f, ts[i].offset);
    }

    long cur = ftell(f);
    CHECK(cur > 0);
    size_t pad = (32u - ((size_t)cur & 31u)) & 31u;
    for (size_t i = 0; i < pad; i++) fputc(0, f);

    uint8_t zpad[32] = {0};
    for (int i = 0; i < 13; i++) {
        CHECK(fwrite(ts[i].data, 1, ts[i].bytes, f) == ts[i].bytes);
        size_t p = Q1_ALIGN_UP(ts[i].bytes, 32u) - ts[i].bytes;
        if (p) CHECK(fwrite(zpad, 1, p, f) == p);
        free(ts[i].data);
    }
    fclose(f);
}

static void test_v4_extreme_cpu_fallback(void) {
    const char* path = "/tmp/q1_test_tiny_q4_0.gguf";
    write_tiny_qwen3_q4_0_gguf(path);

    void* dl_soft = dlopen("build/models/q1_qwen3_soft.so", RTLD_NOW | RTLD_LOCAL);
    void* dl_v4   = dlopen("build/models/q1_qwen3_q1v4.so", RTLD_NOW | RTLD_LOCAL);
    CHECK(dl_soft != NULL && dl_v4 != NULL);

    Q1_ModelPkgGetFn get_soft = NULL, get_v4 = NULL;
    void* s1 = dlsym(dl_soft, Q1_MODEL_PKG_SYMBOL);
    void* s2 = dlsym(dl_v4,   Q1_MODEL_PKG_SYMBOL);
    CHECK(s1 && s2);
    memcpy(&get_soft, &s1, sizeof get_soft);
    memcpy(&get_v4,   &s2, sizeof get_v4);
    const Q1_LlmOps* ops_soft = (const Q1_LlmOps*)get_soft()->ops;
    const Q1_LlmOps* ops_v4   = (const Q1_LlmOps*)get_v4()->ops;

    Q1_DrvOps mock_ops = {
        .get_info     = mock_v4_get_info,
        .mem_alloc    = mock_v4_mem_alloc,
        .mem_free     = mock_v4_mem_free,
        .mem_ptr      = mock_v4_mem_ptr,
        .mem_phy_addr = mock_v4_mem_phy,
        .mem_size     = mock_v4_mem_size,
        .mem_sync     = mock_v4_mem_sync,
        .submit       = mock_v4_submit_forbidden,
        .perf_read    = mock_v4_perf_read,
        .perf_reset   = mock_v4_perf_reset,
        .submit_ns    = mock_v4_submit_ns,
        .last_error   = mock_v4_last_error
    };
    int dummy_drv = 1;

    Q1_LlmOptions opts;
    Q1_LlmOptionsInit(&opts);
    opts.max_seq_len   = 32u;
    opts.compute_dtype = Q1_DTYPE_BF16;
    opts.enable_stats  = 1;

    Q1_LlmCtx m_soft = NULL, m_v4 = NULL;
    Q1_Status st_open = ops_soft->open(NULL, NULL, path, &opts, &m_soft);
    if (st_open != Q1_OK) {
        fprintf(stderr, "soft open failed (%s): %s\n", Q1_StatusString(st_open), ops_soft->last_error());
    }
    CHECK(st_open == Q1_OK);
    st_open = ops_v4->open((Q1_Driver)&dummy_drv, &mock_ops, path, &opts, &m_v4);
    if (st_open != Q1_OK) {
        fprintf(stderr, "v4 open failed (%s): %s\n", Q1_StatusString(st_open), ops_v4->last_error());
    }
    CHECK(st_open == Q1_OK);

    const int32_t prefill_toks[3] = { 65, 66, 67 };
    const int32_t decode_tok      = 68;
    float log_soft[256] = {0}, log_v4[256] = {0};

    /* 奇数行 Prefill (3 tokens) + Decode (1 token) */
    CHECK(ops_soft->forward(m_soft, prefill_toks, 3u, log_soft) == Q1_OK);
    CHECK(ops_v4->forward(m_v4, prefill_toks, 3u, log_v4) == Q1_OK);
    for (int i = 0; i < 256; i++) {
        float v4_bf16 = q1_bf16_to_f32(q1_f32_to_bf16(log_v4[i]));
        if (fabsf(log_soft[i] - v4_bf16) > 1e-6f) {
            fprintf(stderr, "prefill logit[%d] soft=%g v4=%g (bf16=%g)\n",
                    i, log_soft[i], log_v4[i], v4_bf16);
        }
        CHECK(fabsf(log_soft[i] - v4_bf16) <= 1e-6f);
    }

    CHECK(ops_soft->forward(m_soft, &decode_tok, 1u, log_soft) == Q1_OK);
    CHECK(ops_v4->forward(m_v4, &decode_tok, 1u, log_v4) == Q1_OK);
    for (int i = 0; i < 256; i++) {
        float v4_bf16 = q1_bf16_to_f32(q1_f32_to_bf16(log_v4[i]));
        if (fabsf(log_soft[i] - v4_bf16) > 1e-6f) {
            fprintf(stderr, "decode logit[%d] soft=%g v4=%g (bf16=%g)\n",
                    i, log_soft[i], log_v4[i], v4_bf16);
        }
        CHECK(fabsf(log_soft[i] - v4_bf16) <= 1e-6f);
    }

    Q1_LlmStats st;
    CHECK(ops_v4->get_stats(m_v4, &st) == Q1_OK);
    CHECK(st.perf.submit_calls == 0u);
    CHECK(st.perf.hw_insns == 0u);
    CHECK(st.perf.hw_submit_ns == 0u);
    CHECK(st.perf.matmul_ops == 16u);
    CHECK(st.perf.logical_macs > 0u);

    ops_v4->reset_stats(m_v4);
    CHECK(ops_v4->get_stats(m_v4, &st) == Q1_OK);
    CHECK(st.perf.matmul_ops == 0u && st.perf.logical_macs == 0u && st.perf.hw_submit_ns == 0u);

    ops_soft->close(m_soft);
    ops_v4->close(m_v4);
    dlclose(dl_soft);
    dlclose(dl_v4);
    unlink(path);
    printf("[PASS] q1_qwen3_q1v4 extreme 100%% CPU fallback (Q4_0) & logits parity\n");
}

static int b64_val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static size_t decode_kitty_png_frames(const char* stream_buf, size_t stream_len,
                                      uint8_t** out_png, int* out_chunks) {
    CHECK(stream_len > 2u && stream_buf[stream_len - 1u] == '\n');
    size_t pos = 0u;
    size_t end = stream_len - 1u;
    int chunks = 0;
    int last_more = 1;

    uint8_t* png = (uint8_t*)malloc(stream_len);
    CHECK(png != NULL);
    size_t png_len = 0u;

    while (pos < end) {
        CHECK(last_more == 1);
        CHECK(pos + 3u <= end && stream_buf[pos] == '\033' &&
              stream_buf[pos + 1u] == '_' && stream_buf[pos + 2u] == 'G');
        const char* semi = (const char*)memchr(stream_buf + pos + 3u, ';', end - (pos + 3u));
        CHECK(semi != NULL);
        size_t hdr_len = (size_t)(semi - (stream_buf + pos + 3u));
        const char* hdr = stream_buf + pos + 3u;

        if (chunks == 0) {
            CHECK(hdr_len >= 13u && strncmp(hdr, "a=T,f=100,q=2", 13u) == 0);
        } else {
            CHECK(hdr_len == 3u && (strncmp(hdr, "m=1", 3u) == 0 || strncmp(hdr, "m=0", 3u) == 0));
        }
        CHECK(hdr_len >= 3u && hdr[hdr_len - 3u] == 'm' && hdr[hdr_len - 2u] == '=');
        last_more = (hdr[hdr_len - 1u] == '1') ? 1 : 0;

        const char* payload = semi + 1;
        size_t rem = (size_t)((stream_buf + end) - payload);
        const char* st = NULL;
        for (size_t i = 0u; i + 1u < rem; i++) {
            if (payload[i] == '\033' && payload[i + 1u] == '\\') {
                st = payload + i;
                break;
            }
        }
        CHECK(st != NULL);
        size_t b64_len = (size_t)(st - payload);
        CHECK(b64_len > 0u && b64_len <= 4096u && (b64_len % 4u) == 0u);
        if (last_more)
            CHECK(b64_len == 4096u);

        for (size_t i = 0u; i < b64_len; i += 4u) {
            int v0 = b64_val(payload[i]);
            int v1 = b64_val(payload[i + 1u]);
            int p2 = (payload[i + 2u] == '=');
            int p3 = (payload[i + 3u] == '=');
            int v2 = p2 ? 0 : b64_val(payload[i + 2u]);
            int v3 = p3 ? 0 : b64_val(payload[i + 3u]);
            CHECK(v0 >= 0 && v1 >= 0 && v2 >= 0 && v3 >= 0);
            png[png_len++] = (uint8_t)((v0 << 2) | (v1 >> 4));
            if (!p2) png[png_len++] = (uint8_t)(((v1 & 0x0F) << 4) | (v2 >> 2));
            if (!p3) png[png_len++] = (uint8_t)(((v2 & 0x03) << 6) | v3);
        }

        chunks++;
        pos = (size_t)((st + 2) - stream_buf);
    }

    CHECK(last_more == 0);
    CHECK(png_len >= 8u &&
          png[0] == 0x89u && png[1] == 'P' && png[2] == 'N' && png[3] == 'G' &&
          png[4] == 0x0Du && png[5] == 0x0Au && png[6] == 0x1Au && png[7] == 0x0Au);
    *out_png = png;
    *out_chunks = chunks;
    return png_len;
}

static void verify_kitty_roundtrip(uint32_t w, uint32_t h, uint32_t cols, uint32_t rows, int min_chunks) {
    size_t nbytes = (size_t)w * h * 3u;
    uint8_t* rgb = (uint8_t*)malloc(nbytes);
    CHECK(rgb != NULL);
    uint32_t rng = 0x12345678u ^ (w * 97u + h);
    for (size_t i = 0u; i < nbytes; i++) {
        rng = rng * 1664525u + 1013904223u;
        rgb[i] = (uint8_t)(rng >> 24);
    }

    FILE* fp = tmpfile();
    CHECK(fp != NULL);
    CHECK(Q1_ImgPrintKittyRGB8(fp, rgb, w, h, cols, rows) == 0);
    long sz = ftell(fp);
    CHECK(sz > 0);
    rewind(fp);

    char* buf = (char*)malloc((size_t)sz + 1u);
    CHECK(buf != NULL);
    CHECK(fread(buf, 1u, (size_t)sz, fp) == (size_t)sz);
    buf[sz] = '\0';
    fclose(fp);

    if (cols > 0u) {
        char needle[32];
        snprintf(needle, sizeof needle, ",c=%u", cols);
        CHECK(strstr(buf, needle) != NULL);
    }
    if (rows > 0u) {
        char needle[32];
        snprintf(needle, sizeof needle, ",r=%u", rows);
        CHECK(strstr(buf, needle) != NULL);
    }

    uint8_t* png = NULL;
    int chunks = 0;
    size_t png_len = decode_kitty_png_frames(buf, (size_t)sz, &png, &chunks);
    CHECK(chunks >= min_chunks);

    char png_path[] = "/tmp/q1_kitty_test_XXXXXX";
    int fd = mkstemp(png_path);
    CHECK(fd >= 0);
    FILE* pfp = fdopen(fd, "wb");
    CHECK(pfp != NULL);
    CHECK(fwrite(png, 1u, png_len, pfp) == png_len);
    fclose(pfp);

    uint8_t* dec_rgb = NULL;
    uint32_t dw = 0u, dh = 0u;
    CHECK(Q1_ImgLoadRGB8(png_path, 0u, 0u, &dec_rgb, &dw, &dh) == 0);
    CHECK(dw == w && dh == h);
    CHECK(memcmp(rgb, dec_rgb, nbytes) == 0);

    unlink(png_path);
    free(dec_rgb);
    free(png);
    free(buf);
    free(rgb);
}

static void test_imgio_kitty(void) {
    /* 单片小图（含 c/r 参数）与多片噪声大图（测试 4096 分片与无损 PNG 回读） */
    verify_kitty_roundtrip(8u, 8u, 40u, 10u, 1);
    verify_kitty_roundtrip(96u, 96u, 0u, 0u, 3);
    printf("[PASS] util/q1-imgio Kitty Graphics Protocol (PNG + chunked Base64 roundtrip)\n");
}

int main(void) {
    test_driver_ops();
    test_fp_conv();
    test_format_and_soft_linear();
    test_v4_fmt_and_cmd();
    test_gguf_roundtrip();
    test_imgio_kitty();
    test_model_packages();
    test_v4_extreme_cpu_fallback();
    printf("All Q1-NPU software framework tests passed.\n");
    return 0;
}
