/*
 * test_q1_stack.c —— 新版 Q1 软件栈（q1-accel + q1-Cmd + Epilogue + q1-qwen3）自检套件。
 * 同时支持 ACCE=soft 与 ACCE=remote（连接 remote_sim 时自动覆盖硬件指令合并与周期统计）。
 */

#include "../accel/q1-accel.h"
#include "../qwen3/q1-qwen3.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

static uint16_t f32_to_fp16_ref(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t exp   = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) return sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint16_t)exp << 10) | (mant >> 13));
}

/* 测试 1：多 Tile 矩阵乘（N > 128, K > 128, M > 1）、单 Arena 多视图、Epilogue 与 Q1_Cmd 合并重放 */
static void test_accel_matmul_and_cmd(Q1_Device dev) {
    const uint32_t M = 4u, K = 256u, N = 140u; /* 故意选非 128 整倍数的 N=140 验证跨块与尾拍掩码 */
    const uint32_t groups = K / 128u;
    size_t w_bytes = (size_t)N * groups * 18u;
    uint8_t* raw_w = calloc(1, w_bytes);
    CHECK(raw_w != NULL);

    /* 构造确定性 Q1_0 原始块：w_scale = 0.25，偶数为 +1，奇数为 -1 */
    uint16_t half_025 = f32_to_fp16_ref(0.25f);
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t g = 0; g < groups; g++) {
            uint8_t* blk = raw_w + ((size_t)n * groups + g) * 18u;
            blk[0] = (uint8_t)(half_025 & 0xffu);
            blk[1] = (uint8_t)(half_025 >> 8);
            uint8_t pat = (n & 1u) ? 0xAAu : 0x55u;
            memset(blk + 2, pat, 16u);
        }
    }

    Q1_WeightDesc wdesc = {
        .format       = Q1_WEIGHT_Q1_0_G128,
        .out_features = N,
        .in_features  = K,
        .data         = raw_w,
        .bytes        = w_bytes
    };
    Q1_Weight w = NULL;
    CHECK(Q1_WeightCreate(dev, &wdesc, &w) == Q1_OK);
    free(raw_w);

    uint32_t wn = 0, wk = 0;
    Q1_WeightShape(w, &wn, &wk);
    CHECK(wn == N && wk == K);

    /* 在单一共享 Q1_Buffer Arena 内切分输入、输出、偏置与残差视图 */
    size_t stride_in  = Q1_DefaultStride(K, Q1_DTYPE_F32);
    size_t stride_out = Q1_DefaultStride(N, Q1_DTYPE_F32);
    size_t off_in   = 0;
    size_t off_out1 = off_in   + M * stride_in;
    size_t off_out2 = off_out1 + M * stride_out;
    size_t off_bias = off_out2 + M * stride_out;
    size_t total_ws = off_bias + stride_out;

    Q1_Buffer ws = NULL;
    CHECK(Q1_BufferAlloc(dev, total_ws, &ws) == Q1_OK);
    uint8_t* base = (uint8_t*)Q1_BufferPtr(ws);
    CHECK(base != NULL);

    /* 填充输入与偏置：偶数列输入 +2.0，奇数列输入 -2.0 -> n 偶时点积为 +256*2，n 奇时点积为 -256*2 */
    for (uint32_t m = 0; m < M; m++) {
        float* x = (float*)(base + off_in + m * stride_in);
        for (uint32_t k = 0; k < K; k++)
            x[k] = (k & 1u) ? -2.0f : 2.0f;
    }
    float* bias = (float*)(base + off_bias);
    for (uint32_t n = 0; n < N; n++)
        bias[n] = 1.5f;
    CHECK(Q1_BufferSync(ws, 0, total_ws, Q1_SYNC_TO_DEVICE) == Q1_OK);

    Q1_View vin   = Q1_MakeView(ws, Q1_DTYPE_F32, off_in,   stride_in);
    Q1_View vout1 = Q1_MakeView(ws, Q1_DTYPE_F32, off_out1, stride_out);
    Q1_View vout2 = Q1_MakeView(ws, Q1_DTYPE_F32, off_out2, stride_out);
    Q1_View vbias = Q1_MakeView(ws, Q1_DTYPE_F32, off_bias, 0);

    /* 测试纯硬件连续双算子 Q1_Cmd 合并提交 */
    Q1_Cmd cmd = NULL;
    CHECK(Q1_CmdCreate(dev, &cmd) == Q1_OK);
    CHECK(Q1_CmdMatMul(cmd, w, &vin, &vout1, M, NULL) == Q1_OK);
    CHECK(Q1_CmdMatMul(cmd, w, &vin, &vout2, M, NULL) == Q1_OK);
    CHECK(Q1_CmdCompile(cmd) == Q1_OK);

    /* 若在硬件后端下，两个无软件后处理的算子应被合并为单段纯指令流 */
    if (Q1_DeviceGetDriver(dev) != NULL) {
        size_t insn_off = 0;
        uint32_t insn_cnt = 0;
        Q1_DrvMem imem = Q1_CmdGetInsnMem(cmd, &insn_off, &insn_cnt);
        CHECK(imem != NULL && insn_cnt > 0);
    }

    CHECK(Q1_DeviceResetPerf(dev) == Q1_OK);
    CHECK(Q1_CmdRun(cmd) == Q1_OK);
    CHECK(Q1_BufferSync(ws, off_out1, M * stride_out, Q1_SYNC_FROM_DEVICE) == Q1_OK);
    CHECK(Q1_BufferSync(ws, off_out2, M * stride_out, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    /* 预期纯矩阵乘结果：n 偶 => +512 * 0.25 = +128.0；n 奇 => -512 * 0.25 = -128.0 */
    for (uint32_t m = 0; m < M; m++) {
        const float* y1 = (const float*)(base + off_out1 + m * stride_out);
        const float* y2 = (const float*)(base + off_out2 + m * stride_out);
        for (uint32_t n = 0; n < N; n++) {
            float expected = (n & 1u) ? -128.0f : 128.0f;
            CHECK(fabsf(y1[n] - expected) < 0.5f);
            CHECK(fabsf(y2[n] - expected) < 0.5f);
        }
    }

    Q1_Perf perf;
    CHECK(Q1_DeviceGetPerf(dev, &perf) == Q1_OK);
    CHECK(perf.submit_calls == 1u && perf.matmul_ops == 2u);

    /* 测试带 Epilogue (bias + ReLU + 残差 ADD 从 vout1 融合写入不重叠的 vout2) */
    Q1_Epilogue ep_bad = { .fuse = Q1_FUSE_ADD, .aux = vout1 };
    CHECK(Q1_MatMul(dev, w, &vin, &vout1, M, &ep_bad) == Q1_EINVAL); /* 禁止 aux 与 output 重叠 */

    Q1_Epilogue ep = {
        .bias = vbias,
        .act  = Q1_ACT_RELU,
        .fuse = Q1_FUSE_ADD,
        .aux  = vout1
    };
    CHECK(Q1_MatMul(dev, w, &vin, &vout2, M, &ep) == Q1_OK);
    CHECK(Q1_BufferSync(ws, off_out2, M * stride_out, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    for (uint32_t m = 0; m < M; m++) {
        const float* y2 = (const float*)(base + off_out2 + m * stride_out);
        for (uint32_t n = 0; n < N; n++) {
            /* n 偶: ReLU(128 + 1.5) + 128 = 257.5; n 奇: ReLU(-128 + 1.5) + (-128) = -128.0 */
            float expected = (n & 1u) ? -128.0f : 257.5f;
            CHECK(fabsf(y2[n] - expected) < 1.0f);
        }
    }

    Q1_CmdDestroy(cmd);
    Q1_BufferFree(ws);
    Q1_WeightDestroy(w);
}

int main(void) {
    Q1_Device dev = NULL;
    CHECK(Q1_DeviceOpen(0, &dev) == Q1_OK);

    test_accel_matmul_and_cmd(dev);

    /* 验证内存池回收：重复分配释放不应泄漏或报 BUSY */
    for (int i = 0; i < 16; i++) {
        Q1_Buffer b = NULL;
        CHECK(Q1_BufferAlloc(dev, (1u << 20), &b) == Q1_OK);
        Q1_BufferFree(b);
    }

    CHECK(Q1_DeviceClose(dev) == Q1_OK);
    printf("PASS: test_q1_stack all checks succeeded.\n");
    return 0;
}
