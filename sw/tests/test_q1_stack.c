/*
 * test_q1_stack.c —— Q1 软件栈（BF16 + Q8_G128 + Q1_Cmd + Epilogue）自检套件。
 * 同时支持 ACCE=soft 与 ACCE=remote（连接 remote_sim 检验 64-bit BF16/Q8_G128 硬件全通路）。
 */

#include "../accel/q1-accel.h"

#include <inttypes.h>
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

static uint16_t f32_to_bf16_ref(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    if (((bits >> 23) & 0xffu) != 0xffu) {
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7fffu + lsb;
    }
    return (uint16_t)(bits >> 16);
}

static float bf16_to_f32_ref(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

/* 测试 1：BF16 多 Tile 矩阵乘（M=36 跨 MAX_ROWS=32 分块，N=140 非 128 整倍数验证 2B 尾拍掩码） */
static void test_bf16_matmul_and_cmd(Q1_Device dev) {
    const uint32_t M = 36u, K = 256u, N = 140u;
    const uint32_t groups = K / 128u;
    size_t w_bytes = (size_t)N * groups * 18u;
    uint8_t* raw_w = calloc(1, w_bytes);
    CHECK(raw_w != NULL);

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

    size_t stride_in  = Q1_DefaultStride(K, Q1_DTYPE_BF16);
    size_t stride_out = Q1_DefaultStride(N, Q1_DTYPE_BF16);
    size_t off_in   = 0;
    size_t off_out1 = off_in   + M * stride_in;
    size_t off_out2 = off_out1 + M * stride_out;
    size_t off_bias = off_out2 + M * stride_out;
    size_t total_ws = off_bias + stride_out;

    Q1_Buffer ws = NULL;
    CHECK(Q1_BufferAlloc(dev, total_ws, &ws) == Q1_OK);
    uint8_t* base = (uint8_t*)Q1_BufferPtr(ws);
    CHECK(base != NULL);
    memset(base, 0xA5, total_ws);

    for (uint32_t m = 0; m < M; m++) {
        uint16_t* x = (uint16_t*)(base + off_in + m * stride_in);
        for (uint32_t k = 0; k < K; k++)
            x[k] = f32_to_bf16_ref((k & 1u) ? -2.0f : 2.0f);
    }
    uint16_t* bias = (uint16_t*)(base + off_bias);
    for (uint32_t n = 0; n < N; n++)
        bias[n] = f32_to_bf16_ref(1.5f);
    CHECK(Q1_BufferSync(ws, 0, total_ws, Q1_SYNC_TO_DEVICE) == Q1_OK);

    Q1_View vin   = Q1_MakeView(ws, Q1_DTYPE_BF16, off_in,   stride_in);
    Q1_View vout1 = Q1_MakeView(ws, Q1_DTYPE_BF16, off_out1, stride_out);
    Q1_View vout2 = Q1_MakeView(ws, Q1_DTYPE_BF16, off_out2, stride_out);
    Q1_View vbias = Q1_MakeView(ws, Q1_DTYPE_BF16, off_bias, 0);

    Q1_Cmd cmd = NULL;
    CHECK(Q1_CmdCreate(dev, &cmd) == Q1_OK);
    CHECK(Q1_CmdMatMul(cmd, w, &vin, &vout1, M, NULL) == Q1_OK);
    CHECK(Q1_CmdMatMul(cmd, w, &vin, &vout2, M, NULL) == Q1_OK);
    CHECK(Q1_CmdCompile(cmd) == Q1_OK);

    CHECK(Q1_DeviceResetPerf(dev) == Q1_OK);
    CHECK(Q1_CmdRun(cmd) == Q1_OK);
    CHECK(Q1_BufferSync(ws, off_out1, M * stride_out, Q1_SYNC_FROM_DEVICE) == Q1_OK);
    CHECK(Q1_BufferSync(ws, off_out2, M * stride_out, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    for (uint32_t m = 0; m < M; m++) {
        const uint16_t* y1 = (const uint16_t*)(base + off_out1 + m * stride_out);
        const uint16_t* y2 = (const uint16_t*)(base + off_out2 + m * stride_out);
        for (uint32_t n = 0; n < N; n++) {
            float expected = (n & 1u) ? -128.0f : 128.0f;
            CHECK(fabsf(bf16_to_f32_ref(y1[n]) - expected) < 1.0f);
            CHECK(fabsf(bf16_to_f32_ref(y2[n]) - expected) < 1.0f);
        }
        /* 验证尾拍字节掩码未污染 N=140 之后的填充字节 */
        const uint8_t* tail = base + off_out1 + m * stride_out + N * 2u;
        for (size_t b = N * 2u; b < stride_out; b++, tail++)
            CHECK(*tail == 0xA5u);
    }

    Q1_Epilogue ep = {
        .bias = vbias,
        .act  = Q1_ACT_RELU,
        .fuse = Q1_FUSE_ADD,
        .aux  = vout1
    };
    CHECK(Q1_MatMul(dev, w, &vin, &vout2, M, &ep) == Q1_OK);
    CHECK(Q1_BufferSync(ws, off_out2, M * stride_out, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    for (uint32_t m = 0; m < M; m++) {
        const uint16_t* y2 = (const uint16_t*)(base + off_out2 + m * stride_out);
        for (uint32_t n = 0; n < N; n++) {
            float expected = (n & 1u) ? -128.0f : 258.0f;
            CHECK(fabsf(bf16_to_f32_ref(y2[n]) - expected) < 2.0f);
        }
    }

    Q1_CmdDestroy(cmd);
    Q1_BufferFree(ws);
    Q1_WeightDestroy(w);
}

/* 测试 2：验证 136B 定长 Q8_G128 跨 K 块不同 BF16 scale 直通累加（验证 [P2-1] 修复） */
static void test_q8_g128_multitile(Q1_Device dev) {
    const uint32_t M = 4u, K = 256u, N = 128u;
    const uint32_t groups = K / 128u;
    size_t w_bytes = (size_t)N * groups * 18u;
    uint8_t* raw_w = calloc(1, w_bytes);
    CHECK(raw_w != NULL);

    uint16_t half_05 = f32_to_fp16_ref(0.5f);
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t g = 0; g < groups; g++) {
            uint8_t* blk = raw_w + ((size_t)n * groups + g) * 18u;
            blk[0] = (uint8_t)(half_05 & 0xffu);
            blk[1] = (uint8_t)(half_05 >> 8);
            memset(blk + 2, (n & 1u) ? 0x00u : 0xFFu, 16u); /* 偶通道全 +1，奇通道全 -1 */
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

    size_t stride_in  = Q1_DefaultStride(K, Q1_DTYPE_Q8_G128);
    size_t stride_out = Q1_DefaultStride(N, Q1_DTYPE_BF16);
    size_t off_in  = 0;
    size_t off_out = off_in + M * stride_in;
    size_t total_ws = off_out + M * stride_out;

    Q1_Buffer ws = NULL;
    CHECK(Q1_BufferAlloc(dev, total_ws, &ws) == Q1_OK);
    uint8_t* base = (uint8_t*)Q1_BufferPtr(ws);

    /* K-tile 0: qs=2, scale=0.25 => 贡献 128*2*0.5*0.25 = 32; K-tile 1: qs=4, scale=0.75 => 贡献 128*4*0.5*0.75 = 192; 合计 ±224 */
    for (uint32_t m = 0; m < M; m++) {
        Q1_BlockQ8G128* row_blks = (Q1_BlockQ8G128*)(base + off_in + m * stride_in);
        memset(row_blks, 0, 2 * sizeof(Q1_BlockQ8G128));
        row_blks[0].scale_bf16 = f32_to_bf16_ref(0.25f);
        memset(row_blks[0].qs, 2, 128u);
        row_blks[1].scale_bf16 = f32_to_bf16_ref(0.75f);
        memset(row_blks[1].qs, 4, 128u);
    }
    CHECK(Q1_BufferSync(ws, 0, total_ws, Q1_SYNC_TO_DEVICE) == Q1_OK);

    Q1_View vin  = Q1_MakeView(ws, Q1_DTYPE_Q8_G128, off_in,  stride_in);
    Q1_View vout = Q1_MakeView(ws, Q1_DTYPE_BF16,    off_out, stride_out);
    CHECK(Q1_MatMul(dev, w, &vin, &vout, M, NULL) == Q1_OK);
    CHECK(Q1_BufferSync(ws, off_out, M * stride_out, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    for (uint32_t m = 0; m < M; m++) {
        const uint16_t* y = (const uint16_t*)(base + off_out + m * stride_out);
        for (uint32_t n = 0; n < N; n++) {
            float expected = (n & 1u) ? -224.0f : 224.0f;
            CHECK(fabsf(bf16_to_f32_ref(y[n]) - expected) < 0.5f);
        }
    }

    Q1_BufferFree(ws);
    Q1_WeightDestroy(w);
}

/*
 * 测试 3（甜点区纯矩阵乘性能测试）：
 * M=32, K=512 (4 个 K 组，完整常驻 Act Bank 0), N=3840 (30 个 N-tile，单段满载 31 条指令)
 * 输入采用 Q8_G128，在纯 GEMM 下验证 Wgt/Acc 全双缓冲流水所能达到的最佳实际计算性能。
 */
static void test_sweetspot_gemm_perf(Q1_Device dev) {
    const uint32_t M = 32u, K = 512u, N = 3840u;
    const uint32_t groups = K / 128u;
    const size_t w_bytes = (size_t)N * groups * 18u;
    uint8_t* raw_w = calloc(1, w_bytes);
    CHECK(raw_w != NULL);

    uint16_t half_025 = f32_to_fp16_ref(0.25f);
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t g = 0; g < groups; g++) {
            uint8_t* blk = raw_w + ((size_t)n * groups + g) * 18u;
            blk[0] = (uint8_t)(half_025 & 0xffu);
            blk[1] = (uint8_t)(half_025 >> 8);
            memset(blk + 2, (n & 1u) ? 0x00u : 0xFFu, 16u);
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

    size_t stride_in  = Q1_DefaultStride(K, Q1_DTYPE_Q8_G128);
    size_t stride_out = Q1_DefaultStride(N, Q1_DTYPE_BF16);
    size_t off_in  = 0;
    size_t off_out = off_in + M * stride_in;
    size_t total_ws = off_out + M * stride_out;

    Q1_Buffer ws = NULL;
    CHECK(Q1_BufferAlloc(dev, total_ws, &ws) == Q1_OK);
    uint8_t* base = (uint8_t*)Q1_BufferPtr(ws);
    CHECK(base != NULL);

    /* 每组 128 个 INT8=2, act_scale=0.5, w_scale=0.25 => 单组贡献 ±32，4 组累计 ±128 */
    for (uint32_t m = 0; m < M; m++) {
        Q1_BlockQ8G128* row_blks = (Q1_BlockQ8G128*)(base + off_in + m * stride_in);
        for (uint32_t g = 0; g < groups; g++) {
            memset(&row_blks[g], 0, sizeof(Q1_BlockQ8G128));
            row_blks[g].scale_bf16 = f32_to_bf16_ref(0.5f);
            memset(row_blks[g].qs, 2, 128u);
        }
    }
    CHECK(Q1_BufferSync(ws, 0, total_ws, Q1_SYNC_TO_DEVICE) == Q1_OK);

    Q1_View vin  = Q1_MakeView(ws, Q1_DTYPE_Q8_G128, off_in,  stride_in);
    Q1_View vout = Q1_MakeView(ws, Q1_DTYPE_BF16,    off_out, stride_out);

    Q1_Cmd cmd = NULL;
    CHECK(Q1_CmdCreate(dev, &cmd) == Q1_OK);
    CHECK(Q1_CmdMatMul(cmd, w, &vin, &vout, M, NULL) == Q1_OK);
    CHECK(Q1_CmdCompile(cmd) == Q1_OK);

    CHECK(Q1_DeviceResetPerf(dev) == Q1_OK);
    CHECK(Q1_CmdRun(cmd) == Q1_OK);
    CHECK(Q1_BufferSync(ws, off_out, M * stride_out, Q1_SYNC_FROM_DEVICE) == Q1_OK);

    for (uint32_t m = 0; m < M; m++) {
        const uint16_t* y = (const uint16_t*)(base + off_out + m * stride_out);
        for (uint32_t n = 0; n < N; n++) {
            float expected = (n & 1u) ? -128.0f : 128.0f;
            CHECK(fabsf(bf16_to_f32_ref(y[n]) - expected) < 0.5f);
        }
    }

    Q1_Perf perf;
    CHECK(Q1_DeviceGetPerf(dev, &perf) == Q1_OK);
    if (perf.hw_cycles > 0u) {
        double macs_per_cyc = (double)perf.logical_macs / (double)perf.hw_cycles;
        double peak_pct     = (macs_per_cyc / 1024.0) * 100.0;
        const Q1_PerfCounter* c_act   = Q1_PerfFindCounter(perf.hw_counters, perf.hw_counter_count, "comp_active");
        const Q1_PerfCounter* c_load  = Q1_PerfFindCounter(perf.hw_counters, perf.hw_counter_count, "load_busy");
        const Q1_PerfCounter* c_stall = Q1_PerfFindCounter(perf.hw_counters, perf.hw_counter_count, "comp_stall");
        printf("Sweet-Spot GEMM (M=%u K=%u N=%u Q8_G128): MACs=%" PRIu64 " cycles=%" PRIu64
               " eff=%.1f MACs/cyc (%.1f%% of 1024 peak)",
               M, K, N, perf.logical_macs, perf.hw_cycles, macs_per_cyc, peak_pct);
        if (c_act && c_load && c_stall) {
            printf(" | comp_active=%" PRIu64 " (%.1f%%) load_busy=%" PRIu64 " (%.1f%%) comp_stall=%" PRIu64 " (%.1f%%)",
                   c_act->value, 100.0 * (double)c_act->value / (double)perf.hw_cycles,
                   c_load->value, 100.0 * (double)c_load->value / (double)perf.hw_cycles,
                   c_stall->value, 100.0 * (double)c_stall->value / (double)perf.hw_cycles);
        }
        printf("\n");
    }

    Q1_CmdDestroy(cmd);
    Q1_BufferFree(ws);
    Q1_WeightDestroy(w);
}

static void check_perf_counters(Q1_Device dev) {
    Q1_Perf perf;
    CHECK(Q1_DeviceGetPerf(dev, &perf) == Q1_OK);
    CHECK(perf.matmul_ops > 0u);
    CHECK(perf.logical_macs > 0u);

    Q1_Driver drv = Q1_DeviceGetDriver(dev);
    if (!drv) {
        CHECK(perf.hw_counter_count == 0u);
        CHECK(perf.hw_cycles == 0u);
    } else {
        Q1_DrvInfo info;
        CHECK(Q1_DrvGetInfo(drv, &info) == Q1_OK);
        CHECK(perf.hw_counter_count >= 2u);
        CHECK(perf.hw_cycles > 0u);

        const Q1_PerfCounter* c_cyc = Q1_PerfFindCounter(perf.hw_counters, perf.hw_counter_count, "cycles");
        const Q1_PerfCounter* c_ret = Q1_PerfFindCounter(perf.hw_counters, perf.hw_counter_count, "insn_retired");
        CHECK(c_cyc != NULL && c_cyc->value == perf.hw_cycles);
        CHECK(c_ret != NULL && c_ret->value > 0u);

        if (info.hw_id == Q1_HW_ID_V3) {
            const Q1_PerfCounter* c_act   = Q1_PerfFindCounter(perf.hw_counters, perf.hw_counter_count, "comp_active");
            const Q1_PerfCounter* c_load  = Q1_PerfFindCounter(perf.hw_counters, perf.hw_counter_count, "load_busy");
            const Q1_PerfCounter* c_stall = Q1_PerfFindCounter(perf.hw_counters, perf.hw_counter_count, "comp_stall");
            CHECK(c_act != NULL && c_act->value > 0u);
            CHECK(c_load != NULL && c_load->value > 0u);
            CHECK(c_stall != NULL);
        }

        printf("HW Perf Counters (%u):", perf.hw_counter_count);
        for (uint32_t i = 0; i < perf.hw_counter_count; i++) {
            printf(" %s=%" PRIu64, perf.hw_counters[i].name, perf.hw_counters[i].value);
        }
        printf("\n");
    }

    CHECK(Q1_DeviceResetPerf(dev) == Q1_OK);
    CHECK(Q1_DeviceGetPerf(dev, &perf) == Q1_OK);
    CHECK(perf.matmul_ops == 0u);
    CHECK(perf.hw_cycles == 0u);
    for (uint32_t i = 0; i < perf.hw_counter_count; i++)
        CHECK(perf.hw_counters[i].value == 0u);
}

int main(void) {
    Q1_Driver drv = NULL;
    const Q1_DrvOps* drv_ops = NULL;
    const char* backend = getenv("Q1_BACKEND");
    if (backend && (strcmp(backend, "remote") == 0 || strcmp(backend, "hw") == 0)) {
        CHECK(Q1_DrvOpen(0, &drv) == Q1_OK);
        drv_ops = Q1_DrvGetOps();
    }

    Q1_Device dev = NULL;
    CHECK(Q1_DeviceOpen(drv, drv_ops, &dev) == Q1_OK);

    test_bf16_matmul_and_cmd(dev);
    test_q8_g128_multitile(dev);
    check_perf_counters(dev);
    test_sweetspot_gemm_perf(dev);

    for (int i = 0; i < 16; i++) {
        Q1_Buffer b = NULL;
        CHECK(Q1_BufferAlloc(dev, (1u << 20), &b) == Q1_OK);
        Q1_BufferFree(b);
    }

    CHECK(Q1_DeviceClose(dev) == Q1_OK);
    if (drv)
        CHECK(Q1_DrvClose(drv) == Q1_OK);
    printf("PASS: test_q1_stack all BF16 & Q8_G128 checks succeeded.\n");
    return 0;
}
