/*
 * v4 按需运行的边界测试。与 test_v4_smoke.c 链接相同的 driver 和 q1-fp.c。
 * 独立进程通过 run_remote_test.py 连接 HW=v4 的 remote_sim。
 */
#include "v4_test.h"

static Q1_DrvMem alloc_zero(Q1_Driver drv, size_t bytes) {
    Q1_DrvMem mem;
    CHECK(Q1_DrvMemAlloc(drv, bytes, &mem) == Q1_OK);
    memset(Q1_DrvMemPtr(mem), 0, bytes);
    return mem;
}

static uint32_t upload(Q1_DrvMem mem) {
    CHECK(Q1_DrvMemSync(mem, 0, Q1_DrvMemSize(mem), Q1_SYNC_TO_DEVICE) == Q1_OK);
    CHECK(Q1_DrvMemPhyAddr(mem) + Q1_DrvMemSize(mem) - 1 <= UINT32_MAX);
    return (uint32_t)Q1_DrvMemPhyAddr(mem);
}

static void test_act_range(void) {
    int8_t qs[128] = { -127, 127 };
    CHECK(q1_v4_act_block_valid(qs));
    for (unsigned i = 0; i < 128; i++) {
        qs[i] = -128;
        CHECK(!q1_v4_act_block_valid(qs));
        qs[i] = 0;
    }
    puts("PASS Act [-127,127], reject -128 in every lane");
}

/* 先按逻辑坐标计算参考值，再单独打包。首列持续施加同号归约压力。 */
static int8_t activation(unsigned row, unsigned k, unsigned i) {
    if (row == 0) return -127;
    if (row == 1) return 127;
    return (int8_t)((int)((i * 11 + k * 7) % 31) - 15);
}

static int weight(unsigned fmt, unsigned col, unsigned k, unsigned i, unsigned* code) {
    unsigned seed = i * 13 + i / 7 + k * 5 + col;
    switch (fmt) {
    case Q1_V4_W_Q1:
        *code = col == 0 ? 0 : seed % 2;
        return *code ? 1 : -1;
    case Q1_V4_W_TQ1:
        *code = col == 0 ? 2 : seed % 4;
        return *code == 1 ? 1 : *code == 2 ? -1 : 0;
    case Q1_V4_W_W2:
        *code = col == 0 ? 0 : seed % 4;
        return 2 * (int)*code - 3;
    case Q1_V4_W_4B:
        *code = col == 0 ? 0 : seed % 16;
        return *code % 4 == 0 ? -2 : *code % 4 == 2 ? 2 : 0;
    default:
        CHECK(fmt == Q1_V4_W_I8);
        *code = col == 0 ? 0x80 : seed % 7;
        return col == 0 ? -128 : (int)*code;
    }
}

/* N=4 时每组 scale 仅占半拍。K=3 的 G128 末拍高半补零。
 * Prefill 的三行占用 Acc 最后一个字的宏 0..2，Decode 只写宏 3。 */
static void test_gemm(Q1_Driver drv, Q1_DrvMem cmd, unsigned fmt, unsigned group, int decode) {
    enum { K = 3, N = 4, ROW_STEP = 7, K_STEP = 2 };
    const unsigned m = decode ? 1 : 3;
    const unsigned span = (m - 1) * ROW_STEP + (K - 1) * K_STEP + 1;
    const unsigned bits = fmt_words128(fmt), groups = grp_scales128(group);
    const unsigned data_words = K * bits * N, scale_words = (K * groups + 1) / 2;
    Q1_DrvMem a = alloc_zero(drv, span * 128);
    Q1_DrvMem w = alloc_zero(drv, data_words * 16);
    Q1_DrvMem s = alloc_zero(drv, scale_words * 16);
    Q1_DrvMem y = alloc_zero(drv, 32);
    memset(Q1_DrvMemPtr(y), 0xa5, 32);
    float ref[3][N] = { 0 };
    for (unsigned k = 0; k < K; k++) {
        for (unsigned r = 0; r < m; r++) {
            int8_t qs[128];
            for (unsigned i = 0; i < 128; i++)
                qs[i] = activation(r, k, i);
            put_act_block(Q1_DrvMemPtr(a), Q1_V4_ACT_FMT_INT8, ROW_STEP, r, k * K_STEP, 0, 0, qs);
        }
        for (unsigned c = 0; c < N; c++) {
            uint8_t packed[128] = { 0 };
            for (unsigned g = 0; g < groups; g++) {
                /* 以精确二次幂作参考，次正规数不依赖软件 FP16 解码器。 */
                const float scales[] = { 1, 0x1p-24f, 0x1p-15f };
                float scale = groups == 4 || c == 3 ? g32_scale(c, k, g) : scales[c];
                put_wgt_scale(Q1_DrvMemPtr(s), N, k * groups + g, c, q1_f32_to_fp16(scale));
                int dot[3] = { 0 };
                for (unsigned i = g * 128 / groups; i < (g + 1) * 128 / groups; i++) {
                    unsigned code;
                    int value = weight(fmt, c, k, i, &code);
                    packed[i * bits / 8] |= (uint8_t)(code << (i * bits % 8));
                    for (unsigned r = 0; r < m; r++)
                        dot[r] += activation(r, k, i) * value;
                }
                for (unsigned r = 0; r < m; r++)
                    ref[r][c] += dot[r] * scale;
            }
            for (unsigned j = 0; j < bits; j++)
                put_wgt_data_word(Q1_DrvMemPtr(w), N, k * bits + j, c, packed + j * 16);
        }
    }

    Q1_V4GemmParams gp = {
        .act_bank = 1, .wgt_bank = 1, .acc_bank = 1, .fmt = fmt, .w_grp = group,
        .decode_1d = decode, .acc_base = decode ? 1023 : 255,
        .m = m, .n = N, .k = K, .k_stride = K_STEP, .row_stride = ROW_STEP,
        .act_base = 128 - span, .wgt_base = 128 - data_words / 4,
        .wgt_scale_base = 128 - 2 * scale_words
    };
    CmdStream cs;
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_load(0, 0, Q1_V4_LD_ACT, 1, Q1_V4_ACT_FMT_INT8,
                                 gp.act_base, upload(a), 0, 1, span));
    cs_push(&cs, q1_v4_insn_load(0, 0, Q1_V4_LD_WGT, 1, Q1_V4_WGT_SUB_DATA,
                                 4 * gp.wgt_base, upload(w), 0, 1, data_words));
    cs_push(&cs, q1_v4_insn_load(0, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_COMP),
                                 Q1_V4_LD_WGT, 1, Q1_V4_WGT_SUB_SCALE,
                                 gp.wgt_scale_base / 2, upload(s), 0, 1, scale_words));
    /* 基二两轮得到 {-3,-1,1,3}。其余格式装单轮正偏移码本，非 LUT 格式应忽略。 */
    if (fmt == Q1_V4_W_W2)
        cs_push(&cs, q1_v4_insn_set_codebook(0, 0, 2, 0, 0, 0x0005000a, 0x0003000c, 0));
    else
        cs_push(&cs, q1_v4_insn_set_codebook(0, 0, 1, 0, 1, 0x11114444, 0, 0));
    cs_push(&cs, q1_v4_insn_gemm(Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_LOAD),
                                 Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_VPU), &gp));
    const uint16_t prog[] = {
        q1_v4_uop_vld(0, 0, 0, 1), q1_v4_uop_vst(0, 2, 0, 1),
        q1_v4_uop_loop(0, 124, 0), q1_v4_uop_halt()
    };
    cs_push_vpu_prog(&cs, 0, 0, 124, prog, 4);
    Q1_V4VpuCfg cfg = { .inner_step = { 1, 0, 1 } };
    Q1_V4VpuExec ex = { .pc = 124, .inner_m1 = decode ? 0 : 1 };
    ex.agu[0].target = Q1_V4_AGU_ACC1;
    ex.agu[0].base = decode ? 511 : 510;
    ex.agu[2].target = Q1_V4_AGU_VSP2;
    ex.agu[2].base = decode ? 511 : 510;
    cs_push(&cs, q1_v4_insn_vpu_cfg(0, 0, &cfg));
    cs_push(&cs, q1_v4_insn_vpu_exec(Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_COMP),
                                     Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_STORE), &ex));
    unsigned bytes = decode ? 16 : 24;
    cs_push(&cs, q1_v4_insn_store(Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_VPU), 0,
                                  2, ex.agu[2].base, upload(y), 0, 1, bytes));
    cs_push(&cs, q1_v4_insn_finish());
    CHECK(cs_submit(drv, cmd, &cs, NULL) == Q1_OK);
    CHECK(Q1_DrvMemSync(y, 0, 32, Q1_SYNC_FROM_DEVICE) == Q1_OK);
    const uint16_t* out = Q1_DrvMemPtr(y);
    for (unsigned r = 0; r < m; r++) {
        for (unsigned c = 0; c < N; c++) {
            uint32_t raw;
            memcpy(&raw, &ref[r][c], sizeof raw);
            uint16_t got = out[(decode ? 4 : r * N) + c];
            if (got != raw >> 16) {
                fprintf(stderr, "fmt=%u group=%u M=%u [%u,%u] got=%g ref=%g\n",
                        fmt, group, m, r, c, q1_bf16_to_f32(got), ref[r][c]);
                exit(1);
            }
        }
    }
    for (unsigned i = bytes; i < 32; i++)
        CHECK(((uint8_t*)out)[i] == 0xa5);
    Q1_DrvMemFree(y);
    Q1_DrvMemFree(s);
    Q1_DrvMemFree(w);
    Q1_DrvMemFree(a);
    printf("PASS GEMM fmt=%u G%u M=%u N=4 K=384\n", fmt, 128 / groups, m);
}

/* 分别在页尾前 16 B 开始读写，跨页后以非整拍结束。每条有向边传一次令牌。 */
static void test_dma_sync(Q1_Driver drv, Q1_DrvMem cmd) {
    enum { PAGE = 4096, COUNT = 77, WORDS = 5, OFFSET = Q1_V4_VSP_DEPTH - WORDS };
    Q1_DrvMem mem = alloc_zero(drv, PAGE * 4);
    uint8_t* ptr = Q1_DrvMemPtr(mem);
    uint32_t base = (uint32_t)Q1_DrvMemPhyAddr(mem);
    unsigned src = PAGE * 2 - (base % PAGE) - 16;
    unsigned dst = src + PAGE;
    uint8_t pattern[WORDS * 16];
    for (unsigned i = 0; i < sizeof pattern; i++)
        pattern[i] = (uint8_t)(i * 37 + 9);
    memset(ptr, 0xa5, PAGE * 4);
    memcpy(ptr + src, pattern, sizeof pattern);
    upload(mem);

    /* 从 LOAD 到 STORE 的令牌链覆盖四队列间的全部 12 个方向，再回到 LOAD。 */
    const unsigned path[] = { 0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3, 0 };
    CmdStream cs;
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_load(0, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_COMP),
                                 Q1_V4_LD_VSP, 3, 0, OFFSET, base + src, 0, 1, WORDS));
    for (unsigned i = 1; i + 1 < sizeof path / sizeof *path; i++) {
        unsigned q = path[i];
        cs_push(&cs, q1_v4_insn_sync(q, Q1_V4_SEM(q, path[i-1]), Q1_V4_SEM(q, path[i+1])));
    }
    cs_push(&cs, q1_v4_insn_sync(Q1_V4_Q_LOAD, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_STORE),
                                 Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_STORE)));
    cs_push(&cs, q1_v4_insn_store(Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_LOAD), 0,
                                  3, OFFSET, base + dst, 0, 1, COUNT));
    cs_push(&cs, q1_v4_insn_finish());
    CHECK(Q1_DrvPerfReset(drv) == Q1_OK);
    CHECK(cs_submit(drv, cmd, &cs, NULL) == Q1_OK);
    CHECK(Q1_DrvMemSync(mem, 0, PAGE * 4, Q1_SYNC_FROM_DEVICE) == Q1_OK);
    CHECK(memcmp(ptr + dst, pattern, COUNT) == 0);
    for (unsigned i = 0; i < 16; i++) {
        CHECK(ptr[dst - 16 + i] == 0xa5);
        CHECK(ptr[dst + COUNT + i] == 0xa5);
    }
    Q1_PerfCounter counters[13];
    size_t count;
    CHECK(Q1_DrvPerfRead(drv, counters, 13, &count) == Q1_OK && count == 13);
    const Q1_PerfCounter* retired = Q1_PerfFindCounter(counters, count, "insn_retired");
    CHECK(retired && retired->value == cs.count);
    Q1_DrvMemFree(mem);
    puts("PASS 4 KiB DMA crossing, tail WSTRB, SYNC on 12 directed edges");
}

int main(void) {
    test_act_range();
    Q1_Driver drv;
    Q1_DrvInfo info;
    CHECK(Q1_DrvOpen(0, &drv) == Q1_OK);
    CHECK(Q1_DrvGetInfo(drv, &info) == Q1_OK && info.hw_id == Q1_HW_ID_V4);
    Q1_DrvMem cmd = alloc_zero(drv, MAX_STREAM_INSNS * sizeof(Q1_V4Insn));
    test_dma_sync(drv, cmd);
    const unsigned max_group[] = {
        Q1_V4_WG_128, Q1_V4_WG_128, Q1_V4_WG_64, Q1_V4_WG_32, Q1_V4_WG_64
    };
    for (unsigned fmt = Q1_V4_W_Q1; fmt <= Q1_V4_W_I8; fmt++)
        for (unsigned group = 0; group <= max_group[fmt]; group++)
            for (int decode = 0; decode <= 1; decode++)
                test_gemm(drv, cmd, fmt, group, decode);
    Q1_DrvMemFree(cmd);
    CHECK(Q1_DrvClose(drv) == Q1_OK);
    return 0;
}
