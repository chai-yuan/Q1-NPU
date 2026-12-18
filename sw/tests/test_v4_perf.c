/*
 * v4 GEMM 甜点扫描。先测完整的 N 分块流水，再用最后一块常驻数据测 Compute。
 * 历次性能报告见 hw/v4/reports/。
 */
#include "v4_test.h"

#include <inttypes.h>

typedef struct {
    const char* name;
    uint32_t fmt, group, act, bf16, passes;
    const int8_t* book;
    int bias;
} Format;

static const int8_t w2[] = { -3, -1, 1, 3 };
static const int8_t q4[] = { -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7 };
static const int8_t mx[] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

static const Format formats[] = {
    /* 名称为权重/权重分组/激活分组，raw 表示裸 INT8。 */
    { "Q1/128/128",  Q1_V4_W_Q1,  Q1_V4_WG_128, Q1_V4_ACT_FMT_Q8_G128, 0, 1, NULL,  0 },
    { "Q1/128/64",   Q1_V4_W_Q1,  Q1_V4_WG_128, Q1_V4_ACT_FMT_Q8_G64,  0, 1, NULL,  0 },
    { "Q1/128/raw",  Q1_V4_W_Q1,  Q1_V4_WG_128, Q1_V4_ACT_FMT_INT8,    0, 1, NULL,  0 },
    { "TQ1/128/128", Q1_V4_W_TQ1, Q1_V4_WG_128, Q1_V4_ACT_FMT_Q8_G128, 0, 1, NULL,  0 },
    { "TQ1/128/64",  Q1_V4_W_TQ1, Q1_V4_WG_128, Q1_V4_ACT_FMT_Q8_G64,  0, 1, NULL,  0 },
    { "W2/128/128",  Q1_V4_W_W2,  Q1_V4_WG_128, Q1_V4_ACT_FMT_Q8_G128, 0, 2, w2,    0 },
    { "W2/64/64",    Q1_V4_W_W2,  Q1_V4_WG_64,  Q1_V4_ACT_FMT_Q8_G64,  0, 2, w2,    0 },
    { "Q4/128/128",  Q1_V4_W_4B,  Q1_V4_WG_128, Q1_V4_ACT_FMT_Q8_G128, 0, 3, q4,    0 },
    { "Q4/64/64",    Q1_V4_W_4B,  Q1_V4_WG_64,  Q1_V4_ACT_FMT_Q8_G64,  0, 3, q4,    0 },
    { "Q4/32/64",    Q1_V4_W_4B,  Q1_V4_WG_32,  Q1_V4_ACT_FMT_Q8_G64,  0, 3, q4,    0 },
    { "MX/32/64",    Q1_V4_W_4B,  Q1_V4_WG_32,  Q1_V4_ACT_FMT_Q8_G64,  1, 3, mx,   -1 },
    { "W8/128/128",  Q1_V4_W_W8,  Q1_V4_WG_128, Q1_V4_ACT_FMT_Q8_G128, 0, 6, NULL,  0 },
    { "A8/64/64",    Q1_V4_W_A8,  Q1_V4_WG_64,  Q1_V4_ACT_FMT_Q8_G64,  1, 6, NULL,  0 },
};

typedef struct {
    uint32_t m, k, nt, tiles; /* k 为实际元素数，nt 为每块列数 */
} Shape;

static Q1_DrvMem alloc_buf(Q1_Driver drv, size_t bytes) {
    Q1_DrvMem buf;
    CHECK(Q1_DrvMemAlloc(drv, bytes, &buf) == Q1_OK);
    CHECK(Q1_DrvMemPhyAddr(buf) % Q1_V4_DMA_ALIGN == 0);
    CHECK(Q1_DrvMemPhyAddr(buf) + bytes - 1 <= UINT32_MAX);
    return buf;
}

static void upload(Q1_DrvMem buf) {
    CHECK(Q1_DrvMemSync(buf, 0, Q1_DrvMemSize(buf), Q1_SYNC_TO_DEVICE) == Q1_OK);
}

static uint32_t sample(uint32_t* seed) {
    *seed = *seed * 1664525u + 1013904223u;
    return *seed >> 16;
}

/* 分块前的逻辑 A、W 独立计算参考值。小整数和 2 的幂缩放保证 uFP24 可精确累加。 */
static void prepare(const Format* f, Shape s, Q1_DrvMem act, Q1_DrvMem data,
                    Q1_DrvMem scale, float* ref) {
    const uint32_t blocks = s.k / 128, n = s.nt * s.tiles;
    const uint32_t bits = fmt_words128(f->fmt), groups = grp_scales128(f->group);
    const int tq1_packed = f->fmt == Q1_V4_W_TQ1;
    const uint32_t d_words = blocks * s.nt * bits;
    const uint32_t d_beats = tq1_packed ? q1_v4_tq1_packed_beats(d_words) : d_words;
    uint32_t seed = 42;
    float* a = malloc(s.m * s.k * sizeof(float));
    float* w = malloc(s.k * sizeof(float));
    CHECK(a && w);
    memset(Q1_DrvMemPtr(data), 0, Q1_DrvMemSize(data));
    for (uint32_t r = 0; r < s.m; r++) {
        for (uint32_t b = 0; b < blocks; b++) {
            int8_t qs[128];
            const float lo = f->act == Q1_V4_ACT_FMT_INT8 ? 1.0f : 0.5f;
            const float hi = f->act == Q1_V4_ACT_FMT_Q8_G64 ? 1.0f : lo;
            for (uint32_t i = 0; i < 128; i++) {
                qs[i] = (int8_t)((int)(sample(&seed) % 5) - 2);
                a[r * s.k + b * 128 + i] = qs[i] * (i < 64 ? lo : hi);
            }
            put_act_block(Q1_DrvMemPtr(act), f->act, blocks, r, b,
                          q1_f32_to_bf16(lo), q1_f32_to_bf16(hi), qs);
        }
    }
    for (uint32_t col = 0; col < n; col++) {
        uint32_t tile = col / s.nt, j = col % s.nt;
        uint8_t* d = (uint8_t*)Q1_DrvMemPtr(data) + tile * d_beats * 16;
        uint8_t* sc = (uint8_t*)Q1_DrvMemPtr(scale) + tile * blocks * s.nt * groups * 2;
        for (uint32_t b = 0; b < blocks; b++) {
            uint8_t packed[128] = { 0 };
            uint8_t trits[128] = { 0 };
            for (uint32_t g = 0; g < groups; g++) {
                float ws = groups == 4 ? g32_scale(col, b, g)
                                       : ((col + b + g) % 2 ? 1.0f : 0.5f);
                put_wgt_scale(sc, s.nt, b * groups + g, j,
                              f->bf16 ? q1_f32_to_bf16(ws) : q1_f32_to_fp16(ws));
                for (uint32_t i = g * 128 / groups; i < (g + 1) * 128 / groups; i++) {
                    uint32_t code = sample(&seed) % (1u << bits);
                    int value;
                    if (f->book) {
                        value = f->book[code];
                    } else if (f->fmt == Q1_V4_W_Q1) {
                        value = code ? 1 : -1;
                    } else if (f->fmt == Q1_V4_W_TQ1) {
                        value = code == 1 ? 1 : code == 2 ? -1 : 0;
                        trits[i] = (uint8_t)(code == 3 ? 0 : code);
                    } else {
                        /* 每个 K128 都让 W8/A8 高三轮参与运算，含有符号边界。 */
                        value = i == 0 ? -128 : i == 1 ? 127 : (int)(code % 15) - 7;
                        code = (uint8_t)value;
                    }
                    packed[i * bits / 8] |= (uint8_t)(code << (i * bits % 8));
                    w[b * 128 + i] = value * ws * (f->bias == -1 ? 0.5f : 1.0f);
                }
            }
            if (tq1_packed) {
                for (uint32_t p = 0; p < 2; p++) {
                    uint8_t word13[13];
                    q1_v4_pack_tq1_k64(trits + p * 64, word13);
                    put_wgt_tq1_packed_word(d, s.nt, b * 2 + p, j, word13);
                }
            } else {
                for (uint32_t p = 0; p < bits; p++)
                    put_wgt_data_word(d, s.nt, b * bits + p, j, packed + p * 16);
            }
        }
        for (uint32_t r = 0; r < s.m; r++) {
            float dot = 0;
            for (uint32_t i = 0; i < s.k; i++)
                dot += a[r * s.k + i] * w[i];
            ref[r * n + col] = dot;
        }
    }
    free(w);
    free(a);
    upload(act);
    upload(data);
    upload(scale);
}

static void verify(Shape s, Q1_DrvMem out, const float* ref, uint32_t first_col, uint32_t factor) {
    CHECK(Q1_DrvMemSync(out, 0, Q1_DrvMemSize(out), Q1_SYNC_FROM_DEVICE) == Q1_OK);
    const uint16_t* y = Q1_DrvMemPtr(out);
    const uint32_t n = s.nt * s.tiles;
    for (uint32_t r = 0; r < s.m; r++) {
        for (uint32_t c = first_col; c < n; c++) {
            uint32_t idx = r * n + c, bits;
            float expected = ref[idx] * factor;
            memcpy(&bits, &expected, sizeof bits); /* VST 直接截取高 16 位，RTZ */
            if (y[idx] != bits >> 16) {
                fprintf(stderr, "FAIL y[%u,%u] x%u got=%g expected=%g before RTZ\n",
                        r, c, factor, q1_bf16_to_f32(y[idx]), expected);
                exit(1);
            }
        }
    }
}

/* 交错使用四个寄存器隐藏 VLD 延迟。Prefill 每次访问两行各 4 列，Decode 一行 8 列。 */
static Q1_V4VpuExec setup_vpu(CmdStream* cs, Shape s, uint32_t* uops) {
    const uint32_t dual = s.m > 1, outer = dual ? s.m / 2 : 1;
    const uint32_t vectors = dual ? s.nt / 4 : s.nt / 8;
    const uint32_t unroll = vectors % 4 == 0 ? 4 : vectors % 2 == 0 ? 2 : 1;
    uint16_t prog[11];
    uint32_t len = 0;
    for (uint32_t i = 0; i < unroll; i++)
        prog[len++] = q1_v4_uop_vld(i, 0, 0, 1);
    for (uint32_t i = 0; i < unroll; i++)
        prog[len++] = q1_v4_uop_vst(i, 2, 0, 1);
    prog[len++] = q1_v4_uop_loop(0, 0, 0);
    prog[len++] = q1_v4_uop_loop(1, 0, 0);
    prog[len++] = q1_v4_uop_halt();
    cs_push_vpu_prog(cs, 0, 0, 0, prog, len);
    Q1_V4VpuCfg cfg = {
        .dual_row = dual, .inner_step = { dual ? 2u : 1u, 0, 1 },
        .outer_stride = { s.nt / 4, 0, s.nt / 4 }, .row1_stride = s.nt / 8
    };
    cs_push(cs, q1_v4_insn_vpu_cfg(0, 0, &cfg));
    *uops = outer * (2 * vectors + vectors / unroll + 1) + 1;
    return (Q1_V4VpuExec){ .outer_m1 = outer - 1, .inner_m1 = vectors / unroll - 1 };
}

enum { COUNTERS = 13, REPEATS = 3 };

static void check_counter(const Q1_PerfCounter* p, const char* name, uint64_t expected) {
    const Q1_PerfCounter* c = Q1_PerfFindCounter(p, COUNTERS, name);
    CHECK(c != NULL);
    if (c->value != expected) {
        fprintf(stderr, "FAIL %s=%" PRIu64 ", expected=%" PRIu64 "\n", name, c->value, expected);
        exit(1);
    }
}

static uint64_t measure(Q1_Driver drv, Q1_DrvMem cmd, CmdStream* cs, Q1_PerfCounter* p,
                        uint32_t load, uint32_t comp, uint32_t vpu, uint32_t store) {
    cs_push(cs, q1_v4_insn_finish());
    CHECK(Q1_DrvPerfReset(drv) == Q1_OK);
    uint64_t cycles;
    Q1_Status st = cs_submit(drv, cmd, cs, &cycles);
    if (st != Q1_OK) {
        fprintf(stderr, "submit failed (%s), hw_err=0x%x\n", Q1_StatusString(st), Q1_DrvLastError(drv));
        exit(1);
    }
    size_t count;
    CHECK(Q1_DrvPerfRead(drv, p, COUNTERS, &count) == Q1_OK && count == COUNTERS);
    CHECK(cycles > 0);
    check_counter(p, "cycles", cycles);
    check_counter(p, "insn_retired", cs->count);
    check_counter(p, "load_active", load);
    check_counter(p, "comp_active", comp);
    check_counter(p, "vpu_active", vpu);
    check_counter(p, "store_active", store);
    return cycles;
}

static uint32_t max_u32(uint32_t a, uint32_t b) {
    return a > b ? a : b;
}

static int run_case(Q1_Driver drv, Q1_DrvMem cmd, const Format* f, Shape s, uint32_t axi) {
    const uint32_t n = s.tiles * s.nt, blocks = s.k / 128, decode = s.m == 1;
    const uint32_t quads = ((s.m + 3) / 4) * (s.nt / 4);
    const uint32_t a = s.m * blocks * (f->act == Q1_V4_ACT_FMT_INT8 ? 8 : 9);
    const uint32_t d = s.nt * blocks * fmt_words128(f->fmt);
    const int tq1_packed = f->fmt == Q1_V4_W_TQ1;
    const uint32_t d_beats = tq1_packed ? q1_v4_tq1_packed_beats(d) : d;
    const uint32_t sc = s.nt * blocks * grp_scales128(f->group) / 8;
    const uint32_t y = s.m * s.nt / 8;
    CHECK(s.m && s.nt && s.k && s.tiles);
    CHECK((decode || s.m % 2 == 0) && s.nt % 8 == 0 && s.k % 128 == 0);
    CHECK(s.m * blocks <= Q1_V4_ACT_BLOCKS && y <= Q1_V4_VSP_DEPTH);
    CHECK(d <= 4 * Q1_V4_WGT_DATA_WORDS && sc * 2 <= Q1_V4_WGT_SCALE_GROUPS);
    CHECK(quads <= Q1_V4_ACC_WORDS);

    Q1_DrvMem act = alloc_buf(drv, a * 16);
    Q1_DrvMem data = alloc_buf(drv, d_beats * s.tiles * 16);
    Q1_DrvMem scale = alloc_buf(drv, sc * s.tiles * 16);
    Q1_DrvMem out = alloc_buf(drv, y * s.tiles * 16);
    float* ref = malloc(s.m * n * sizeof(float));
    CHECK(ref != NULL);
    prepare(f, s, act, data, scale, ref);
    memset(Q1_DrvMemPtr(out), 0xff, Q1_DrvMemSize(out));
    upload(out);

    CmdStream cs;
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_load(0, 0, Q1_V4_LD_ACT, 0, f->act, 0,
                                 Q1_DrvMemPhyAddr(act), 0, s.m, blocks));
    if (f->book)
        cs_push(&cs, q1_v4_codebook_radix3_from_ints(0, 0, f->book,
                         f->fmt == Q1_V4_W_W2 ? 4 : 16, f->passes, f->bias));
    Q1_V4GemmParams gp = {
        .fmt = f->fmt, .w_grp = f->group, .scale_bf16 = f->bf16,
        .act_g64 = f->act == Q1_V4_ACT_FMT_Q8_G64, .decode_1d = decode,
        .m = s.m, .n = s.nt, .k = blocks, .k_stride = 1, .row_stride = blocks
    };
    uint32_t v;
    Q1_V4VpuExec ex = setup_vpu(&cs, s, &v);
    const uint32_t lc = Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_COMP);
    const uint32_t cl = Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_LOAD);
    const uint32_t cv = Q1_V4_SEM(Q1_V4_Q_COMP, Q1_V4_Q_VPU);
    const uint32_t vc = Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_COMP);
    const uint32_t vs = Q1_V4_SEM(Q1_V4_Q_VPU, Q1_V4_Q_STORE);
    const uint32_t sv = Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_VPU);
    for (uint32_t t = 0; t < s.tiles; t++) {
        /* 正向令牌表示数据就绪，反向令牌释放同 Bank 的第 t+2 块。 */
        uint32_t bank = t % 2, reuse = t >= 2, release = t + 2 < s.tiles;
        gp.wgt_bank = gp.acc_bank = bank;
        ex.agu[0].target = Q1_V4_AGU_ACC0 + bank;
        ex.agu[2].target = Q1_V4_AGU_VSP0 + bank;
        cs_push(&cs, q1_v4_insn_load(reuse ? lc : 0, 0, Q1_V4_LD_WGT, bank,
                    tq1_packed ? Q1_V4_WGT_SUB_TQ1_PACKED : Q1_V4_WGT_SUB_DATA, 0,
                    Q1_DrvMemPhyAddr(data) + t * d_beats * 16, 0, 1, d));
        cs_push(&cs, q1_v4_insn_load(0, lc, Q1_V4_LD_WGT, bank,
                    Q1_V4_WGT_SUB_SCALE, 0, Q1_DrvMemPhyAddr(scale) + t * sc * 16, 0, 1, sc));
        cs_push(&cs, q1_v4_insn_gemm(cl | (reuse ? cv : 0), cv | (release ? cl : 0), &gp));
        cs_push(&cs, q1_v4_insn_vpu_exec(vc | (reuse ? vs : 0), vs | (release ? vc : 0), &ex));
        cs_push(&cs, q1_v4_insn_store(sv, release ? sv : 0, bank, 0,
                    Q1_DrvMemPhyAddr(out) + t * s.nt * 2, n * 2, s.m, s.nt * 2));
    }

    /* comp_active 只计实际发射。G64 单轮的 Acc 读写冲突产生空拍，不能算作发射。 */
    const uint32_t slices = f->group == Q1_V4_WG_32 ? 4 : 2;
    const uint32_t issue = quads * blocks * slices * f->passes;
    const int half = f->passes == 1 && gp.act_g64;
    Q1_PerfCounter perf[COUNTERS], core[COUNTERS];
    uint64_t cycles = measure(drv, cmd, &cs, perf, a + s.tiles * (d_beats + sc),
                              s.tiles * issue, s.tiles * v, s.tiles * y);
    verify(s, out, ref, 0, 1);

    /* FINISH 不清 SRAM、码本和微码。末块再累加 3 次，单独提交读回验证 4 倍结果。 */
    cs_init(&cs);
    gp.accum = 1;
    for (uint32_t i = 0; i < REPEATS; i++)
        cs_push(&cs, q1_v4_insn_gemm(0, 0, &gp));
    uint64_t resident = measure(drv, cmd, &cs, core, 0, REPEATS * issue, 0, 0);
    cs_init(&cs);
    cs_push(&cs, q1_v4_insn_vpu_exec(0, vs, &ex));
    cs_push(&cs, q1_v4_insn_store(sv, 0, gp.acc_bank, 0,
                Q1_DrvMemPhyAddr(out) + (n - s.nt) * 2, n * 2, s.m, s.nt * 2));
    cs_push(&cs, q1_v4_insn_finish());
    CHECK(cs_submit(drv, cmd, &cs, NULL) == Q1_OK);
    verify(s, out, ref, n - s.nt, REPEATS + 1);

    /* 无争用四段流水的周期下界。首次覆盖免读 Acc，每块 Act 内部至少读 M*K/16 拍。 */
    const uint32_t ratio = 128 / axi, l = ratio * (d_beats + sc), st = ratio * y;
    const uint32_t c = max_u32(s.m * blocks * 8, half ? 2 * issue - quads : issue);
    const uint32_t interval = max_u32(max_u32(l, c), max_u32(v, st));
    const uint32_t lower = ratio * a + l + c + v + st + (s.tiles - 1) * interval;
    const uint64_t macs = (uint64_t)s.m * s.k * n;
    const double peak = (decode ? 256.0 : 1024.0) / f->passes / (slices / 2) / (half ? 2 : 1);
    const double core_rate = (double)(macs / s.tiles * REPEATS) / resident;
    const double eff = 100.0 * lower / cycles, core_pct = 100.0 * core_rate / peak;
    const int full = s.m == 32 && s.k == 512 && d == 4 * Q1_V4_WGT_DATA_WORDS;
    CHECK(cycles >= lower);
    const char* gate = eff < 85.0 ? "MISS_STREAM" : full && core_pct < 90.0 ? "MISS_CORE" : "PASS";
    printf("%s,%u,%u,%u,%u,%u,%" PRIu64 ",%.2f,%.2f,%u,%.2f,%" PRIu64 ",%.2f,%.2f,%s",
           f->name, s.m, s.k, n, s.nt, axi, macs, peak, (double)macs / cycles,
           lower, eff, resident, core_rate, core_pct, gate);
    for (size_t i = 0; i < COUNTERS; i++)
        printf(",%" PRIu64, perf[i].value);
    putchar('\n');
    free(ref);
    Q1_DrvMemFree(out);
    Q1_DrvMemFree(scale);
    Q1_DrvMemFree(data);
    Q1_DrvMemFree(act);
    return strcmp(gate, "PASS") != 0;
}

int main(int argc, char** argv) {
    const int observe = argc == 3 && strcmp(argv[2], "--measure-only") == 0;
    if ((argc != 2 && !observe) || (strcmp(argv[1], "64") && strcmp(argv[1], "128"))) {
        fprintf(stderr, "Usage: %s 64|128 [--measure-only]\n", argv[0]);
        return 2;
    }
    const uint32_t axi = (uint32_t)atoi(argv[1]);
    Q1_Driver drv;
    Q1_DrvInfo info;
    CHECK(Q1_DrvOpen(0, &drv) == Q1_OK);
    CHECK(Q1_DrvGetInfo(drv, &info) == Q1_OK && info.hw_id == Q1_HW_ID_V4);
    CHECK(info.insn_bytes == Q1_V4_INSN_BYTES && info.dma_align == Q1_V4_DMA_ALIGN);
    Q1_DrvMem cmd = alloc_buf(drv, MAX_STREAM_INSNS * sizeof(Q1_V4Insn));
    Q1_PerfCounter perf[COUNTERS];
    size_t count;
    CHECK(Q1_DrvPerfRead(drv, perf, COUNTERS, &count) == Q1_OK && count == COUNTERS);
    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("format,M,K,N,Ntile,AXI,MACs,peak,MAC_per_cyc,lower_cyc,eff_pct,"
           "resident_cyc,resident_MAC_per_cyc,resident_pct,gate");
    for (size_t i = 0; i < count; i++)
        printf(",%s", perf[i].name);
    putchar('\n');
    unsigned misses = 0, total = 0;
    /* 同 v3 的长流、单块、M 扫描、固定 N=1024 改 K 或 Ntile。 */
    const Shape sweep[] = {
        {32, 512, 128, 30}, {32, 512, 128, 1},
        { 2, 512, 128, 8}, { 4, 512, 128, 8}, { 6, 512, 128, 8},
        { 8, 512, 128, 8}, {16, 512, 128, 8}, {24, 512, 128, 8},
        {32, 128, 128, 8}, {32, 256, 128, 8}, {16, 1024, 64, 16},
        {32, 512, 32, 32}, {32, 512, 64, 16}
    };
    for (size_t i = 0; i < sizeof sweep / sizeof *sweep; i++) {
        misses += run_case(drv, cmd, &formats[0], sweep[i], axi);
        total++;
    }
    /* 每种格式均装满 Wgt Data Bank，测 Prefill 和 Decode。 */
    for (size_t i = 0; i < sizeof formats / sizeof *formats; i++) {
        uint32_t nt = Q1_V4_WGT_DATA_WORDS / fmt_words128(formats[i].fmt);
        misses += run_case(drv, cmd, &formats[i], (Shape){32, 512, nt, 8}, axi);
        misses += run_case(drv, cmd, &formats[i], (Shape){ 1, 512, nt, 8}, axi);
        total += 2;
    }
    Q1_DrvMemFree(cmd);
    CHECK(Q1_DrvClose(drv) == Q1_OK);
    fprintf(stderr, "v4 AXI%u: %u cases verified, %u outside ideal performance gates%s\n",
            axi, total, misses, observe ? " (measure only)" : "");
    return misses && !observe ? 1 : 0;
}
