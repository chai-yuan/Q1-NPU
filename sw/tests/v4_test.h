#ifndef Q1_V4_TEST_H
#define Q1_V4_TEST_H

#include "../driver/q1-driver.h"
#include "../isa/v4/q1-isa-v4.h"
#include "../util/q1-fp.h"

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

/* ---------------- 简易指令流构建与提交辅助 ---------------- */

#define MAX_STREAM_INSNS 257u /* 256 次 SYNC 发布触发 8-bit 信号量溢出，另加 FINISH */

typedef struct {
    Q1_V4Insn insns[MAX_STREAM_INSNS];
    uint32_t  count;
} CmdStream;

static void cs_init(CmdStream* cs) {
    cs->count = 0u;
}

static void cs_push(CmdStream* cs, Q1_V4Insn insn) {
    CHECK(cs->count < MAX_STREAM_INSNS);
    cs->insns[cs->count++] = insn;
}

static void cs_push_vpu_prog(CmdStream* cs, uint32_t pop, uint32_t push,
                             uint32_t pc_base, const uint16_t* uops, uint32_t n_uops) {
    uint32_t pos = 0u;
    while (pos < n_uops) {
        uint32_t chunk = n_uops - pos;
        if (chunk > 6u)
            chunk = 6u;
        uint32_t p_pop  = (pos == 0u) ? pop : 0u;
        uint32_t p_push = (pos + chunk == n_uops) ? push : 0u;
        cs_push(cs, q1_v4_insn_vpu_prog(p_pop, p_push, pc_base + pos, chunk, uops + pos));
        pos += chunk;
    }
}

static Q1_Status cs_submit(Q1_Driver drv, Q1_DrvMem cmd_mem, const CmdStream* cs,
                           uint64_t* out_cycles) {
    size_t bytes = (size_t)cs->count * sizeof(Q1_V4Insn);
    CHECK(bytes <= Q1_DrvMemSize(cmd_mem));
    memcpy(Q1_DrvMemPtr(cmd_mem), cs->insns, bytes);
    CHECK(Q1_DrvMemSync(cmd_mem, 0u, bytes, Q1_SYNC_TO_DEVICE) == Q1_OK);
    return Q1_DrvSubmit(drv, cmd_mem, 0u, cs->count, out_cycles);
}

/* ---------------- 数据打包工具（对齐 hw/v4/QUANT_FORMATS.md） ---------------- */

static uint32_t fmt_words128(uint32_t fmt) {
    switch (fmt) {
    case Q1_V4_W_Q1:  return 1u;
    case Q1_V4_W_TQ1:
    case Q1_V4_W_W2:  return 2u;
    case Q1_V4_W_4B:  return 4u;
    case Q1_V4_W_I8:  return 8u;
    default:          return 0u;
    }
}

static uint32_t grp_scales128(uint32_t w_grp) {
    switch (w_grp) {
    case Q1_V4_WG_128: return 1u;
    case Q1_V4_WG_64:  return 2u;
    case Q1_V4_WG_32:  return 4u;
    default:           return 0u;
    }
}

/* 每列四个 G32 scale 各不相同，相邻四元组也不同。二的幂可直接用于 MXFP4。 */
static float g32_scale(uint32_t col, uint32_t kb, uint32_t group) {
    static const float scales[] = { 0.125f, 0.25f, 0.5f, 1.0f };
    return scales[(col + col / 4u + kb + group) % 4u];
}

/*
 * 将单列单 K128 的原始码字按 4 列条带化布局写入 DDR Data 缓冲区：
 *   w_data 逻辑视图：[k_word = 0 .. K*words128 - 1][n_quad = 0 .. N/4 - 1][col = 0..3][16 B]
 */
static void put_wgt_data_word(uint8_t* base, uint32_t n_cols, uint32_t k_word,
                              uint32_t col_idx, const uint8_t word16[16]) {
    uint32_t nc     = n_cols / 4u;
    uint32_t n_quad = col_idx / 4u;
    uint32_t lane   = col_idx % 4u;
    size_t beat_idx = ((size_t)k_word * nc + n_quad) * 4u + lane;
    memcpy(base + beat_idx * 16u, word16, 16u);
}

/*
 * 将单列单 K64 的紧凑 TQ1（13 B）按同序条带化布局写入 DDR 缓冲区：
 *   w_data 逻辑视图：[k_word = 0 .. K*2 - 1][n_quad = 0 .. N/4 - 1][col = 0..3][13 B]
 */
static void put_wgt_tq1_packed_word(uint8_t* base, uint32_t n_cols, uint32_t k_word,
                                    uint32_t col_idx, const uint8_t word13[13]) {
    uint32_t nc     = n_cols / 4u;
    uint32_t n_quad = col_idx / 4u;
    uint32_t lane   = col_idx % 4u;
    size_t word_idx = ((size_t)k_word * nc + n_quad) * 4u + lane;
    memcpy(base + word_idx * 13u, word13, 13u);
}

/*
 * 将单列单 K 组的 16-bit scale 写入 DDR Scale 缓冲区：
 *   w_scale 逻辑视图：[k_grp = 0 .. K*scales128 - 1][n_quad = 0 .. N/4 - 1][4 cols × 2 B]
 */
static void put_wgt_scale(uint8_t* base, uint32_t n_cols, uint32_t k_grp,
                          uint32_t col_idx, uint16_t scale_bits) {
    uint32_t nc     = n_cols / 4u;
    uint32_t n_quad = col_idx / 4u;
    uint32_t lane   = col_idx % 4u;
    size_t grp_idx  = (size_t)k_grp * nc + n_quad;
    uint8_t* dst    = base + grp_idx * 8u + lane * 2u;
    dst[0] = (uint8_t)(scale_bits & 0xFFu);
    dst[1] = (uint8_t)(scale_bits >> 8);
}

/* 写 Act 单个 Block128（INT8=128B, Q8_G128/Q8_G64=144B: 16B 头 + 128B qs） */
static void put_act_block(uint8_t* base, uint32_t act_fmt, uint32_t k_blocks,
                          uint32_t row, uint32_t kb,
                          uint16_t s0_bf16, uint16_t s1_bf16, const int8_t qs[128]) {
    CHECK(q1_v4_act_block_valid(qs));
    size_t blk_bytes = (act_fmt == Q1_V4_ACT_FMT_INT8) ? 128u : 144u;
    uint8_t* dst = base + ((size_t)row * k_blocks + kb) * blk_bytes;
    if (act_fmt == Q1_V4_ACT_FMT_INT8) {
        memcpy(dst, qs, 128u);
    } else {
        memset(dst, 0, 16u);
        dst[0] = (uint8_t)(s0_bf16 & 0xFFu);
        dst[1] = (uint8_t)(s0_bf16 >> 8);
        if (act_fmt == Q1_V4_ACT_FMT_Q8_G64) {
            dst[2] = (uint8_t)(s1_bf16 & 0xFFu);
            dst[3] = (uint8_t)(s1_bf16 >> 8);
        }
        memcpy(dst + 16u, qs, 128u);
    }
}

#endif
