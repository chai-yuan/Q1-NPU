#ifndef Q1_ISA_V4_H
#define Q1_ISA_V4_H

/*
 * q1-isa-v4.h —— Q1-NPU hw/v4 128-bit 宏指令与 16-bit VPU 微指令编码器（纯头文件）。
 *
 * 严格对齐 hw/v4/rtl/q1_pkg.sv、hw/v4/ENCODING.md 与 hw/v4/QUANT_FORMATS.md：
 * - 四条独立顺序队列（LOAD / COMP / VPU / STORE）与 12 路全连接信号量掩码；
 * - 5 类量化权重格式（W_Q1 / W_TQ1 / W_W2 / W_4B / W_I8，并提供 W8 / A8 语义别名）；
 * - 3 类权重分组（WG_128 / WG_64 / WG_32）与平衡三进制码本生成器；
 * - 完整 22 条 VPU 16-bit 微指令编码及常用片上存储容量常量。
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------- 架构常量 ---------------- */

#define Q1_V4_INSN_BYTES        16u
#define Q1_V4_DMA_ALIGN         16u
#define Q1_V4_FIFO_DEPTH        16u
#define Q1_V4_VSP_DEPTH         512u  /* 每 Bank 512 × 16 B = 8 KiB，共 4 Bank */
#define Q1_V4_ACT_BLOCKS        128u  /* 每 Bank 128 × Block128 */
#define Q1_V4_WGT_DATA_WORDS    128u  /* 每列 128 × 16 B，共 4 列 = 8 KiB Data */
#define Q1_V4_WGT_SCALE_GROUPS  128u  /* 每 Bank 128 × 8 B = 64 × 16 B = 1 KiB Scale */
#define Q1_V4_ACC_WORDS         256u  /* 每 Bank 4 宏 × 256 字 × 4 元素 */
#define Q1_V4_PWL_ENTRIES       256u  /* 256 × 16 B（取低 32b: {intercept_bf16, slope_bf16}） */
#define Q1_V4_IMEM_DEPTH        128u

/* REG_ERR_CODE (0x1C) 错误位掩码 */
#define Q1_V4_ERR_DECODE        (1u << 0)
#define Q1_V4_ERR_SEM_OVERFLOW  (1u << 1)
#define Q1_V4_ERR_RD_RESP       (1u << 2)
#define Q1_V4_ERR_WR_RESP       (1u << 3)
#define Q1_V4_ERR_BUSY_LAUNCH   (1u << 4)
#define Q1_V4_ERR_LOAD_FAULT    (1u << 5)
#define Q1_V4_ERR_COMP_FAULT    (1u << 6)
#define Q1_V4_ERR_VPU_FAULT     (1u << 7)
#define Q1_V4_ERR_STORE_FAULT   (1u << 8)
#define Q1_V4_ERR_BASE_UNALIGN  (1u << 9)

/* 128-bit 宏指令（小端存放：lo 在前，hi 在后）。 */
typedef struct {
    uint64_t lo;
    uint64_t hi;
} Q1_V4Insn;

/* 四条指令队列编号 (queue_e) */
#define Q1_V4_Q_LOAD            0u
#define Q1_V4_Q_COMP            1u
#define Q1_V4_Q_VPU             2u
#define Q1_V4_Q_STORE           3u

/* 计算队列 self_q 指向 peer_q 的 3-bit 信号量掩码位（按编号升序跳过自身）。 */
#define Q1_V4_SEM(self_q, peer_q) \
    ((uint32_t)((peer_q) < (self_q) ? (1u << (peer_q)) : (1u << ((peer_q) - 1u))))

/* 主操作码 [3:0] */
#define Q1_V4_OP_LOAD           0x1u
#define Q1_V4_OP_GEMM           0x2u
#define Q1_V4_OP_SET_CODEBOOK   0x3u
#define Q1_V4_OP_VPU_PROG       0x4u
#define Q1_V4_OP_VPU_CFG        0x5u
#define Q1_V4_OP_VPU_EXEC       0x6u
#define Q1_V4_OP_STORE          0x7u
#define Q1_V4_OP_SYNC           0x8u
#define Q1_V4_OP_FINISH         0xFu

/* OP_LOAD 目标存储体 [11:10] */
#define Q1_V4_LD_WGT            0u
#define Q1_V4_LD_ACT            1u
#define Q1_V4_LD_VSP            2u
#define Q1_V4_LD_PWL            3u

/* OP_LOAD Wgt 子格式 [15:14] */
#define Q1_V4_WGT_SUB_DATA       0u
#define Q1_V4_WGT_SUB_SCALE      1u
#define Q1_V4_WGT_SUB_TQ1_PACKED 2u

/*
 * 将 64 个三值编码（0=0, 1=+1, 2=-1，其余视为 0）按自然小端 Base-3 紧密打包为 13 B：
 *   - out[0..11] 各存 5 个连续元素：d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4 (0..242)
 *   - out[12]    存末 4 个元素：    d0 + 3*d1 + 9*d2 + 27*d3         (0..80)
 */
static inline void q1_v4_pack_tq1_k64(const uint8_t trits[64], uint8_t out[13]) {
    for (unsigned b = 0u; b < 12u; b++) {
        unsigned v = 0u, p = 1u;
        for (unsigned j = 0u; j < 5u; j++) {
            unsigned d = trits[b * 5u + j];
            if (d > 2u) d = 0u;
            v += d * p;
            p *= 3u;
        }
        out[b] = (uint8_t)v;
    }
    unsigned v = 0u, p = 1u;
    for (unsigned j = 0u; j < 4u; j++) {
        unsigned d = trits[60u + j];
        if (d > 2u) d = 0u;
        v += d * p;
        p *= 3u;
    }
    out[12] = (uint8_t)v;
}

/* 计算 count 个紧凑 TQ1 输出字（13 B/字）所需的 16 B DMA 拍数。 */
static inline uint32_t q1_v4_tq1_packed_beats(uint32_t words) {
    return (words * 13u + 15u) >> 4;
}

/* OP_LOAD Act 格式 [15:14]。三种格式只允许 [-127,127]，W_I8 权重可用 -128。 */
#define Q1_V4_ACT_FMT_INT8      0u
#define Q1_V4_ACT_FMT_Q8_G128   1u
#define Q1_V4_ACT_FMT_Q8_G64    2u

/* 打包前检查整个 Block128。LOAD 直接搬运数据，不检查激活码值。 */
static inline int q1_v4_act_block_valid(const int8_t qs[128]) {
    for (unsigned i = 0; i < 128; i++)
        if (qs[i] == INT8_MIN)
            return 0;
    return 1;
}

/* OP_GEMM 权重格式 [15:13] (weight_e) */
#define Q1_V4_W_Q1              0u
#define Q1_V4_W_TQ1             1u
#define Q1_V4_W_W2              2u
#define Q1_V4_W_4B              3u
#define Q1_V4_W_I8              4u
/* 软件语义别名（对应 ENV_TODO.md §2）：W8 (FP16 scale) 与 A8/KV8 (BF16 scale) */
#define Q1_V4_W_W8              Q1_V4_W_I8
#define Q1_V4_W_A8              Q1_V4_W_I8
#define Q1_V4_W_KV8             Q1_V4_W_I8

/* OP_GEMM 权重分组 [31:30] (wgrp_e) */
#define Q1_V4_WG_128            0u
#define Q1_V4_WG_64             1u
#define Q1_V4_WG_32             2u

/* VPU AGU target (3-bit) */
#define Q1_V4_AGU_VSP0          0u
#define Q1_V4_AGU_VSP1          1u
#define Q1_V4_AGU_VSP2          2u
#define Q1_V4_AGU_VSP3          3u
#define Q1_V4_AGU_ACC0          4u
#define Q1_V4_AGU_ACC1          5u
#define Q1_V4_AGU_ACT           6u

/* ---------------- 128-bit 位域辅助 ---------------- */

static inline void q1_v4_put_bits(Q1_V4Insn* insn, unsigned bit_lo, unsigned width, uint64_t val) {
    uint64_t mask = (width >= 64u) ? ~UINT64_C(0) : ((UINT64_C(1) << width) - 1u);
    val &= mask;
    if (bit_lo + width <= 64u) {
        insn->lo |= (val << bit_lo);
    } else if (bit_lo >= 64u) {
        insn->hi |= (val << (bit_lo - 64u));
    } else {
        unsigned lo_bits = 64u - bit_lo;
        insn->lo |= (val << bit_lo);
        insn->hi |= (val >> lo_bits);
    }
}

static inline Q1_V4Insn q1_v4_insn_header(uint32_t opcode, uint32_t pop_mask, uint32_t push_mask) {
    Q1_V4Insn insn = { 0u, 0u };
    q1_v4_put_bits(&insn, 0u, 4u, opcode);
    q1_v4_put_bits(&insn, 4u, 3u, pop_mask);
    q1_v4_put_bits(&insn, 7u, 3u, push_mask);
    return insn;
}

/* ---------------- 宏指令构造器 ---------------- */

static inline Q1_V4Insn q1_v4_insn_load(uint32_t pop_mask, uint32_t push_mask,
                                        uint32_t target, uint32_t bank, uint32_t fmt,
                                        uint32_t offset, uint32_t addr, uint32_t stride,
                                        uint32_t rows, uint32_t count) {
    Q1_V4Insn insn = q1_v4_insn_header(Q1_V4_OP_LOAD, pop_mask, push_mask);
    q1_v4_put_bits(&insn, 10u, 2u, target);
    q1_v4_put_bits(&insn, 12u, 2u, bank);
    q1_v4_put_bits(&insn, 14u, 2u, fmt);
    q1_v4_put_bits(&insn, 16u, 10u, offset);
    q1_v4_put_bits(&insn, 32u, 32u, addr);
    q1_v4_put_bits(&insn, 64u, 32u, stride);
    q1_v4_put_bits(&insn, 96u, 16u, rows);
    q1_v4_put_bits(&insn, 112u, 16u, count);
    return insn;
}

static inline Q1_V4Insn q1_v4_insn_store(uint32_t pop_mask, uint32_t push_mask,
                                         uint32_t vsp_bank, uint32_t vsp_offset,
                                         uint32_t addr, uint32_t stride,
                                         uint32_t rows, uint32_t byte_count) {
    Q1_V4Insn insn = q1_v4_insn_header(Q1_V4_OP_STORE, pop_mask, push_mask);
    q1_v4_put_bits(&insn, 10u, 2u, 0u);
    q1_v4_put_bits(&insn, 12u, 2u, vsp_bank);
    q1_v4_put_bits(&insn, 14u, 2u, 0u);
    q1_v4_put_bits(&insn, 16u, 10u, vsp_offset);
    q1_v4_put_bits(&insn, 32u, 32u, addr);
    q1_v4_put_bits(&insn, 64u, 32u, stride);
    q1_v4_put_bits(&insn, 96u, 16u, rows);
    q1_v4_put_bits(&insn, 112u, 16u, byte_count);
    return insn;
}

typedef struct {
    uint32_t act_bank;
    uint32_t wgt_bank;
    uint32_t acc_bank;
    uint32_t fmt;            /* Q1_V4_W_* */
    uint32_t act_g64;        /* 0=G128, 1=G64 */
    uint32_t decode_1d;      /* 0=Prefill 2D, 1=Decode 1D (M=1) */
    uint32_t accum;          /* 0=首块覆盖, 1=读加写 */
    uint32_t scale_bf16;     /* 0=FP16 w_scale, 1=BF16/E8M0 w_scale */
    uint32_t acc_base;       /* Prefill: 0..255, Decode: 0..1023 */
    uint32_t w_grp;          /* Q1_V4_WG_128 / 64 / 32 */
    uint32_t m;              /* 行数 (>=1) */
    uint32_t n;              /* 输出列数 (4 的倍数, >=4) */
    uint32_t k;              /* Block128 块数 (>=1) */
    uint32_t k_stride;       /* Act K 步长 (Block128) */
    uint32_t row_stride;     /* Act 行步长 (Block128) */
    uint32_t act_base;       /* Act 起始 Block128 (0..127) */
    uint32_t wgt_base;       /* Wgt Data 四列字基址 (0..127) */
    uint32_t wgt_scale_base; /* Wgt Scale 8B 组基址 (0..127) */
} Q1_V4GemmParams;

static inline Q1_V4Insn q1_v4_insn_gemm(uint32_t pop_mask, uint32_t push_mask,
                                        const Q1_V4GemmParams* g) {
    Q1_V4Insn insn = q1_v4_insn_header(Q1_V4_OP_GEMM, pop_mask, push_mask);
    q1_v4_put_bits(&insn, 10u, 1u, g->act_bank);
    q1_v4_put_bits(&insn, 11u, 1u, g->wgt_bank);
    q1_v4_put_bits(&insn, 12u, 1u, g->acc_bank);
    q1_v4_put_bits(&insn, 13u, 3u, g->fmt);
    q1_v4_put_bits(&insn, 16u, 1u, g->act_g64);
    q1_v4_put_bits(&insn, 17u, 1u, g->decode_1d);
    q1_v4_put_bits(&insn, 18u, 1u, g->accum);
    q1_v4_put_bits(&insn, 19u, 1u, g->scale_bf16);
    q1_v4_put_bits(&insn, 20u, 10u, g->acc_base);
    q1_v4_put_bits(&insn, 30u, 2u, g->w_grp);
    q1_v4_put_bits(&insn, 32u, 8u, g->m);
    q1_v4_put_bits(&insn, 40u, 16u, g->n);
    q1_v4_put_bits(&insn, 56u, 8u, g->k);
    q1_v4_put_bits(&insn, 64u, 8u, g->k_stride);
    q1_v4_put_bits(&insn, 72u, 8u, g->row_stride);
    q1_v4_put_bits(&insn, 80u, 7u, g->act_base);
    q1_v4_put_bits(&insn, 87u, 7u, g->wgt_base);
    q1_v4_put_bits(&insn, 94u, 7u, g->wgt_scale_base);
    return insn;
}

static inline Q1_V4Insn q1_v4_insn_set_codebook(uint32_t pop_mask, uint32_t push_mask,
                                                uint32_t passes, uint32_t radix3,
                                                int32_t exp_bias,
                                                uint32_t lut0, uint32_t lut1, uint32_t lut2) {
    Q1_V4Insn insn = q1_v4_insn_header(Q1_V4_OP_SET_CODEBOOK, pop_mask, push_mask);
    q1_v4_put_bits(&insn, 10u, 2u, passes);
    q1_v4_put_bits(&insn, 12u, 1u, radix3);
    q1_v4_put_bits(&insn, 13u, 4u, (uint32_t)exp_bias & 0xFu);
    q1_v4_put_bits(&insn, 32u, 32u, lut0);
    q1_v4_put_bits(&insn, 64u, 32u, lut1);
    q1_v4_put_bits(&insn, 96u, 32u, lut2);
    return insn;
}

/*
 * 由整数值表自动生成平衡三进制码本 (radix3=1)：
 *   passes=2 覆盖 [-4, +4]，passes=3 覆盖 [-13, +13]。
 *   实际还原值 = values[idx] * 2^(exp_bias)。
 */
static inline Q1_V4Insn q1_v4_codebook_radix3_from_ints(uint32_t pop_mask, uint32_t push_mask,
                                                        const int8_t* values, uint32_t count,
                                                        uint32_t passes, int32_t exp_bias) {
    uint32_t lut[3] = { 0u, 0u, 0u };
    for (uint32_t idx = 0u; idx < count && idx < 16u; idx++) {
        int v = (int)values[idx];
        for (uint32_t p = 0u; p < passes && p < 3u; p++) {
            int r = v % 3;
            v /= 3;
            if (r == 2) {
                r = -1;
                v += 1;
            } else if (r == -2) {
                r = 1;
                v -= 1;
            }
            if (r == 1)
                lut[p] |= (1u << idx);
            else if (r == -1)
                lut[p] |= (1u << (16u + idx));
        }
    }
    return q1_v4_insn_set_codebook(pop_mask, push_mask, passes, 1u, exp_bias,
                                   lut[0], lut[1], lut[2]);
}

static inline Q1_V4Insn q1_v4_insn_vpu_prog(uint32_t pop_mask, uint32_t push_mask,
                                            uint32_t pc_base, uint32_t count,
                                            const uint16_t* uops) {
    Q1_V4Insn insn = q1_v4_insn_header(Q1_V4_OP_VPU_PROG, pop_mask, push_mask);
    q1_v4_put_bits(&insn, 10u, 7u, pc_base);
    q1_v4_put_bits(&insn, 17u, 3u, count);
    for (uint32_t i = 0u; i < count && i < 6u; i++)
        q1_v4_put_bits(&insn, 32u + i * 16u, 16u, uops[i]);
    return insn;
}

typedef struct {
    uint32_t dual_row;
    uint32_t g64;
    uint32_t act_bank;
    uint32_t outer_stride[3];
    uint32_t inner_step[3];
    uint32_t half_offset[3];
    uint32_t row1_stride;
    uint16_t imm0;
    uint16_t imm1;
} Q1_V4VpuCfg;

static inline Q1_V4Insn q1_v4_insn_vpu_cfg(uint32_t pop_mask, uint32_t push_mask,
                                           const Q1_V4VpuCfg* c) {
    Q1_V4Insn insn = q1_v4_insn_header(Q1_V4_OP_VPU_CFG, pop_mask, push_mask);
    q1_v4_put_bits(&insn, 10u, 1u, c->dual_row);
    q1_v4_put_bits(&insn, 11u, 1u, c->g64);
    q1_v4_put_bits(&insn, 12u, 1u, c->act_bank);
    for (uint32_t j = 0u; j < 3u; j++) {
        q1_v4_put_bits(&insn, 13u + j * 10u, 10u, c->outer_stride[j]);
        q1_v4_put_bits(&insn, 43u + j * 4u, 4u, c->inner_step[j]);
        q1_v4_put_bits(&insn, 55u + j * 8u, 8u, c->half_offset[j]);
    }
    q1_v4_put_bits(&insn, 79u, 10u, c->row1_stride);
    q1_v4_put_bits(&insn, 89u, 16u, c->imm0);
    q1_v4_put_bits(&insn, 105u, 16u, c->imm1);
    return insn;
}

typedef struct {
    uint32_t target; /* Q1_V4_AGU_* (0..6) */
    uint32_t fmt;    /* 预留，写 0 */
    uint32_t base;   /* 10-bit 起始地址 */
} Q1_V4AguDesc;

typedef struct {
    uint32_t     pc;
    uint32_t     outer_m1;
    uint32_t     inner_m1;
    Q1_V4AguDesc agu[3];
    uint16_t     imm0;
    uint32_t     override_imm;
} Q1_V4VpuExec;

static inline Q1_V4Insn q1_v4_insn_vpu_exec(uint32_t pop_mask, uint32_t push_mask,
                                            const Q1_V4VpuExec* e) {
    Q1_V4Insn insn = q1_v4_insn_header(Q1_V4_OP_VPU_EXEC, pop_mask, push_mask);
    q1_v4_put_bits(&insn, 10u, 7u, e->pc);
    q1_v4_put_bits(&insn, 17u, 8u, e->outer_m1);
    q1_v4_put_bits(&insn, 25u, 9u, e->inner_m1);
    for (uint32_t j = 0u; j < 3u; j++) {
        unsigned off = 34u + j * 15u;
        q1_v4_put_bits(&insn, off + 0u, 10u, e->agu[j].base);
        q1_v4_put_bits(&insn, off + 10u, 2u, e->agu[j].fmt);
        q1_v4_put_bits(&insn, off + 12u, 3u, e->agu[j].target);
    }
    q1_v4_put_bits(&insn, 79u, 16u, e->imm0);
    q1_v4_put_bits(&insn, 95u, 1u, e->override_imm);
    return insn;
}

static inline Q1_V4Insn q1_v4_insn_sync(uint32_t queue, uint32_t pop_mask, uint32_t push_mask) {
    Q1_V4Insn insn = q1_v4_insn_header(Q1_V4_OP_SYNC, pop_mask, push_mask);
    q1_v4_put_bits(&insn, 10u, 2u, queue);
    return insn;
}

static inline Q1_V4Insn q1_v4_insn_finish(void) {
    return q1_v4_insn_header(Q1_V4_OP_FINISH, 0u, 0u);
}

/* ---------------- 16-bit VPU 微指令编码器 ---------------- */

#define Q1_V4_UOP_VADD          0u
#define Q1_V4_UOP_VSUB          1u
#define Q1_V4_UOP_VMUL          2u
#define Q1_V4_UOP_VFMA          3u
#define Q1_V4_UOP_VMAX          4u
#define Q1_V4_UOP_VMIN          5u
#define Q1_V4_UOP_VABS          6u
#define Q1_V4_UOP_VRELU         7u
#define Q1_V4_UOP_VPWL          8u
#define Q1_V4_UOP_VEXP2_PREP    9u
#define Q1_V4_UOP_VLDEXP        10u
#define Q1_V4_UOP_VQUANT_ST     11u
#define Q1_V4_UOP_VRED_SUM      12u
#define Q1_V4_UOP_VRED_MAX      13u
#define Q1_V4_UOP_SALU          14u
#define Q1_V4_UOP_SRSQRT        15u
#define Q1_V4_UOP_SRECIP        16u
#define Q1_V4_UOP_VLD           17u
#define Q1_V4_UOP_VST           18u
#define Q1_V4_UOP_AGU_CTRL      19u
#define Q1_V4_UOP_LOOP          20u
#define Q1_V4_UOP_HALT          21u

/* 向量源编码 (3-bit): 0..3 为 v0..v3, 4..7 为 s0..s3 广播 */
#define Q1_V4_VSRC_V(i)         ((uint32_t)((i) & 3u))
#define Q1_V4_VSRC_S(i)         ((uint32_t)(4u | ((i) & 3u)))

/* 标量源编码 (3-bit): 0..3 为 s0..s3, 4=imm0, 5=imm1, 6=0.0, 7=1.0 */
#define Q1_V4_SSRC_S(i)         ((uint32_t)((i) & 3u))
#define Q1_V4_SSRC_IMM0         4u
#define Q1_V4_SSRC_IMM1         5u
#define Q1_V4_SSRC_ZERO         6u
#define Q1_V4_SSRC_ONE          7u

/* 向量指令标志 [1:0] */
#define Q1_V4_VFLG_NONE         0u
#define Q1_V4_VFLG_NEG_A        1u
#define Q1_V4_VFLG_ABS_A        2u

/* SALU 操作码 [1:0] */
#define Q1_V4_SALU_ADD          0u
#define Q1_V4_SALU_MUL          1u
#define Q1_V4_SALU_MOV_B        2u

static inline uint16_t q1_v4_uop_r(uint32_t op, uint32_t dst, uint32_t ra, uint32_t rb, uint32_t flags) {
    return (uint16_t)(((op & 0x1Fu) << 11) | ((dst & 3u) << 8) |
                      ((ra & 7u) << 5) | ((rb & 7u) << 2) | (flags & 3u));
}

static inline uint16_t q1_v4_uop_vld(uint32_t reg, uint32_t agu, uint32_t add_half, uint32_t inc) {
    return (uint16_t)((Q1_V4_UOP_VLD << 11) | ((reg & 3u) << 8) | ((agu & 3u) << 6) |
                      ((add_half & 1u) << 1) | (inc & 1u));
}

static inline uint16_t q1_v4_uop_vst(uint32_t reg, uint32_t agu, uint32_t add_half, uint32_t inc) {
    return (uint16_t)((Q1_V4_UOP_VST << 11) | ((reg & 3u) << 8) | ((agu & 3u) << 6) |
                      ((add_half & 1u) << 1) | (inc & 1u));
}

static inline uint16_t q1_v4_uop_vquant_st(uint32_t reg, uint32_t agu, uint32_t is_scale,
                                           uint32_t add_half, uint32_t inc) {
    return (uint16_t)((Q1_V4_UOP_VQUANT_ST << 11) | ((reg & 3u) << 8) | ((agu & 3u) << 6) |
                      ((is_scale & 1u) << 2) | ((add_half & 1u) << 1) | (inc & 1u));
}

/* agu_sel: 0..2 单路, 3=全部; next_row: 0=回绕行首, 1=前进到下一行 */
static inline uint16_t q1_v4_uop_agu_ctrl(uint32_t agu_sel, uint32_t next_row) {
    return (uint16_t)((Q1_V4_UOP_AGU_CTRL << 11) | ((agu_sel & 3u) << 9) | (next_row & 1u));
}

/* is_outer: 0=内循环, 1=外循环; no_auto_next: 外循环时 1 禁止自动前进下一行 */
static inline uint16_t q1_v4_uop_loop(uint32_t is_outer, uint32_t target_pc, uint32_t no_auto_next) {
    return (uint16_t)((Q1_V4_UOP_LOOP << 11) | ((is_outer & 1u) << 9) |
                      ((target_pc & 0x7Fu) << 2) | (no_auto_next & 1u));
}

static inline uint16_t q1_v4_uop_halt(void) {
    return (uint16_t)(Q1_V4_UOP_HALT << 11);
}

#ifdef __cplusplus
}
#endif

#endif /* Q1_ISA_V4_H */
