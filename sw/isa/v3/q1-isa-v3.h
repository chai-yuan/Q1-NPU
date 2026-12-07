#ifndef Q1_ISA_V3_H
#define Q1_ISA_V3_H

/*
 * q1-isa-v3.h —— Q1-NPU hw/v3 128-bit 解耦指令集编码与 PWL LUT 辅助（纯头文件）。
 *
 * 严格对齐 hw/v3/rtl/q1_pkg.sv 与 hw/v3/rtl/q1_fetch_unit.sv，
 * 供 accel/q1-accel-v3.c、model/<family>/q1v3/ 专用推理包及离线校验器共同复用。
 */

#include <stdint.h>

#define Q1_V3_INSN_BYTES        16u
#define Q1_V3_FIFO_DEPTH        32u
#define Q1_V3_MAX_ROWS          32u
#define Q1_V3_MAX_COLS          128u
#define Q1_V3_TILE_K            128u
#define Q1_V3_WGT_SLOTS         4u
#define Q1_V3_ACT_SLOTS         128u
#define Q1_V3_WEIGHT_REC_BYTES  18u
#define Q1_V3_PWL_ENTRIES       66u
#define Q1_V3_PWL_BYTES         (Q1_V3_PWL_ENTRIES * 4u) /* 264 B */

/* 128-bit 指令结构（小端存放：lo 在前，hi 在后）。 */
typedef struct {
    uint64_t lo;
    uint64_t hi;
} Q1_V3Insn;

/* 操作码 lo[3:0] */
#define Q1_V3_OP_LOAD           0x1ull
#define Q1_V3_OP_GEMM           0x2ull
#define Q1_V3_OP_STORE          0x3ull
#define Q1_V3_OP_SYNC           0x4ull
#define Q1_V3_OP_FINISH         0xFull

/* 信号量依赖位 lo[7:4] */
#define Q1_V3_DEP_NONE          0x0u
#define Q1_V3_DEP_POP_PREV      (1u << 0) /* lo[4] */
#define Q1_V3_DEP_POP_NEXT      (1u << 1) /* lo[5] */
#define Q1_V3_DEP_PUSH_PREV     (1u << 2) /* lo[6] */
#define Q1_V3_DEP_PUSH_NEXT     (1u << 3) /* lo[7] */

/* OP_LOAD 目标存储体 lo[10:8] */
#define Q1_V3_DST_WGT            0u
#define Q1_V3_DST_ACT            1u
#define Q1_V3_DST_AUX_MAT        2u
#define Q1_V3_DST_AUX_SCALE_BIAS 3u
#define Q1_V3_DST_PWL_LUT        4u

/* OP_LOAD 源格式 lo[13:12] */
#define Q1_V3_ACT_FMT_BF16       0u
#define Q1_V3_ACT_FMT_INT8       1u
#define Q1_V3_ACT_FMT_Q8_G128    2u

#define Q1_V3_AUX_FMT_SCALE      0u
#define Q1_V3_AUX_FMT_BIAS       1u

/* OP_STORE 激活模式 lo[13:12] */
#define Q1_V3_ACT_MODE_NONE      0u
#define Q1_V3_ACT_MODE_RELU      1u
#define Q1_V3_ACT_MODE_PWL_LUT   2u

/* OP_STORE 二元融合模式 lo[15:14] */
#define Q1_V3_FUSE_NONE          0u
#define Q1_V3_FUSE_ADD           1u
#define Q1_V3_FUSE_MUL           2u

/* OP_STORE 输出格式 lo[16] */
#define Q1_V3_OUT_FMT_BF16       0u
#define Q1_V3_OUT_FMT_Q8_G128    1u

/* OP_SYNC 目标队列 lo[9:8] */
#define Q1_V3_QUEUE_LOAD         0u
#define Q1_V3_QUEUE_COMPUTE      1u
#define Q1_V3_QUEUE_STORE        2u

static inline Q1_V3Insn q1_v3_insn_load(uint32_t dep_flags,
                                        uint32_t dst_target,
                                        uint32_t dst_bank,
                                        uint32_t src_fmt,
                                        uint32_t sram_slot,
                                        uint32_t count_outer,
                                        uint32_t count_inner,
                                        uint32_t act_k_stride,
                                        uint32_t dram_addr,
                                        uint32_t dram_stride) {
    Q1_V3Insn insn;
    insn.lo = Q1_V3_OP_LOAD |
              ((uint64_t)(dep_flags   & 0x0Fu) << 4)  |
              ((uint64_t)(dst_target  & 0x07u) << 8)  |
              ((uint64_t)(dst_bank    & 0x01u) << 11) |
              ((uint64_t)(src_fmt     & 0x03u) << 12) |
              ((uint64_t)(sram_slot   & 0xFFu) << 16) |
              ((uint64_t)(count_outer & 0xFFu) << 24) |
              ((uint64_t)(count_inner & 0xFFFFu) << 32) |
              ((uint64_t)(act_k_stride & 0xFFu) << 48);
    insn.hi = (uint64_t)dram_addr | ((uint64_t)dram_stride << 32);
    return insn;
}

static inline Q1_V3Insn q1_v3_insn_gemm(uint32_t dep_flags,
                                        uint32_t act_bank,
                                        uint32_t wgt_bank,
                                        uint32_t acc_bank,
                                        uint32_t accum_en,
                                        uint32_t k_groups,
                                        uint32_t rows_m,
                                        uint32_t cols_n,
                                        uint32_t act_slot_base,
                                        uint32_t act_k_stride,
                                        uint32_t wgt_slot_base) {
    Q1_V3Insn insn;
    insn.lo = Q1_V3_OP_GEMM |
              ((uint64_t)(dep_flags     & 0x0Fu) << 4)  |
              ((uint64_t)(act_bank      & 0x01u) << 8)  |
              ((uint64_t)(wgt_bank      & 0x01u) << 9)  |
              ((uint64_t)(acc_bank      & 0x01u) << 10) |
              ((uint64_t)(accum_en      & 0x01u) << 11) |
              ((uint64_t)(k_groups      & 0x0Fu) << 12) |
              ((uint64_t)(rows_m        & 0xFFu) << 16) |
              ((uint64_t)(cols_n        & 0xFFu) << 24) |
              ((uint64_t)(act_slot_base & 0xFFu) << 32) |
              ((uint64_t)(act_k_stride  & 0xFFu) << 40) |
              ((uint64_t)(wgt_slot_base & 0x03u) << 48);
    insn.hi = 0ull;
    return insn;
}

static inline Q1_V3Insn q1_v3_insn_store(uint32_t dep_flags,
                                         uint32_t acc_bank,
                                         uint32_t aux_bank,
                                         uint32_t scale_en,
                                         uint32_t bias_en,
                                         uint32_t act_mode,
                                         uint32_t fuse_mode,
                                         uint32_t out_fmt,
                                         uint32_t rows_m,
                                         uint32_t cols_n,
                                         uint32_t dram_dst_addr,
                                         uint32_t dram_dst_stride) {
    Q1_V3Insn insn;
    insn.lo = Q1_V3_OP_STORE |
              ((uint64_t)(dep_flags & 0x0Fu) << 4)  |
              ((uint64_t)(acc_bank  & 0x01u) << 8)  |
              ((uint64_t)(aux_bank  & 0x01u) << 9)  |
              ((uint64_t)(scale_en  & 0x01u) << 10) |
              ((uint64_t)(bias_en   & 0x01u) << 11) |
              ((uint64_t)(act_mode  & 0x03u) << 12) |
              ((uint64_t)(fuse_mode & 0x03u) << 14) |
              ((uint64_t)(out_fmt   & 0x01u) << 16) |
              ((uint64_t)(rows_m    & 0xFFu) << 24) |
              ((uint64_t)(cols_n    & 0xFFFFu) << 32);
    insn.hi = (uint64_t)dram_dst_addr | ((uint64_t)dram_dst_stride << 32);
    return insn;
}

static inline Q1_V3Insn q1_v3_insn_sync(uint32_t dep_flags, uint32_t target_q) {
    Q1_V3Insn insn;
    insn.lo = Q1_V3_OP_SYNC |
              ((uint64_t)(dep_flags & 0x0Fu) << 4) |
              ((uint64_t)(target_q  & 0x03u) << 8);
    insn.hi = 0ull;
    return insn;
}

static inline Q1_V3Insn q1_v3_insn_finish(uint32_t pop_prev) {
    Q1_V3Insn insn;
    insn.lo = Q1_V3_OP_FINISH | ((uint64_t)(pop_prev ? 1u : 0u) << 4);
    insn.hi = 0ull;
    return insn;
}

static inline void q1_v3_write_insn_le(uint8_t* dst, Q1_V3Insn insn) {
    for (int i = 0; i < 8; i++)
        dst[i] = (uint8_t)(insn.lo >> (i * 8));
    for (int i = 0; i < 8; i++)
        dst[8 + i] = (uint8_t)(insn.hi >> (i * 8));
}

static inline Q1_V3Insn q1_v3_read_insn_le(const uint8_t* src) {
    Q1_V3Insn insn = {0, 0};
    for (int i = 0; i < 8; i++)
        insn.lo |= ((uint64_t)src[i]) << (i * 8);
    for (int i = 0; i < 8; i++)
        insn.hi |= ((uint64_t)src[8 + i]) << (i * 8);
    return insn;
}

#endif /* Q1_ISA_V3_H */
