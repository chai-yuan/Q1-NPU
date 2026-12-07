#ifndef Q1_ISA_V2_H
#define Q1_ISA_V2_H

/*
 * q1-isa-v2.h —— Q1-NPU hw/v2 64-bit 原子指令集编码辅助（纯头文件，零外部依赖）。
 *
 * 供 accel/q1-accel-v2.c 与 model/<family>/q1v2/ 专用推理包共同复用。
 */

#include <stdint.h>

#define Q1_V2_INSN_BYTES        8u
#define Q1_V2_TILE_M            32u
#define Q1_V2_TILE_N            128u
#define Q1_V2_TILE_K            128u
#define Q1_V2_WEIGHT_REC_BYTES  18u

/* v2 64-bit 操作码（对应 hw/v2/rtl/bnn_top_controller.sv） */
#define Q1_V2_OP_SET_SRC_STRIDE 0x01ull
#define Q1_V2_OP_SET_DST_STRIDE 0x02ull
#define Q1_V2_OP_LOAD_WEIGHT    0x10ull
#define Q1_V2_OP_COMPUTE        0x20ull
#define Q1_V2_OP_WRITEBACK      0x30ull

/* OP_COMPUTE 输入格式编码 */
#define Q1_V2_IN_MODE_BF16      0ull
#define Q1_V2_IN_MODE_I8        1ull
#define Q1_V2_IN_MODE_Q8_G128   2ull

static inline uint64_t q1_v2_insn_set_src_stride(uint32_t stride_bytes) {
    return ((uint64_t)stride_bytes << 32) | Q1_V2_OP_SET_SRC_STRIDE;
}

static inline uint64_t q1_v2_insn_set_dst_stride(uint32_t stride_bytes) {
    return ((uint64_t)stride_bytes << 32) | Q1_V2_OP_SET_DST_STRIDE;
}

static inline uint64_t q1_v2_insn_load_weight(uint32_t w_addr, uint32_t n_len) {
    return ((uint64_t)w_addr << 32) | ((uint64_t)(n_len & 0xFFFFu) << 16) | Q1_V2_OP_LOAD_WEIGHT;
}

static inline uint64_t q1_v2_insn_compute(uint32_t x_addr,
                                          uint32_t m_len,
                                          int accum,
                                          uint64_t input_mode) {
    return ((uint64_t)x_addr << 32) |
           (accum ? (1ull << 24) : 0ull) |
           ((input_mode & 0x3ull) << 25) |
           ((uint64_t)(m_len & 0xFFu) << 8) |
           Q1_V2_OP_COMPUTE;
}

static inline uint64_t q1_v2_insn_writeback(uint32_t y_addr) {
    return ((uint64_t)y_addr << 32) | Q1_V2_OP_WRITEBACK;
}

static inline void q1_v2_write_insn_le(uint8_t* dst, uint64_t insn) {
    for (int i = 0; i < 8; i++)
        dst[i] = (uint8_t)(insn >> (i * 8));
}

#endif /* Q1_ISA_V2_H */
