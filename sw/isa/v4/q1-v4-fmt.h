#ifndef Q1_V4_FMT_H
#define Q1_V4_FMT_H

/*
 * q1-v4-fmt.h —— Q1-NPU hw/v4 权重/激活格式协议表、码本预设与 DDR 离线/在线打包器。
 *
 * 设计定位（协议薄共享，调度按模型专写）：
 * 1. 集中维护 GGUF 权重类型（及动态 KV8/W8 矩阵）与 hw/v4 硬件编码的唯一映射：
 *    hw_fmt / hw_grp / scale_bf16 / load_sub_fmt / 码本 / 单 Bank 容量 / 推荐激活格式；
 * 2. 集中维护 v4 三种激活格式（INT8 / Q8_G128 / Q8_G64）的硬件加载字段、步长与合法性矩阵；
 * 3. 提供严格对齐 hw/v4/QUANT_FORMATS.md 的 4 列条带 Data+Scale 分离打包与激活量化打包，
 *    供所有 *_q1v4.so 推理包与 sw/tests/ 共用，零 driver 依赖。
 */

#include "q1-isa-v4.h"
#include "../../model/model.h"
#include "../../util/q1-gguf.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* hw/v4 预置码本编号（仅对 W_W2 / W_4B 生效；W_Q1 / W_TQ1 / W_I8 自动屏蔽码本）。 */
typedef enum {
    Q1_V4_CB_NONE     = 0,    /* 无需码本（W_Q1 / W_TQ1 / W_I8） */
    Q1_V4_CB_W2_SYM   = 1,    /* 2-bit 对称 {-3, -1, +1, +3}, 2-pass radix-3, bias=0 */
    Q1_V4_CB_INT4_Q4  = 2,    /* GGUF Q4_0 / 有符号偏移 [-8, +7], 3-pass radix-3, bias=0 */
    Q1_V4_CB_MXFP4    = 3,    /* OCP MXFP4 E2M1, 3-pass radix-3, bias=-1 */
    Q1_V4_CB_INT4_SYM = 4,    /* 4-bit 对称 [-7, +7], 3-pass radix-3, bias=0 */
    Q1_V4_CB_UNKNOWN  = 0xFF  /* 仅用于 CmdBuf 初始未知态，不作为有效码本 */
} Q1_V4CodebookId;

/* hw/v4 权重格式静态描述符（只读单例指针，由查表函数返回）。 */
typedef struct {
    uint32_t        gguf_type;       /* 来源 Q1_GgufType；非 GGUF 动态矩阵（如 KV8/原生格式）为 UINT32_MAX */
    const char*     name;            /* 稳定名称，如 "Q1_0" / "PTQ1_0" / "TQ1_0" / "Q4_0" / "MXFP4" / "KV8_G64" */
    uint8_t         hw_fmt;          /* Q1_V4_W_Q1 / W_TQ1 / W_W2 / W_4B / W_I8 */
    uint8_t         hw_grp;          /* Q1_V4_WG_128 / WG_64 / WG_32 */
    uint8_t         scale_bf16;      /* 0=FP16 w_scale，1=BF16 (含 OCP E8M0 补尾数) */
    uint8_t         load_sub_fmt;    /* Q1_V4_WGT_SUB_DATA(0) 或 Q1_V4_WGT_SUB_TQ1_PACKED(2) */
    uint8_t         words_per_k128;  /* 每 K128 每列片上 16B 数据字数：1 / 2 / 4 / 8 */
    uint8_t         scales_per_k128; /* 每 K128 每 4 列 8B Scale 组数：1 / 2 / 4 */
    uint8_t         max_blocks_bank; /* 单 Wgt Bank (9 KiB) 最大 (K128 * N/4) 块数：128 / 64 / 32 / 16 */
    Q1_V4CodebookId codebook;        /* 所需码本（无需码本为 Q1_V4_CB_NONE） */
    Q1_ActQuant     default_act;     /* 该权重格式在 v4 上的推荐默认激活格式 */
} Q1_V4WgtSpec;

/* hw/v4 激活格式静态描述符（只读单例指针，由查表函数返回）。 */
typedef struct {
    Q1_ActQuant quant;          /* Q1_ACT_QUANT_I8 / Q8_G128 / Q8_G64 */
    const char* name;           /* "INT8" / "Q8_G128" / "Q8_G64" */
    uint8_t     hw_load_fmt;    /* Q1_V4_ACT_FMT_INT8 / Q8_G128 / Q8_G64 */
    uint8_t     hw_act_g64;     /* 0 或 1，同步供给 OP_GEMM.act_g64 与 OP_VPU_CFG.g64 */
    uint8_t     group_size;     /* 128 (INT8/Q8_G128) 或 64 (Q8_G64) */
    uint16_t    block128_bytes; /* 每 Block128 在 DDR 中的字节数：128 (INT8) 或 144 (Q8) */
} Q1_V4ActSpec;

/* ---------------- 格式查表、组合校验与码本指令 ---------------- */

/* 按 GGUF 类型查询 v4 硬件权重规格；无法无损映射到 v4（如 F32/Q8_0 G32）返回 NULL。 */
const Q1_V4WgtSpec* q1_v4_wgt_spec_from_gguf(uint32_t gguf_type);

/*
 * 面向动态右矩阵与非 GGUF 原生格式的权重规格查询（对应 hw/v4/ENV_TODO.md §2）：
 * - w8(hw_grp)：W_I8 + FP16 scale（hw_grp 仅支持 WG_128 / WG_64）；
 * - kv8(hw_grp)：W_I8 + BF16 scale，供 Attention KV-Cache 矩阵乘复用（WG_128 / WG_64）；
 * - native(...)：查询任意合法原生 (hw_fmt, hw_grp, scale_bf16, codebook) 组合；非法返回 NULL。
 */
const Q1_V4WgtSpec* q1_v4_wgt_spec_w8(uint32_t hw_grp);
const Q1_V4WgtSpec* q1_v4_wgt_spec_kv8(uint32_t hw_grp);
const Q1_V4WgtSpec* q1_v4_wgt_spec_native(uint32_t hw_fmt, uint32_t hw_grp,
                                          uint32_t scale_bf16, Q1_V4CodebookId cb);

/* 查询 v4 激活格式规格（仅接受 I8 / Q8_G128 / Q8_G64，其余返回 NULL）。 */
const Q1_V4ActSpec* q1_v4_act_spec(Q1_ActQuant quant);

/* 若 req == Q1_ACT_QUANT_AUTO，则按 w->default_act 解析；否则按 req 查询并校验组合合法性。 */
const Q1_V4ActSpec* q1_v4_resolve_act_spec(const Q1_V4WgtSpec* w, Q1_ActQuant req);

/* 校验 (w, a) 是否满足 hw/v4 合法分组与格式矩阵（防止发射后触发硬件 COMP_FAULT）。 */
int q1_v4_combo_valid(const Q1_V4WgtSpec* w, const Q1_V4ActSpec* a);

/* 生成指定预置码本的 OP_SET_CODEBOOK 宏指令（cb 非法或为 NONE 时返回全零无效指令）。 */
Q1_V4Insn q1_v4_codebook_insn(Q1_V4CodebookId cb, uint32_t pop_mask, uint32_t push_mask);

/* ---------------- 几何尺寸计算（严格 16 B 对齐） ---------------- */

/* 计算单行 k 个元素（须为 128 的倍数）在 DDR 中的激活字节数（已按 16 B 对齐）。 */
size_t q1_v4_act_row_bytes(const Q1_V4ActSpec* a, uint32_t k);

/* 计算权重单个逻辑行（n_tile 列，须为 4 的倍数）的 Data 16 B DMA 拍数（自动适配 TQ1 13 B 紧排）。 */
uint32_t q1_v4_wgt_data_row_beats(const Q1_V4WgtSpec* w, uint32_t n_tile);

/* 计算权重单个逻辑行（n_tile 列，通常为 8 的倍数）的 Scale 16 B DMA 拍数（向上取整）。 */
uint32_t q1_v4_wgt_scale_row_beats(uint32_t n_tile);

/*
 * 计算一个 (k × n_tile) 权重分块在 DDR 中所需的分离 Data 与 Scale 缓冲区字节数（均 16 B 对齐）：
 * - k 须为 128 的倍数，n_tile 须为 4 的倍数；
 * - 布局严格对齐 QUANT_FORMATS.md §4.1 / §4.2，可直接交由 OP_LOAD(LD_WGT) 2D/1D 搬运。
 */
Q1_Status q1_v4_wgt_tile_bytes(const Q1_V4WgtSpec* w, uint32_t k, uint32_t n_tile,
                               size_t* out_data_bytes, size_t* out_scale_bytes);

/* ---------------- 离线/在线 DDR 打包器 ---------------- */

/*
 * 将原始 GGUF 2D 权重张量 [n_total][k] 中的列切片 [n_off .. n_off + n_tile - 1]
 * 重排并打包为 hw/v4 分离的 DDR Data + Scale 缓冲区：
 * - 支持 Q1_0 / PTQ1_0 / TQ1_0 / Q4_0 / MXFP4（自动完成 Q4_0 半字节理顺、
 *   MXFP4 E8M0->BF16 转换、PTQ1_0/TQ1_0 13 B Base-3 紧排与 4 列条带化）；
 * - dst_data / dst_scale 容量须满足 q1_v4_wgt_tile_bytes() 返回值。
 */
Q1_Status q1_v4_pack_wgt_tile(const Q1_V4WgtSpec* w, const void* gguf_raw,
                              uint32_t k, uint32_t n_total, uint32_t n_off, uint32_t n_tile,
                              uint8_t* dst_data, uint8_t* dst_scale);

/*
 * 将 CPU 侧标量浮点/整数激活矩阵 [rows][k] 打包为 hw/v4 DDR 激活缓冲（INT8 / Q8_G128 / Q8_G64）：
 * - 量化采用与 v4 VPU VQUANT_ST 一致的最近整数舍入（半整数远离零），饱和至 [-127, +127]（拒绝 -128）；
 * - src_stride == 0 时按紧凑行步长；dst_stride == 0 时按 q1_v4_act_row_bytes(a, k)（非 0 时须 16 B 对齐）。
 */
Q1_Status q1_v4_pack_act_rows(const Q1_V4ActSpec* a,
                              const void* src, Q1_DType src_dt, size_t src_stride,
                              uint8_t* dst, size_t dst_stride,
                              uint32_t rows, uint32_t k);

/* ---------------- 底层单块写入原语（供打包器与单元测试共用） ---------------- */

/* 写单列单 k_word 的 16 B Data 码字：[k_word][n_quad][col 0..3][16 B]。 */
static inline void q1_v4_put_wgt_data_word(uint8_t* base, uint32_t n_cols, uint32_t k_word,
                                           uint32_t col_idx, const uint8_t word16[16]) {
    uint32_t nc     = n_cols / 4u;
    uint32_t n_quad = col_idx / 4u;
    uint32_t lane   = col_idx % 4u;
    size_t beat_idx = ((size_t)k_word * nc + n_quad) * 4u + lane;
    memcpy(base + beat_idx * 16u, word16, 16u);
}

/* 写单列单 k_word 的 13 B 紧凑 TQ1 字：[k_word][n_quad][col 0..3][13 B]。 */
static inline void q1_v4_put_wgt_tq1_packed_word(uint8_t* base, uint32_t n_cols, uint32_t k_word,
                                                 uint32_t col_idx, const uint8_t word13[13]) {
    uint32_t nc     = n_cols / 4u;
    uint32_t n_quad = col_idx / 4u;
    uint32_t lane   = col_idx % 4u;
    size_t word_idx = ((size_t)k_word * nc + n_quad) * 4u + lane;
    memcpy(base + word_idx * 13u, word13, 13u);
}

/* 写单列单 k_grp 的 16-bit 权重 scale：[k_grp][n_quad][4 cols × 2 B]。 */
static inline void q1_v4_put_wgt_scale(uint8_t* base, uint32_t n_cols, uint32_t k_grp,
                                       uint32_t col_idx, uint16_t scale_bits) {
    uint32_t nc     = n_cols / 4u;
    uint32_t n_quad = col_idx / 4u;
    uint32_t lane   = col_idx % 4u;
    size_t grp_idx  = (size_t)k_grp * nc + n_quad;
    uint8_t* dst    = base + grp_idx * 8u + lane * 2u;
    dst[0] = (uint8_t)(scale_bits & 0xFFu);
    dst[1] = (uint8_t)(scale_bits >> 8);
}

/* 写单个 Block128 激活块（INT8=128 B，Q8_G128/Q8_G64=144 B）；含 -128 时返回 Q1_EINVAL。 */
static inline Q1_Status q1_v4_put_act_block(uint8_t* base, uint32_t act_fmt, uint32_t k_blocks,
                                            uint32_t row, uint32_t kb,
                                            uint16_t s0_bf16, uint16_t s1_bf16,
                                            const int8_t qs[128]) {
    if (!base || !qs || !q1_v4_act_block_valid(qs))
        return Q1_EINVAL;
    size_t blk_bytes = (act_fmt == Q1_V4_ACT_FMT_INT8) ? 128u : 144u;
    uint8_t* dst = base + ((size_t)row * k_blocks + kb) * blk_bytes;
    if (act_fmt == Q1_V4_ACT_FMT_INT8) {
        memcpy(dst, qs, 128u);
    } else if (act_fmt == Q1_V4_ACT_FMT_Q8_G128 || act_fmt == Q1_V4_ACT_FMT_Q8_G64) {
        memset(dst, 0, 16u);
        dst[0] = (uint8_t)(s0_bf16 & 0xFFu);
        dst[1] = (uint8_t)(s0_bf16 >> 8);
        if (act_fmt == Q1_V4_ACT_FMT_Q8_G64) {
            dst[2] = (uint8_t)(s1_bf16 & 0xFFu);
            dst[3] = (uint8_t)(s1_bf16 >> 8);
        }
        memcpy(dst + 16u, qs, 128u);
    } else {
        return Q1_EINVAL;
    }
    return Q1_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* Q1_V4_FMT_H */
