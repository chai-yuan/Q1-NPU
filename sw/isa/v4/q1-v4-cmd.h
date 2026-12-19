#ifndef Q1_V4_CMD_H
#define Q1_V4_CMD_H

/*
 * q1-v4-cmd.h —— Q1-NPU hw/v4 类型感知指令流构建器（薄公共辅助，零计算图抽象）。
 *
 * 设计定位：
 * 1. 让模型推理包专注于分块、Ping-Pong 流水与算子融合，不再手拼强耦合的权重/激活格式位域；
 * 2. 所有带格式参数的发射接口从 (Q1_V4WgtSpec, Q1_V4ActSpec) 自动派生 fmt / w_grp / scale_bf16 /
 *    act_g64 / load_sub_fmt，并在发射期校验合法组合与 16 B 对齐；
 * 3. 单线程指令流下自动跟踪当前已装载码本：q1_v4_cmd_gemm() 检测到所需码本与 active_codebook
 *    不一致时，自动在 Compute 队列前置插入 OP_SET_CODEBOOK(pop=0, push=0)，零手写码本管理；
 * 4. 粘滞错误机制：任意发射调用出错仅锁存首错到 cb->err，调用方在段落末尾统一检查一次即可。
 */

#include "q1-v4-fmt.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    Q1_V4Insn*      insns;
    uint32_t        count;
    uint32_t        cap;
    uint32_t        q_counts[4];     /* 当前流内 LOAD / COMP / VPU / STORE 队列累计条数 */
    Q1_V4CodebookId active_codebook; /* 当前已知码本；初始与 reset 后为 Q1_V4_CB_UNKNOWN */
    Q1_Status       err;             /* 粘滞错误（Q1_OK 表示正常） */
} Q1_V4CmdBuf;

/*
 * 纯几何与片上 Bank 参数（去除了全部权重/激活格式字段）。
 * fmt / w_grp / scale_bf16 / act_g64 均由 q1_v4_cmd_gemm() 从 (w, a) 自动填充。
 */
typedef struct {
    uint32_t act_bank;
    uint32_t wgt_bank;
    uint32_t acc_bank;
    uint32_t decode_1d;      /* 0=Prefill 2D, 1=Decode 1D (要求 m == 1) */
    uint32_t accum;          /* 0=首块覆盖, 1=读加写 */
    uint32_t acc_base;       /* Prefill: 0..255, Decode: 0..1023 */
    uint32_t m;              /* 行数 (>=1) */
    uint32_t n;              /* 输出列数 (4 的倍数, >=4) */
    uint32_t k;              /* Block128 块数 (>=1) */
    uint32_t k_stride;       /* Act K 步长 (Block128) */
    uint32_t row_stride;     /* Act 行步长 (Block128) */
    uint32_t act_base;       /* Act 起始 Block128 (0..127) */
    uint32_t wgt_base;       /* Wgt Data 四列字基址 (0..127) */
    uint32_t wgt_scale_base; /* Wgt Scale 8 B 组基址 (0..127) */
} Q1_V4GemmGeom;

/* ---------------- 生命周期与状态查询 ---------------- */

void      q1_v4_cmd_init(Q1_V4CmdBuf* cb);
void      q1_v4_cmd_reset(Q1_V4CmdBuf* cb); /* 保留容量复用内存，清空 count / q_counts / active_codebook / err */
void      q1_v4_cmd_free(Q1_V4CmdBuf* cb);
Q1_Status q1_v4_cmd_status(const Q1_V4CmdBuf* cb);
size_t    q1_v4_cmd_bytes(const Q1_V4CmdBuf* cb);

/* 显式令码本缓存失效（强制下一次需要码本的 GEMM 重新发射 OP_SET_CODEBOOK）。 */
void      q1_v4_cmd_invalidate_codebook(Q1_V4CmdBuf* cb);

/* 直接压入一条已构造好的原始宏指令，并按 target_q (0..3，FINISH 传 Q1_V4_Q_STORE) 计数。 */
void      q1_v4_cmd_push_raw(Q1_V4CmdBuf* cb, Q1_V4Insn insn, uint32_t target_q);

/* ---------------- 类型感知指令发射 ---------------- */

/* 装载激活块到 Act Bank：自动按 a->hw_load_fmt 填 fmt 并校验 16 B 对齐。 */
void q1_v4_cmd_load_act(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                        const Q1_V4ActSpec* a, uint32_t bank, uint32_t blk_offset,
                        uint32_t addr, uint32_t stride, uint32_t rows, uint32_t k_blocks);

/* 装载权重 Data 到 Wgt Bank：自动按 w->load_sub_fmt 区分常规 16 B 字与 TQ1 13 B 紧排解包。 */
void q1_v4_cmd_load_wgt_data(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                             const Q1_V4WgtSpec* w, uint32_t bank, uint32_t word_offset,
                             uint32_t addr, uint32_t stride, uint32_t rows, uint32_t words_per_row);

/* 装载权重 Scale 到 Wgt Scale SRAM（beat_offset / beats_per_row 单位为 16 B 拍）。 */
void q1_v4_cmd_load_wgt_scale(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                              uint32_t bank, uint32_t beat_offset,
                              uint32_t addr, uint32_t stride, uint32_t rows, uint32_t beats_per_row);

/* 装载通用数据到 VSP Bank 或 PWL LUT（offset / beats 单位均为 16 B 拍）。 */
void q1_v4_cmd_load_vsp(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                        uint32_t vsp_bank, uint32_t beat_offset,
                        uint32_t addr, uint32_t stride, uint32_t rows, uint32_t beats_per_row);

void q1_v4_cmd_load_pwl(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                        uint32_t entry_offset, uint32_t addr, uint32_t entry_count);

/* 显式设置码本并同步更新 cb->active_codebook（一般由 q1_v4_cmd_gemm 自动处理）。 */
void q1_v4_cmd_set_codebook(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                            Q1_V4CodebookId cb_id);

/*
 * 发射类型感知 OP_GEMM：
 * - 校验 q1_v4_combo_valid(w, a) 与基本几何约束（n%4==0, decode_1d 时 m==1 等）；
 * - 若 w->codebook != Q1_V4_CB_NONE 且与 cb->active_codebook 不同，自动在 Compute 队列
 *   前置插入一条 OP_SET_CODEBOOK(pop=0, push=0) 并更新 cb->active_codebook；
 * - 随后按 (w, a, geom) 发射 OP_GEMM(pop_mask, push_mask)。
 */
void q1_v4_cmd_gemm(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                    const Q1_V4WgtSpec* w, const Q1_V4ActSpec* a,
                    const Q1_V4GemmGeom* geom);

/* ---------------- VPU / Store / 同步发射 ---------------- */

/* 装载任意长度 VPU 微码序列（自动按每条宏指令最多 6 条微码分片，首片带 pop、末片带 push）。 */
void q1_v4_cmd_vpu_prog(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                        uint32_t pc_base, const uint16_t* uops, uint32_t n_uops);

/*
 * 发射 OP_VPU_CFG：
 * - 若 out_act != NULL，自动使用 out_act->hw_act_g64 覆写 cfg->g64，确保 VPU 量化输出与下游 GEMM 一致；
 * - 若 out_act == NULL（例如只输出 BF16 到 VSP），则原样使用 cfg->g64。
 */
void q1_v4_cmd_vpu_cfg(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                       const Q1_V4ActSpec* out_act, const Q1_V4VpuCfg* cfg);

void q1_v4_cmd_vpu_exec(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                        const Q1_V4VpuExec* exec);

/* 从 VSP 写回 DDR（校验 addr / stride 16 B 对齐）。 */
void q1_v4_cmd_store(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                     uint32_t vsp_bank, uint32_t vsp_offset,
                     uint32_t addr, uint32_t stride, uint32_t rows, uint32_t byte_count);

void q1_v4_cmd_sync(Q1_V4CmdBuf* cb, uint32_t queue, uint32_t pop_mask, uint32_t push_mask);

void q1_v4_cmd_finish(Q1_V4CmdBuf* cb);

#ifdef __cplusplus
}
#endif

#endif /* Q1_V4_CMD_H */
