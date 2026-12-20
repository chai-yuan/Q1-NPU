#ifndef Q1_V4_LINEAR_H
#define Q1_V4_LINEAR_H

/*
 * q1-v4-linear.h —— Q1-NPU hw/v4 跨模型共用线性层执行器（含自动 CPU 回退）。
 *
 * 设计定位（源码共用件，单 .so 自包含）：
 * 1. 收口所有 *_q1v4.so 模型包重复的通用逻辑：
 *    - 二态线性层权重（硬件 DMA 分块上传 OR 主机内存 Q1_SoftWeight 自动回退）；
 *    - 片上常驻 256 段 PWL 表（SiLU / GELU）与核心 VPU 微码（Copy / PWL / Add / Mul）；
 *    - 四队列双 Bank Ping-Pong 流式 MatMul 发射、Decode 预编译 Plan、大 M 自动分片；
 * 2. 不越权管理具体模型拓扑、工作区 Arena 布局与 DMA Cache 同步时机，
 *    供 qwen3_q1v4 / qwen35_q1v4 / mae_q1v4 / flux2_q1v4 等各类模型直接复用。
 */

#include "q1-v4-cmd.h"
#include "q1-v4-fmt.h"
#include "../../driver/q1-driver.h"
#include "../../model/model.h"
#include "../../util/q1-gguf.h"
#include "../../util/q1-soft-linear.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 线性层融合后处理（硬件 VPU 与 CPU Q1_SoftLinear 语义一一对应）。 */
typedef enum {
    Q1_V4_POST_NONE = 0,
    Q1_V4_POST_SILU = 1, /* 需上下文初始化为 Q1_V4_PWL_SILU */
    Q1_V4_POST_GELU = 2, /* 需上下文初始化为 Q1_V4_PWL_GELU（供 MAE / DiT） */
    Q1_V4_POST_ADD  = 3, /* y = y + aux */
    Q1_V4_POST_MUL  = 4  /* y = y * aux */
} Q1_V4PostOp;

/* 片上 256 段 PWL LUT 激活函数类型。 */
typedef enum {
    Q1_V4_PWL_NONE = 0,
    Q1_V4_PWL_SILU = 1,
    Q1_V4_PWL_GELU = 2
} Q1_V4PwlKind;

/* 可供组合流复用的常驻微码：AGU0 → AGU2；AGU0 × AGU1 → AGU2。 */
#define Q1_V4_PC_COPY 0u
#define Q1_V4_PC_COPY2 5u
#define Q1_V4_PC_MUL 25u

/*
 * 硬件权重放行判定回调：
 * - 返回非 0 表示允许上传至 hw/v4 NPU 执行；
 * - 返回 0 表示尝试回退至 CPU Q1_SoftLinear（不占 DMA 权重池）；
 * - 传 NULL 时采用默认严格白名单（当前仅放行已验证的 Q1_GGUF_TYPE_Q1_0）。
 */
typedef int (*Q1_V4WgtAllowFn)(uint32_t gguf_type, void* user_data);

/* 线性层执行器上下文（每个模型实例持有 1 个）。 */
typedef struct {
    Q1_Driver        drv;
    const Q1_DrvOps* dops;
    Q1_DrvInfo       drv_info;
    Q1_V4PwlKind     pwl_kind;
    Q1_V4WgtAllowFn  allow_fn;
    void*            allow_ud;
    int              hw_resident_ready;
    uint32_t         hw_weight_count;
    uint32_t         cpu_weight_count;

    Q1_DrvMem        pwl_mem;
    Q1_DrvMem        eager_insn_mem;
    size_t           eager_insn_cap;
    void*            load_scratch;
    size_t           load_scratch_cap;
    Q1_SoftScratch   soft_scratch;
} Q1_V4LinearCtx;

/* 二态线性层权重（硬件 DMA 权重 OR 主机内存 CPU 回退权重）。 */
typedef struct {
    int                 is_cpu_fallback;
    uint32_t            gguf_type;
    uint32_t            n;               /* 逻辑输出列数 */
    uint32_t            k;               /* 逻辑输入特征维 */
    const float*        bias;            /* 可选 FP32[n] 偏置（非借用释放，生命周期由模型管理） */

    /* CPU 回退路径（is_cpu_fallback == 1） */
    Q1_SoftWeight       soft_w;

    /* 硬件 DMA 路径（is_cpu_fallback == 0） */
    const Q1_V4WgtSpec* spec;
    const Q1_V4ActSpec* act_spec;
    uint32_t            n_padded;
    uint32_t            k_blocks;
    uint32_t            n_tile;
    uint32_t            n_tiles;
    Q1_DrvMem           data_mem;
    Q1_DrvMem           scale_mem;
    uint32_t*           nt_data_addrs;
    uint32_t*           nt_scale_addrs;
    uint32_t*           nt_cols;
} Q1_V4LinearWeight;

/* 预编译固定几何指令流（权重在 CPU 上时为空对象、零 DMA 占用）。 */
typedef struct {
    int       valid;
    Q1_DrvMem insn_mem;
    uint32_t  insn_count;
    uint32_t  op_count;
    uint64_t  logical_macs;
} Q1_V4LinearPlan;

/* 单次线性层调用描述符（同时携带硬件地址与 CPU 指针，由执行器按权重状态自动取用）。 */
typedef struct {
    uint32_t    rows;
    Q1_V4PostOp post_op;

    /* 硬件路径 DMA 偏移地址与步长（仅 !w->is_cpu_fallback 时使用） */
    uint32_t    in_act_phy;
    uint32_t    in_act_stride;
    uint32_t    out_bf16_phy;
    uint32_t    out_bf16_stride;
    uint32_t    aux_bf16_phy;
    uint32_t    aux_bf16_stride;

    /* CPU 回退路径主机指针与步长（仅 w->is_cpu_fallback 时使用） */
    const void* in_cpu;
    Q1_DType    in_dt;
    size_t      in_cpu_stride;
    void*       out_cpu;
    Q1_DType    out_dt;
    size_t      out_cpu_stride;
    const void* aux_cpu;
    size_t      aux_cpu_stride;
} Q1_V4LinearCall;

/* ---------------- 上下文生命周期与常驻硬件状态 ---------------- */

Q1_Status q1_v4_linear_ctx_init(Q1_V4LinearCtx* ctx, Q1_Driver drv, const Q1_DrvOps* dops,
                                Q1_V4PwlKind pwl_kind, Q1_V4WgtAllowFn allow_fn, void* allow_ud);
void      q1_v4_linear_ctx_free(Q1_V4LinearCtx* ctx);

/* 释放装载期临时读盘缓冲（模型 open() 完成后调用以节省主机内存）。 */
void      q1_v4_linear_trim_scratch(Q1_V4LinearCtx* ctx);

/* 按需下发片上常驻 PWL 表与 VPU 微码（全回退场景无需调用，保证硬件零提交）。 */
Q1_Status q1_v4_linear_ensure_hw_ready(Q1_V4LinearCtx* ctx);

/* 单次最多 32 行；Act 无法常驻时按 K 分片。 */
uint32_t  q1_v4_linear_max_hw_rows(uint32_t in_k);

/* ---------------- 二态权重装载与属性查询 ---------------- */

/*
 * 从原始字节缓冲区装载二态线性层权重：
 * - 若允许走硬件且几何兼容（in_k % 128 == 0 && bias == NULL），打包上传至设备 DMA；
 * - 否则尝试回退至 Q1_SoftWeight（不占 DMA 权重池）；
 * - 若连 CPU 软核也不支持该格式，直接返回 Q1_ENOTSUP。
 */
Q1_Status q1_v4_linear_load_raw(Q1_V4LinearCtx* ctx, uint32_t gguf_type,
                                const void* raw_data, size_t raw_bytes,
                                uint32_t in_k, uint32_t out_n, const float* bias,
                                Q1_V4LinearWeight* out_w);

/* 从 GGUF 按名称读取 2D 权重张量 [in_k, out_n] 并调用 q1_v4_linear_load_raw()。 */
Q1_Status q1_v4_linear_load_gguf(Q1_V4LinearCtx* ctx, const Q1_Gguf* gguf, const char* tensor_name,
                                 uint32_t in_k, uint32_t out_n, const float* bias,
                                 Q1_V4LinearWeight* out_w);

void      q1_v4_linear_weight_free(Q1_V4LinearCtx* ctx, Q1_V4LinearWeight* w);

/* 若存在回退至 CPU 的线性层权重，向 stderr 打印一行简短提示（全走硬件时静默）。 */
void      q1_v4_linear_log_fallback(const Q1_V4LinearCtx* ctx);

static inline int q1_v4_linear_is_cpu(const Q1_V4LinearWeight* w) {
    return !w || w->is_cpu_fallback;
}

static inline const Q1_V4ActSpec* q1_v4_linear_act_spec(const Q1_V4LinearWeight* w) {
    return (w && !w->is_cpu_fallback) ? w->act_spec : NULL;
}

/* ---------------- 预编译 Plan 与统一执行入口 ---------------- */

/* 组合流：调用方管理跨段依赖和唯一的 FINISH。片上输入必须已按行连续写入。
 * 两种 Q8 输出仅用于整 128 列分块的 MUL；DDR 输出沿用 call 的输出地址和字节步长。 */
typedef enum { Q1_V4_IN_DDR, Q1_V4_IN_ACT0, Q1_V4_IN_ACT1 } Q1_V4LinearInput;
typedef enum { Q1_V4_OUT_BF16, Q1_V4_OUT_Q8_ACT1, Q1_V4_OUT_Q8_DDR } Q1_V4LinearOutput;

Q1_Status q1_v4_linear_emit(const Q1_V4LinearCtx* ctx, const Q1_V4LinearWeight* w,
                            const Q1_V4LinearCall* call, Q1_V4CmdBuf* cb,
                            Q1_V4LinearInput input, Q1_V4LinearOutput output);

/* 常驻 PC 32..47：VSP BF16 → Q8_G128。目标为 Act 或 VSP，地址/步长单位均为 16 B 字。 */
void q1_v4_emit_quant_g128(Q1_V4CmdBuf* cb, uint32_t pop, uint32_t push,
                           uint32_t src_bank, uint32_t blocks, uint32_t dst_target,
                           uint32_t act_bank, uint32_t dst_base, uint32_t dst_step);

Q1_Status q1_v4_linear_plan_from_cmd(Q1_V4LinearCtx* ctx, const Q1_V4CmdBuf* cb,
                                     uint32_t ops, uint64_t macs, Q1_V4LinearPlan* plan);
/* 在可选缓存占用设备池之前，预留动态发射所需的连续指令空间。 */
Q1_Status q1_v4_linear_reserve_cmd(Q1_V4LinearCtx* ctx, size_t bytes);
Q1_Status q1_v4_linear_submit_cmd(Q1_V4LinearCtx* ctx, const Q1_V4CmdBuf* cb,
                                  uint32_t ops, uint64_t macs, Q1_Perf* perf);

/* 为固定几何调用预编译常驻硬件指令流；若 w 在 CPU 上则置 valid=0 并返回 Q1_OK（零分配）。 */
Q1_Status q1_v4_linear_compile(Q1_V4LinearCtx* ctx, const Q1_V4LinearWeight* w,
                               const Q1_V4LinearCall* call, Q1_V4LinearPlan* out_plan);

void      q1_v4_linear_plan_free(Q1_V4LinearCtx* ctx, Q1_V4LinearPlan* plan);

/*
 * 统一执行单层线性投影：
 * - w 在硬件且 plan != NULL && plan->valid：直接提交预编译指令流；
 * - w 在硬件且无 plan：动态流式发射（rows 超过片上上限时自动按最大合法块切分）；
 * - w 在 CPU 回退：调用 Q1_SoftLinear(Q1_SOFT_QMODE_V4_BF16)；
 * - perf != NULL 时累加 submit_calls / matmul_ops / logical_macs / hw_insns（submit 耗时由驱动统一统计）。
 */
Q1_Status q1_v4_linear_run(Q1_V4LinearCtx* ctx, const Q1_V4LinearWeight* w,
                           const Q1_V4LinearPlan* plan, const Q1_V4LinearCall* call,
                           Q1_Perf* perf);

#ifdef __cplusplus
}
#endif

#endif /* Q1_V4_LINEAR_H */
