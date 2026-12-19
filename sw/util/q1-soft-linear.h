#ifndef Q1_SOFT_LINEAR_H
#define Q1_SOFT_LINEAR_H

/*
 * q1-soft-linear.h —— 纯 C11 软件平台线性层参考内核（仅供 *_soft.so 与单测链接）。
 *
 * 设计定位：
 * 1. 与 util/q1-format.h 分离：硬件推理包（*_q1v3.so / *_q1v4.so）无需链接本模块；
 * 2. 逐张量自描述：每个 Q1_SoftWeight 携带自身 gguf_type，天然支持单一量化与任意层混合精度模型；
 * 3. 权重类型与激活量化解耦：单次 Q1_SoftLinear() 可通过 Q1_SoftPostOp 显式指定激活量化粒度
 *    （AUTO / NONE / I8 / Q8_G128 / Q8_G64）与舍入模式（对齐 v4 VPU 或兼容 v3 RTZ），
 *    既可作纯浮点反量化基线，也可精确对拍不同硬件代际的激活量化数值。
 */

#include "q1-format.h"
#include "../model/model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    Q1_SOFT_ACT_NONE = 0,
    Q1_SOFT_ACT_RELU = 1,
    Q1_SOFT_ACT_SILU = 2,
    Q1_SOFT_ACT_GELU = 3
} Q1_SoftAct;

typedef enum {
    Q1_SOFT_FUSE_NONE = 0,
    Q1_SOFT_FUSE_ADD  = 1, /* y = y + aux */
    Q1_SOFT_FUSE_MUL  = 2  /* y = y * aux */
} Q1_SoftFuse;

typedef enum {
    Q1_SOFT_QMODE_V4_BF16 = 0, /* 默认对齐 hw/v4 VPU：最近整数舍入(半整数远离零) + BF16 scale */
    Q1_SOFT_QMODE_V3_RTZ  = 1  /* 兼容 hw/v3：向零截断 + FP32 scale */
} Q1_SoftQuantMode;

typedef struct {
    uint32_t gguf_type;
    uint32_t out_features;  /* N */
    uint32_t in_features;   /* K */
    uint32_t group_size;
    uint32_t groups;        /* K / group_size */
    void*    packed_data;   /* 格式私有常驻数据（由对应格式内核内部管理） */
    float*   packed_scales; /* 分组缩放因子（标量浮点格式为 NULL） */
} Q1_SoftWeight;

typedef struct {
    int8_t* q_buf;
    float*  s_buf;
    float*  acc_buf;
    size_t  q_cap;
    size_t  s_cap;
    size_t  acc_cap;
} Q1_SoftScratch;

typedef struct {
    const float*     bias;       /* 可选 [N] FP32 偏置 */
    Q1_SoftAct       act;        /* 逐元素激活 */
    Q1_SoftFuse      fuse;       /* 可选二元融合（与 output 同 dtype） */
    const void*      aux;        /* 可选 [rows][N] 附加张量 */
    size_t           aux_stride; /* aux 行步长（字节），0 表示紧凑对齐 */
    Q1_ActQuant      act_quant;  /* 激活量化模式：AUTO(0) 按权重推荐粒度；支持 NONE/I8/Q8_G128/Q8_G64 */
    Q1_SoftQuantMode quant_mode; /* 激活量化舍入与 scale 精度：默认 V4_BF16(0) */
} Q1_SoftPostOp;

/* 将原始 GGUF 权重块（逻辑形状 [out_features][in_features]）重排并初始化为 Q1_SoftWeight。 */
Q1_Status Q1_SoftWeightInit(Q1_SoftWeight* w,
                            uint32_t gguf_type,
                            uint32_t in_features,
                            uint32_t out_features,
                            const void* raw_data,
                            size_t raw_bytes);

void Q1_SoftWeightFree(Q1_SoftWeight* w);

void Q1_SoftScratchFree(Q1_SoftScratch* scratch);

/*
 * 执行纯 C11 线性投影 Y[rows][N] = PostOp(X[rows][K] @ W[N][K]^T)：
 * - 量化权重（Q1_0 / PTQ1_0 / TQ1_0 / Q4_0 / MXFP4 / Q8_0）按 post->act_quant 决定激活处理：
 *   - AUTO：按权重格式自动选取与硬件一致的默认激活分组（如 Q1_0/PTQ1_0/TQ1_0 -> G128，Q4_0/MXFP4/Q8_0 -> G64）；
 *   - Q8_G128 / Q8_G64 / I8：按指定粒度量化输入（与权重 group_size 解耦）；
 *   - NONE：跳过激活量化，直接与反量化后的 FP32 权重做浮点点积；
 * - 浮点权重（F32 / F16 / BF16）直接执行 FP32 累加点积；
 * - post 与 perf 均可传 NULL（post == NULL 等价于全零初始化）。
 */
Q1_Status Q1_SoftLinear(Q1_SoftScratch* scratch,
                        const Q1_SoftWeight* weight,
                        const void* input, Q1_DType in_dt, size_t in_stride,
                        void* output, Q1_DType out_dt, size_t out_stride,
                        uint32_t rows,
                        const Q1_SoftPostOp* post,
                        Q1_Perf* perf);

#ifdef __cplusplus
}
#endif

#endif /* Q1_SOFT_LINEAR_H */
