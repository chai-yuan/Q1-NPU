#ifndef Q1_QUANT_H
#define Q1_QUANT_H

/*
 * q1-quant.h —— 跨模型共享的量化格式 Trait 表、通用行反量化与纯 C11 线性层内核。
 *
 * 设计定位：
 * 1. 单一事实来源：集中登记 Q1-NPU 支持的所有 GGUF 张量格式（含未来自定义私有号段格式），
 *    供 q1-gguf 计算张量字节数、各平台包校验/反量化以及 soft 平台包直接执行线性层；
 * 2. 逐张量自描述：每个 Q1_SoftWeight 携带自身 gguf_type，天然支持单量化与任意层混合精度模型；
 * 3. 纯无状态数学工具：不涉及硬件驱动、设备抽象或指令流，零第三方依赖。
 */

#include "q1-gguf.h"
#include "../model/model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 单个张量格式的静态规格描述。 */
typedef struct {
    uint32_t    type;        /* Q1_GgufType 枚举值 */
    const char* name;        /* 稳定格式名称，如 "F32" / "F16" / "BF16" / "Q1_0" */
    uint32_t    group_size;  /* 每组元素数（标量浮点为 1，Q1_0 为 128） */
    uint32_t    block_bytes; /* 单组/单元素占用字节数 */
    int         is_quant;    /* 0=标量浮点，1=分组量化 */
} Q1_QuantInfo;

/* 按 GGUF 类型编号查询格式规格；不支持返回 NULL。 */
const Q1_QuantInfo* Q1_QuantFind(uint32_t gguf_type);

/* 计算单行 cols 个元素在该格式下占用的原始字节数（校验 group_size 对齐与溢出）。 */
Q1_Status Q1_QuantRowBytes(uint32_t gguf_type, uint64_t cols, size_t* out_bytes);

/* 计算多维张量在该格式下占用的总字节数（GGUF 约定 dims[0] 为最快变化维）。 */
Q1_Status Q1_QuantTensorBytes(uint32_t gguf_type, const uint64_t* dims, uint32_t rank, size_t* out_bytes);

/* 将单行原始数据反量化为连续 FP32（用于 Embedding 查表、精度对拍与通用回退）。 */
Q1_Status Q1_QuantDequantRow(uint32_t gguf_type, const void* src, float* dst, uint32_t cols);

/* ---------------- 纯 C11 软件线性层内核（供 *_soft.so 推理包复用） ---------------- */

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

typedef struct {
    uint32_t gguf_type;
    uint32_t out_features;  /* N */
    uint32_t in_features;   /* K */
    uint32_t group_size;
    uint32_t groups;        /* K / group_size */
    void*    packed_data;   /* 格式私有常驻数据（Q1_0 为 [groups][N][16B] 符号位；浮点为原始块） */
    float*   packed_scales; /* 分组缩放因子 [groups][N]（标量浮点格式为 NULL） */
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
    const float* bias;       /* 可选 [N] FP32 偏置 */
    Q1_SoftAct   act;        /* 逐元素激活 */
    Q1_SoftFuse  fuse;       /* 可选二元融合（与 output 同 dtype） */
    const void*  aux;        /* 可选 [rows][N] 附加张量 */
    size_t       aux_stride; /* aux 行步长（字节），0 表示紧凑对齐 */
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
 * - 量化权重（如 Q1_0）自动按组动态量化输入激活（向零截断至 [-127, 127]，与硬件语义对齐），
 *   并走 8-bit/4-bit LUT 零乘法快速点积；
 * - 浮点权重（F32/F16/BF16）直接执行 FP32 累加点积；
 * - post 与 perf 均可传 NULL。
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

#endif /* Q1_QUANT_H */
